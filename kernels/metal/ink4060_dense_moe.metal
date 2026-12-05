#include "ink4060_common.h"

// =============================================================================
// 0. GPU-Ordered Copy & Memset Utilities (keeps single MTLComputeCommandEncoder)
// =============================================================================
kernel void metal_copy_bytes_kernel(
    device uchar* dst [[buffer(0)]],
    device const uchar* src [[buffer(1)]],
    constant ulong& n_bytes [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    const ulong base = ulong(gid) * 16ul;
    if (base >= n_bytes) return;
    if (base + 16ul <= n_bytes && ((uintptr_t(dst + base) | uintptr_t(src + base)) & 15ul) == 0ul) {
        *(reinterpret_cast<device uint4*>(dst + base)) = *(reinterpret_cast<device const uint4*>(src + base));
    } else {
        const ulong end = min(n_bytes, base + 16ul);
        for (ulong i = base; i < end; ++i) dst[i] = src[i];
    }
}

struct MemsetArgs {
    ulong n_bytes;
    uint fill_byte;
    uint pad;
};

kernel void metal_memset_bytes_kernel(
    device uchar* dst [[buffer(0)]],
    constant MemsetArgs& args [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    const ulong base = ulong(gid) * 16ul;
    if (base >= args.n_bytes) return;
    const uchar b = uchar(args.fill_byte & 0xffu);
    if (base + 16ul <= args.n_bytes && (uintptr_t(dst + base) & 15ul) == 0ul) {
        const uint w = uint(b) | (uint(b) << 8) | (uint(b) << 16) | (uint(b) << 24);
        *(reinterpret_cast<device uint4*>(dst + base)) = uint4(w, w, w, w);
    } else {
        const ulong end = min(args.n_bytes, base + 16ul);
        for (ulong i = base; i < end; ++i) dst[i] = b;
    }
}

// =============================================================================
// 1. Dense Q6_G32 & Q8_G32 Zero-SMEM Vectorized GEMV (32 KB safe for any K, incl K=9216!)
// =============================================================================
struct GemvArgs {
    int rows;
    int N;
    int K;
    int flags;  // bit 0 = has out_bf16, bit 1 = has out_fp32
};

inline void decode_q6_8(uchar4 lb, uchar hb0, uchar hb1, thread float4& q0, thread float4& q1) {
    q0 = float4(
        float(int((lb.x & 15u) | ((hb0 & 3u) << 4)) - 32),
        float(int((lb.x >> 4)  | ((hb0 & 12u) << 2)) - 32),
        float(int((lb.y & 15u) | ((hb0 & 48u))) - 32),
        float(int((lb.y >> 4)  | ((hb0 & 192u) >> 2)) - 32));
    q1 = float4(
        float(int((lb.z & 15u) | ((hb1 & 3u) << 4)) - 32),
        float(int((lb.z >> 4)  | ((hb1 & 12u) << 2)) - 32),
        float(int((lb.w & 15u) | ((hb1 & 48u))) - 32),
        float(int((lb.w >> 4)  | ((hb1 & 192u) >> 2)) - 32));
}

// Apple9 Roof-Line Zero-SMEM Vectorized Q6/Q8 GEMV: W=8 (tg=32 for small N<=1024, tg=64 for large N -> 255 GB/s!)
kernel void gemv_q6_g32_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int sub_in_blk = int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    const int rows_per_tg = int(tg_size >> 3);
    const int row = int(tg_x) * rows_per_tg + sub_in_blk;
    if (row >= p.N) return;

    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    float acc = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 8) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xbase = g << 3;
        float4 q0, q1;
        float loc = 0.0f;
        decode_q6_8(as_type<uchar4>(lb4.x), h0.x, h0.y, q0, q1);
        loc += dot(q0, float4(x4[xbase + 0])) + dot(q1, float4(x4[xbase + 1]));
        decode_q6_8(as_type<uchar4>(lb4.y), h0.z, h0.w, q0, q1);
        loc += dot(q0, float4(x4[xbase + 2])) + dot(q1, float4(x4[xbase + 3]));
        decode_q6_8(as_type<uchar4>(lb4.z), h1.x, h1.y, q0, q1);
        loc += dot(q0, float4(x4[xbase + 4])) + dot(q1, float4(x4[xbase + 5]));
        decode_q6_8(as_type<uchar4>(lb4.w), h1.z, h1.w, q0, q1);
        loc += dot(q0, float4(x4[xbase + 6])) + dot(q1, float4(x4[xbase + 7]));
        acc = fma(loc, sc, acc);
    }
    acc = subwarp_sum_8(acc);
    if (sub_lane == 0) {
        if ((p.flags & 1) != 0) out_bf16[row] = to_bf(acc);
        if ((p.flags & 2) != 0) out_fp32[row] = acc;
    }
}

// Apple9 Roof-Line W=32 Full-Warp Q6 GEMV (tg=64 -> 2 rows/tg, 512B coalesced uint4 + simd_sum -> +15-26% on N<=4096!)
kernel void gemv_q6_g32_w32_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int row = int(tg_x) * int(tg_size >> 5) + int(tid >> 5);
    const int lane = int(tid & 31u);
    if (row >= p.N) return;

    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    float acc = 0.0f;
    for (int g = lane; g < num_groups; g += 32) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xbase = g << 3;
        float4 q0, q1;
        float loc = 0.0f;
        decode_q6_8(as_type<uchar4>(lb4.x), h0.x, h0.y, q0, q1);
        loc += dot(q0, float4(x4[xbase + 0])) + dot(q1, float4(x4[xbase + 1]));
        decode_q6_8(as_type<uchar4>(lb4.y), h0.z, h0.w, q0, q1);
        loc += dot(q0, float4(x4[xbase + 2])) + dot(q1, float4(x4[xbase + 3]));
        decode_q6_8(as_type<uchar4>(lb4.z), h1.x, h1.y, q0, q1);
        loc += dot(q0, float4(x4[xbase + 4])) + dot(q1, float4(x4[xbase + 5]));
        decode_q6_8(as_type<uchar4>(lb4.w), h1.z, h1.w, q0, q1);
        loc += dot(q0, float4(x4[xbase + 6])) + dot(q1, float4(x4[xbase + 7]));
        acc = fma(loc, sc, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        if ((p.flags & 1) != 0) out_bf16[row] = to_bf(acc);
        if ((p.flags & 2) != 0) out_fp32[row] = acc;
    }
}

// Apple9 Roof-Line W=32 2-Row Q6 Vector (exact 2-row unroll for 1-way ns=1 DSpark & 2-way Plain, N<=4096!)
kernel void gemv_q6_g32_r2_w32_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int row = int(tg_x) * int(tg_size >> 5) + int(tid >> 5);
    const int lane = int(tid & 31u);
    if (row >= p.N) return;

    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x);
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + ulong(K));

    float a0 = 0.0f, a1 = 0.0f;
    for (int g = lane; g < num_groups; g += 32) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xb = g << 3;
        float4 q0, q1;
        float l0 = 0.0f, l1 = 0.0f;
        decode_q6_8(as_type<uchar4>(lb4.x), h0.x, h0.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 0])) + dot(q1, float4(x0[xb + 1]));
        l1 += dot(q0, float4(x1[xb + 0])) + dot(q1, float4(x1[xb + 1]));
        decode_q6_8(as_type<uchar4>(lb4.y), h0.z, h0.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 2])) + dot(q1, float4(x0[xb + 3]));
        l1 += dot(q0, float4(x1[xb + 2])) + dot(q1, float4(x1[xb + 3]));
        decode_q6_8(as_type<uchar4>(lb4.z), h1.x, h1.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 4])) + dot(q1, float4(x0[xb + 5]));
        l1 += dot(q0, float4(x1[xb + 4])) + dot(q1, float4(x1[xb + 5]));
        decode_q6_8(as_type<uchar4>(lb4.w), h1.z, h1.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 6])) + dot(q1, float4(x0[xb + 7]));
        l1 += dot(q0, float4(x1[xb + 6])) + dot(q1, float4(x1[xb + 7]));
        a0 = fma(l0, sc, a0);
        a1 = fma(l1, sc, a1);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        if ((p.flags & 1) != 0) { out_bf16[row] = to_bf(a0); out_bf16[ulong(p.N) + ulong(row)] = to_bf(a1); }
        if ((p.flags & 2) != 0) { out_fp32[row] = a0;        out_fp32[ulong(p.N) + ulong(row)] = a1; }
    }
}

// Apple9 Roof-Line W=8 2-Row Q6 Vector (exact 2-row unroll for large N>4096 Unembed!)
kernel void gemv_q6_g32_r2_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int row = int(tg_x) * int(tg_size >> 3) + int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    if (row >= p.N) return;

    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x);
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + ulong(K));

    float a0 = 0.0f, a1 = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 8) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xb = g << 3;
        float4 q0, q1;
        float l0 = 0.0f, l1 = 0.0f;
        decode_q6_8(as_type<uchar4>(lb4.x), h0.x, h0.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 0])) + dot(q1, float4(x0[xb + 1]));
        l1 += dot(q0, float4(x1[xb + 0])) + dot(q1, float4(x1[xb + 1]));
        decode_q6_8(as_type<uchar4>(lb4.y), h0.z, h0.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 2])) + dot(q1, float4(x0[xb + 3]));
        l1 += dot(q0, float4(x1[xb + 2])) + dot(q1, float4(x1[xb + 3]));
        decode_q6_8(as_type<uchar4>(lb4.z), h1.x, h1.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 4])) + dot(q1, float4(x0[xb + 5]));
        l1 += dot(q0, float4(x1[xb + 4])) + dot(q1, float4(x1[xb + 5]));
        decode_q6_8(as_type<uchar4>(lb4.w), h1.z, h1.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 6])) + dot(q1, float4(x0[xb + 7]));
        l1 += dot(q0, float4(x1[xb + 6])) + dot(q1, float4(x1[xb + 7]));
        a0 = fma(l0, sc, a0);
        a1 = fma(l1, sc, a1);
    }
    a0 = subwarp_sum_8(a0);
    a1 = subwarp_sum_8(a1);
    if (sub_lane == 0) {
        if ((p.flags & 1) != 0) { out_bf16[row] = to_bf(a0); out_bf16[ulong(p.N) + ulong(row)] = to_bf(a1); }
        if ((p.flags & 2) != 0) { out_fp32[row] = a0;        out_fp32[ulong(p.N) + ulong(row)] = a1; }
    }
}

// Apple9 Roof-Line Zero-SMEM W=16 3-Row Q6 Vector (zero wasted 4th row for verify rows=3 & 3-way!)
kernel void gemv_q6_g32_r3_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int sub_in_blk = int(tid >> 4);
    const int sub_lane = int(tid & 15u);
    const int row = int(tg_x) * int(tg_size >> 4) + sub_in_blk;
    if (row >= p.N) return;

    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + 0ul * ulong(K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + 1ul * ulong(K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + 2ul * ulong(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 16) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xb = g << 3;
        float4 q0, q1;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
        decode_q6_8(as_type<uchar4>(lb4.x), h0.x, h0.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 0])) + dot(q1, float4(x0[xb + 1]));
        l1 += dot(q0, float4(x1[xb + 0])) + dot(q1, float4(x1[xb + 1]));
        l2 += dot(q0, float4(x2[xb + 0])) + dot(q1, float4(x2[xb + 1]));
        decode_q6_8(as_type<uchar4>(lb4.y), h0.z, h0.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 2])) + dot(q1, float4(x0[xb + 3]));
        l1 += dot(q0, float4(x1[xb + 2])) + dot(q1, float4(x1[xb + 3]));
        l2 += dot(q0, float4(x2[xb + 2])) + dot(q1, float4(x2[xb + 3]));
        decode_q6_8(as_type<uchar4>(lb4.z), h1.x, h1.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 4])) + dot(q1, float4(x0[xb + 5]));
        l1 += dot(q0, float4(x1[xb + 4])) + dot(q1, float4(x1[xb + 5]));
        l2 += dot(q0, float4(x2[xb + 4])) + dot(q1, float4(x2[xb + 5]));
        decode_q6_8(as_type<uchar4>(lb4.w), h1.z, h1.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 6])) + dot(q1, float4(x0[xb + 7]));
        l1 += dot(q0, float4(x1[xb + 6])) + dot(q1, float4(x1[xb + 7]));
        l2 += dot(q0, float4(x2[xb + 6])) + dot(q1, float4(x2[xb + 7]));
        a0 = fma(l0, sc, a0);
        a1 = fma(l1, sc, a1);
        a2 = fma(l2, sc, a2);
    }
    a0 = subwarp_sum_16(a0);
    a1 = subwarp_sum_16(a1);
    a2 = subwarp_sum_16(a2);
    if (sub_lane == 0) {
        if ((p.flags & 1) != 0) {
            out_bf16[0ul * ulong(p.N) + ulong(row)] = to_bf(a0);
            out_bf16[1ul * ulong(p.N) + ulong(row)] = to_bf(a1);
            out_bf16[2ul * ulong(p.N) + ulong(row)] = to_bf(a2);
        }
        if ((p.flags & 2) != 0) {
            out_fp32[0ul * ulong(p.N) + ulong(row)] = a0;
            out_fp32[1ul * ulong(p.N) + ulong(row)] = a1;
            out_fp32[2ul * ulong(p.N) + ulong(row)] = a2;
        }
    }
}

// Apple9 Roof-Line Zero-SMEM W=16 Multi-Row Q6 Vector (+18.7% on Wo, +6.2% on in_proj vs W=8!)
kernel void gemv_q6_g32_r4_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const int sub_in_blk = int(tid >> 4);
    const int sub_lane = int(tid & 15u);
    const int rows_per_tg = int(tg_size_v.x >> 4);
    const int row = int(tg_pos.x) * rows_per_tg + sub_in_blk;
    const int rb = int(tg_pos.y) * 4;
    if (row >= p.N || rb >= p.rows) return;

    const int nr = min(4, p.rows - rb);
    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + 0) * ulong(K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(1, nr - 1)) * ulong(K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(2, nr - 1)) * ulong(K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(3, nr - 1)) * ulong(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 16) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xb = g << 3;
        float4 q0, q1;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
        decode_q6_8(as_type<uchar4>(lb4.x), h0.x, h0.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 0])) + dot(q1, float4(x0[xb + 1]));
        l1 += dot(q0, float4(x1[xb + 0])) + dot(q1, float4(x1[xb + 1]));
        l2 += dot(q0, float4(x2[xb + 0])) + dot(q1, float4(x2[xb + 1]));
        l3 += dot(q0, float4(x3[xb + 0])) + dot(q1, float4(x3[xb + 1]));
        decode_q6_8(as_type<uchar4>(lb4.y), h0.z, h0.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 2])) + dot(q1, float4(x0[xb + 3]));
        l1 += dot(q0, float4(x1[xb + 2])) + dot(q1, float4(x1[xb + 3]));
        l2 += dot(q0, float4(x2[xb + 2])) + dot(q1, float4(x2[xb + 3]));
        l3 += dot(q0, float4(x3[xb + 2])) + dot(q1, float4(x3[xb + 3]));
        decode_q6_8(as_type<uchar4>(lb4.z), h1.x, h1.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 4])) + dot(q1, float4(x0[xb + 5]));
        l1 += dot(q0, float4(x1[xb + 4])) + dot(q1, float4(x1[xb + 5]));
        l2 += dot(q0, float4(x2[xb + 4])) + dot(q1, float4(x2[xb + 5]));
        l3 += dot(q0, float4(x3[xb + 4])) + dot(q1, float4(x3[xb + 5]));
        decode_q6_8(as_type<uchar4>(lb4.w), h1.z, h1.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 6])) + dot(q1, float4(x0[xb + 7]));
        l1 += dot(q0, float4(x1[xb + 6])) + dot(q1, float4(x1[xb + 7]));
        l2 += dot(q0, float4(x2[xb + 6])) + dot(q1, float4(x2[xb + 7]));
        l3 += dot(q0, float4(x3[xb + 6])) + dot(q1, float4(x3[xb + 7]));
        a0 = fma(l0, sc, a0);
        a1 = fma(l1, sc, a1);
        a2 = fma(l2, sc, a2);
        a3 = fma(l3, sc, a3);
    }
    a0 = subwarp_sum_16(a0);
    a1 = subwarp_sum_16(a1);
    a2 = subwarp_sum_16(a2);
    a3 = subwarp_sum_16(a3);
    if (sub_lane == 0) {
        const float vals[4] = {a0, a1, a2, a3};
        for (int r = 0; r < nr; ++r) {
            const ulong oidx = ulong(rb + r) * ulong(p.N) + ulong(row);
            if ((p.flags & 1) != 0) out_bf16[oidx] = to_bf(vals[r]);
            if ((p.flags & 2) != 0) out_fp32[oidx] = vals[r];
        }
    }
}

// Apple9 Roof-Line Zero-SMEM 5-Row Q6 Vector (exact unroll for DSpark verify rows=5!)
kernel void gemv_q6_g32_r5_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int sub_in_blk = int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    const int rows_per_tg = int(tg_size >> 3);
    const int row = int(tg_x) * rows_per_tg + sub_in_blk;
    if (row >= p.N) return;

    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + 0ul * ulong(K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + 1ul * ulong(K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + 2ul * ulong(K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + 3ul * ulong(K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + 4ul * ulong(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 8) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uint lw[4] = {lb4.x, lb4.y, lb4.z, lb4.w};
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const uchar hb[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        const int xb = g << 3;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f, l4 = 0.0f;
        for (int c = 0; c < 4; ++c) {
            float4 q0, q1;
            decode_q6_8(as_type<uchar4>(lw[c]), hb[c * 2], hb[c * 2 + 1], q0, q1);
            const int i0 = xb + c * 2;
            l0 += dot(q0, float4(x0[i0])) + dot(q1, float4(x0[i0 + 1]));
            l1 += dot(q0, float4(x1[i0])) + dot(q1, float4(x1[i0 + 1]));
            l2 += dot(q0, float4(x2[i0])) + dot(q1, float4(x2[i0 + 1]));
            l3 += dot(q0, float4(x3[i0])) + dot(q1, float4(x3[i0 + 1]));
            l4 += dot(q0, float4(x4[i0])) + dot(q1, float4(x4[i0 + 1]));
        }
        a0 = fma(l0, sc, a0);
        a1 = fma(l1, sc, a1);
        a2 = fma(l2, sc, a2);
        a3 = fma(l3, sc, a3);
        a4 = fma(l4, sc, a4);
    }
    a0 = subwarp_sum_8(a0);
    a1 = subwarp_sum_8(a1);
    a2 = subwarp_sum_8(a2);
    a3 = subwarp_sum_8(a3);
    a4 = subwarp_sum_8(a4);
    if (sub_lane == 0) {
        const float vals[5] = {a0, a1, a2, a3, a4};
        for (int r = 0; r < 5; ++r) {
            const ulong oidx = ulong(r) * ulong(p.N) + ulong(row);
            if ((p.flags & 1) != 0) out_bf16[oidx] = to_bf(vals[r]);
            if ((p.flags & 2) != 0) out_fp32[oidx] = vals[r];
        }
    }
}

// Apple9 Roof-Line Zero-SMEM W=8 6..8-Row Q6 Vector (supports grid.y for rows=9..16!)
kernel void gemv_q6_g32_r8_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const int sub_in_blk = int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    const int rows_per_tg = int(tg_size_v.x >> 3);
    const int row = int(tg_pos.x) * rows_per_tg + sub_in_blk;
    const int rb = int(tg_pos.y) * 8;
    if (row >= p.N || rb >= p.rows) return;

    const int nr = min(8, p.rows - rb);
    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + 0) * ulong(K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(1, nr - 1)) * ulong(K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(2, nr - 1)) * ulong(K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(3, nr - 1)) * ulong(K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(4, nr - 1)) * ulong(K));
    device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(5, nr - 1)) * ulong(K));
    device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(6, nr - 1)) * ulong(K));
    device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(7, nr - 1)) * ulong(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 8) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xb = g << 3;
        float4 q0, q1;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f, l4 = 0.0f, l5 = 0.0f, l6 = 0.0f, l7 = 0.0f;
        auto acc8 = [&](uchar4 lo, uchar ha, uchar hb, int i0) {
            decode_q6_8(lo, ha, hb, q0, q1);
            l0 += dot(q0, float4(x0[i0])) + dot(q1, float4(x0[i0 + 1]));
            l1 += dot(q0, float4(x1[i0])) + dot(q1, float4(x1[i0 + 1]));
            l2 += dot(q0, float4(x2[i0])) + dot(q1, float4(x2[i0 + 1]));
            l3 += dot(q0, float4(x3[i0])) + dot(q1, float4(x3[i0 + 1]));
            l4 += dot(q0, float4(x4[i0])) + dot(q1, float4(x4[i0 + 1]));
            l5 += dot(q0, float4(x5[i0])) + dot(q1, float4(x5[i0 + 1]));
            l6 += dot(q0, float4(x6[i0])) + dot(q1, float4(x6[i0 + 1]));
            l7 += dot(q0, float4(x7[i0])) + dot(q1, float4(x7[i0 + 1]));
        };
        acc8(as_type<uchar4>(lb4.x), h0.x, h0.y, xb + 0);
        acc8(as_type<uchar4>(lb4.y), h0.z, h0.w, xb + 2);
        acc8(as_type<uchar4>(lb4.z), h1.x, h1.y, xb + 4);
        acc8(as_type<uchar4>(lb4.w), h1.z, h1.w, xb + 6);
        a0 = fma(l0, sc, a0); a1 = fma(l1, sc, a1); a2 = fma(l2, sc, a2); a3 = fma(l3, sc, a3);
        a4 = fma(l4, sc, a4); a5 = fma(l5, sc, a5); a6 = fma(l6, sc, a6); a7 = fma(l7, sc, a7);
    }
    a0 = subwarp_sum_8(a0); a1 = subwarp_sum_8(a1); a2 = subwarp_sum_8(a2); a3 = subwarp_sum_8(a3);
    a4 = subwarp_sum_8(a4); a5 = subwarp_sum_8(a5); a6 = subwarp_sum_8(a6); a7 = subwarp_sum_8(a7);
    if (sub_lane == 0) {
        const float vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        for (int r = 0; r < nr; ++r) {
            const ulong oidx = ulong(rb + r) * ulong(p.N) + ulong(row);
            if ((p.flags & 1) != 0) out_bf16[oidx] = to_bf(vals[r]);
            if ((p.flags & 2) != 0) out_fp32[oidx] = vals[r];
        }
    }
}

// Multi-Pointer Zero-Repack Fused Q6 in_proj (2..5 projections sharing x in ONE dispatch!)
struct FusedQ6Args {
    int rows;
    int K;
    int num_projs;
    int total_N;
    int off[6];
    int x_idx[6];  // 0 = x (x_q), 1 = x_k, 2 = x_v
};

#define SELECT_FUSED_Q6_PROJ(proj, lo4, hi2, sc, out_bf) \
    device const uchar* lo4 = (proj == 0) ? lo4_0 : ((proj == 1) ? lo4_1 : ((proj == 2) ? lo4_2 : ((proj == 3) ? lo4_3 : lo4_4))); \
    device const uchar* hi2 = (proj == 0) ? hi2_0 : ((proj == 1) ? hi2_1 : ((proj == 2) ? hi2_2 : ((proj == 3) ? hi2_3 : hi2_4))); \
    device const half*  sc  = (proj == 0) ? sc_0  : ((proj == 1) ? sc_1  : ((proj == 2) ? sc_2  : ((proj == 3) ? sc_3  : sc_4)));  \
    device bfloat*      out_bf = (proj == 0) ? out_0 : ((proj == 1) ? out_1 : ((proj == 2) ? out_2 : ((proj == 3) ? out_3 : out_4))); \
    device const bfloat* x_sel = (p.x_idx[proj] == 0) ? x : ((p.x_idx[proj] == 1) ? x_k : x_v)

kernel void gemv_q6_g32_fused5_w8_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4_0 [[buffer(1)]], device const uchar* hi2_0 [[buffer(2)]], device const half* sc_0 [[buffer(3)]], device bfloat* out_0 [[buffer(4)]],
    device const uchar* lo4_1 [[buffer(5)]], device const uchar* hi2_1 [[buffer(6)]], device const half* sc_1 [[buffer(7)]], device bfloat* out_1 [[buffer(8)]],
    device const uchar* lo4_2 [[buffer(9)]], device const uchar* hi2_2 [[buffer(10)]], device const half* sc_2 [[buffer(11)]], device bfloat* out_2 [[buffer(12)]],
    device const uchar* lo4_3 [[buffer(13)]], device const uchar* hi2_3 [[buffer(14)]], device const half* sc_3 [[buffer(15)]], device bfloat* out_3 [[buffer(16)]],
    device const uchar* lo4_4 [[buffer(17)]], device const uchar* hi2_4 [[buffer(18)]], device const half* sc_4 [[buffer(19)]], device bfloat* out_4 [[buffer(20)]],
    constant FusedQ6Args& p [[buffer(21)]],
    device const bfloat* x_k [[buffer(22)]],
    device const bfloat* x_v [[buffer(23)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int g_row = int(tg_x) * int(tg_size >> 3) + int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    if (g_row >= p.total_N) return;

    int proj = 0;
    if (p.num_projs > 1 && g_row >= p.off[1]) proj = 1;
    if (p.num_projs > 2 && g_row >= p.off[2]) proj = 2;
    if (p.num_projs > 3 && g_row >= p.off[3]) proj = 3;
    if (p.num_projs > 4 && g_row >= p.off[4]) proj = 4;
    const int row = g_row - p.off[proj];
    SELECT_FUSED_Q6_PROJ(proj, lo4, hi2, scales, out_bf16);

    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_sel);

    float acc = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 8) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xbase = g << 3;
        float4 q0, q1;
        float loc = 0.0f;
        decode_q6_8(as_type<uchar4>(lb4.x), h0.x, h0.y, q0, q1);
        loc += dot(q0, float4(x4[xbase + 0])) + dot(q1, float4(x4[xbase + 1]));
        decode_q6_8(as_type<uchar4>(lb4.y), h0.z, h0.w, q0, q1);
        loc += dot(q0, float4(x4[xbase + 2])) + dot(q1, float4(x4[xbase + 3]));
        decode_q6_8(as_type<uchar4>(lb4.z), h1.x, h1.y, q0, q1);
        loc += dot(q0, float4(x4[xbase + 4])) + dot(q1, float4(x4[xbase + 5]));
        decode_q6_8(as_type<uchar4>(lb4.w), h1.z, h1.w, q0, q1);
        loc += dot(q0, float4(x4[xbase + 6])) + dot(q1, float4(x4[xbase + 7]));
        acc = fma(loc, sc, acc);
    }
    acc = subwarp_sum_8(acc);
    if (sub_lane == 0) out_bf16[row] = to_bf(acc);
}

kernel void gemv_q6_g32_fused5_r2_w8_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4_0 [[buffer(1)]], device const uchar* hi2_0 [[buffer(2)]], device const half* sc_0 [[buffer(3)]], device bfloat* out_0 [[buffer(4)]],
    device const uchar* lo4_1 [[buffer(5)]], device const uchar* hi2_1 [[buffer(6)]], device const half* sc_1 [[buffer(7)]], device bfloat* out_1 [[buffer(8)]],
    device const uchar* lo4_2 [[buffer(9)]], device const uchar* hi2_2 [[buffer(10)]], device const half* sc_2 [[buffer(11)]], device bfloat* out_2 [[buffer(12)]],
    device const uchar* lo4_3 [[buffer(13)]], device const uchar* hi2_3 [[buffer(14)]], device const half* sc_3 [[buffer(15)]], device bfloat* out_3 [[buffer(16)]],
    device const uchar* lo4_4 [[buffer(17)]], device const uchar* hi2_4 [[buffer(18)]], device const half* sc_4 [[buffer(19)]], device bfloat* out_4 [[buffer(20)]],
    constant FusedQ6Args& p [[buffer(21)]],
    device const bfloat* x_k [[buffer(22)]],
    device const bfloat* x_v [[buffer(23)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int g_row = int(tg_x) * int(tg_size >> 3) + int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    if (g_row >= p.total_N) return;

    int proj = 0;
    if (p.num_projs > 1 && g_row >= p.off[1]) proj = 1;
    if (p.num_projs > 2 && g_row >= p.off[2]) proj = 2;
    if (p.num_projs > 3 && g_row >= p.off[3]) proj = 3;
    if (p.num_projs > 4 && g_row >= p.off[4]) proj = 4;
    const int row = g_row - p.off[proj];
    const int Np = p.off[proj + 1] - p.off[proj];
    SELECT_FUSED_Q6_PROJ(proj, lo4, hi2, scales, out_bf16);

    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x_sel);
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(K));

    float a0 = 0.0f, a1 = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 8) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xb = g << 3;
        float4 q0, q1;
        float l0 = 0.0f, l1 = 0.0f;
        decode_q6_8(as_type<uchar4>(lb4.x), h0.x, h0.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 0])) + dot(q1, float4(x0[xb + 1]));
        l1 += dot(q0, float4(x1[xb + 0])) + dot(q1, float4(x1[xb + 1]));
        decode_q6_8(as_type<uchar4>(lb4.y), h0.z, h0.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 2])) + dot(q1, float4(x0[xb + 3]));
        l1 += dot(q0, float4(x1[xb + 2])) + dot(q1, float4(x1[xb + 3]));
        decode_q6_8(as_type<uchar4>(lb4.z), h1.x, h1.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 4])) + dot(q1, float4(x0[xb + 5]));
        l1 += dot(q0, float4(x1[xb + 4])) + dot(q1, float4(x1[xb + 5]));
        decode_q6_8(as_type<uchar4>(lb4.w), h1.z, h1.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 6])) + dot(q1, float4(x0[xb + 7]));
        l1 += dot(q0, float4(x1[xb + 6])) + dot(q1, float4(x1[xb + 7]));
        a0 = fma(l0, sc, a0);
        a1 = fma(l1, sc, a1);
    }
    a0 = subwarp_sum_8(a0);
    a1 = subwarp_sum_8(a1);
    if (sub_lane == 0) {
        out_bf16[row] = to_bf(a0);
        out_bf16[ulong(Np) + ulong(row)] = to_bf(a1);
    }
}

kernel void gemv_q6_g32_fused5_w32_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4_0 [[buffer(1)]], device const uchar* hi2_0 [[buffer(2)]], device const half* sc_0 [[buffer(3)]], device bfloat* out_0 [[buffer(4)]],
    device const uchar* lo4_1 [[buffer(5)]], device const uchar* hi2_1 [[buffer(6)]], device const half* sc_1 [[buffer(7)]], device bfloat* out_1 [[buffer(8)]],
    device const uchar* lo4_2 [[buffer(9)]], device const uchar* hi2_2 [[buffer(10)]], device const half* sc_2 [[buffer(11)]], device bfloat* out_2 [[buffer(12)]],
    device const uchar* lo4_3 [[buffer(13)]], device const uchar* hi2_3 [[buffer(14)]], device const half* sc_3 [[buffer(15)]], device bfloat* out_3 [[buffer(16)]],
    device const uchar* lo4_4 [[buffer(17)]], device const uchar* hi2_4 [[buffer(18)]], device const half* sc_4 [[buffer(19)]], device bfloat* out_4 [[buffer(20)]],
    constant FusedQ6Args& p [[buffer(21)]],
    device const bfloat* x_k [[buffer(22)]],
    device const bfloat* x_v [[buffer(23)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int g_row = int(tg_x) * int(tg_size >> 5) + int(tid >> 5);
    const int lane = int(tid & 31u);
    if (g_row >= p.total_N) return;

    int proj = 0;
    if (p.num_projs > 1 && g_row >= p.off[1]) proj = 1;
    if (p.num_projs > 2 && g_row >= p.off[2]) proj = 2;
    if (p.num_projs > 3 && g_row >= p.off[3]) proj = 3;
    if (p.num_projs > 4 && g_row >= p.off[4]) proj = 4;
    const int row = g_row - p.off[proj];
    SELECT_FUSED_Q6_PROJ(proj, lo4, hi2, scales, out_bf16);

    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_sel);

    float acc = 0.0f;
    for (int g = lane; g < num_groups; g += 32) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xbase = g << 3;
        float4 q0, q1;
        float loc = 0.0f;
        decode_q6_8(as_type<uchar4>(lb4.x), h0.x, h0.y, q0, q1);
        loc += dot(q0, float4(x4[xbase + 0])) + dot(q1, float4(x4[xbase + 1]));
        decode_q6_8(as_type<uchar4>(lb4.y), h0.z, h0.w, q0, q1);
        loc += dot(q0, float4(x4[xbase + 2])) + dot(q1, float4(x4[xbase + 3]));
        decode_q6_8(as_type<uchar4>(lb4.z), h1.x, h1.y, q0, q1);
        loc += dot(q0, float4(x4[xbase + 4])) + dot(q1, float4(x4[xbase + 5]));
        decode_q6_8(as_type<uchar4>(lb4.w), h1.z, h1.w, q0, q1);
        loc += dot(q0, float4(x4[xbase + 6])) + dot(q1, float4(x4[xbase + 7]));
        acc = fma(loc, sc, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out_bf16[row] = to_bf(acc);
}

kernel void gemv_q6_g32_fused5_r2_w32_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4_0 [[buffer(1)]], device const uchar* hi2_0 [[buffer(2)]], device const half* sc_0 [[buffer(3)]], device bfloat* out_0 [[buffer(4)]],
    device const uchar* lo4_1 [[buffer(5)]], device const uchar* hi2_1 [[buffer(6)]], device const half* sc_1 [[buffer(7)]], device bfloat* out_1 [[buffer(8)]],
    device const uchar* lo4_2 [[buffer(9)]], device const uchar* hi2_2 [[buffer(10)]], device const half* sc_2 [[buffer(11)]], device bfloat* out_2 [[buffer(12)]],
    device const uchar* lo4_3 [[buffer(13)]], device const uchar* hi2_3 [[buffer(14)]], device const half* sc_3 [[buffer(15)]], device bfloat* out_3 [[buffer(16)]],
    device const uchar* lo4_4 [[buffer(17)]], device const uchar* hi2_4 [[buffer(18)]], device const half* sc_4 [[buffer(19)]], device bfloat* out_4 [[buffer(20)]],
    constant FusedQ6Args& p [[buffer(21)]],
    device const bfloat* x_k [[buffer(22)]],
    device const bfloat* x_v [[buffer(23)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int g_row = int(tg_x) * int(tg_size >> 5) + int(tid >> 5);
    const int lane = int(tid & 31u);
    if (g_row >= p.total_N) return;

    int proj = 0;
    if (p.num_projs > 1 && g_row >= p.off[1]) proj = 1;
    if (p.num_projs > 2 && g_row >= p.off[2]) proj = 2;
    if (p.num_projs > 3 && g_row >= p.off[3]) proj = 3;
    if (p.num_projs > 4 && g_row >= p.off[4]) proj = 4;
    const int row = g_row - p.off[proj];
    const int Np = p.off[proj + 1] - p.off[proj];
    SELECT_FUSED_Q6_PROJ(proj, lo4, hi2, scales, out_bf16);

    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x_sel);
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(K));

    float a0 = 0.0f, a1 = 0.0f;
    for (int g = lane; g < num_groups; g += 32) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xb = g << 3;
        float4 q0, q1;
        float l0 = 0.0f, l1 = 0.0f;
        decode_q6_8(as_type<uchar4>(lb4.x), h0.x, h0.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 0])) + dot(q1, float4(x0[xb + 1]));
        l1 += dot(q0, float4(x1[xb + 0])) + dot(q1, float4(x1[xb + 1]));
        decode_q6_8(as_type<uchar4>(lb4.y), h0.z, h0.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 2])) + dot(q1, float4(x0[xb + 3]));
        l1 += dot(q0, float4(x1[xb + 2])) + dot(q1, float4(x1[xb + 3]));
        decode_q6_8(as_type<uchar4>(lb4.z), h1.x, h1.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 4])) + dot(q1, float4(x0[xb + 5]));
        l1 += dot(q0, float4(x1[xb + 4])) + dot(q1, float4(x1[xb + 5]));
        decode_q6_8(as_type<uchar4>(lb4.w), h1.z, h1.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 6])) + dot(q1, float4(x0[xb + 7]));
        l1 += dot(q0, float4(x1[xb + 6])) + dot(q1, float4(x1[xb + 7]));
        a0 = fma(l0, sc, a0);
        a1 = fma(l1, sc, a1);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        out_bf16[row] = to_bf(a0);
        out_bf16[ulong(Np) + ulong(row)] = to_bf(a1);
    }
}

kernel void gemv_q6_g32_fused5_r3_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4_0 [[buffer(1)]], device const uchar* hi2_0 [[buffer(2)]], device const half* sc_0 [[buffer(3)]], device bfloat* out_0 [[buffer(4)]],
    device const uchar* lo4_1 [[buffer(5)]], device const uchar* hi2_1 [[buffer(6)]], device const half* sc_1 [[buffer(7)]], device bfloat* out_1 [[buffer(8)]],
    device const uchar* lo4_2 [[buffer(9)]], device const uchar* hi2_2 [[buffer(10)]], device const half* sc_2 [[buffer(11)]], device bfloat* out_2 [[buffer(12)]],
    device const uchar* lo4_3 [[buffer(13)]], device const uchar* hi2_3 [[buffer(14)]], device const half* sc_3 [[buffer(15)]], device bfloat* out_3 [[buffer(16)]],
    device const uchar* lo4_4 [[buffer(17)]], device const uchar* hi2_4 [[buffer(18)]], device const half* sc_4 [[buffer(19)]], device bfloat* out_4 [[buffer(20)]],
    constant FusedQ6Args& p [[buffer(21)]],
    device const bfloat* x_k [[buffer(22)]],
    device const bfloat* x_v [[buffer(23)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int sub_in_blk = int(tid >> 4);
    const int sub_lane = int(tid & 15u);
    const int g_row = int(tg_x) * int(tg_size >> 4) + sub_in_blk;
    if (g_row >= p.total_N) return;

    int proj = 0;
    if (p.num_projs > 1 && g_row >= p.off[1]) proj = 1;
    if (p.num_projs > 2 && g_row >= p.off[2]) proj = 2;
    if (p.num_projs > 3 && g_row >= p.off[3]) proj = 3;
    if (p.num_projs > 4 && g_row >= p.off[4]) proj = 4;
    const int row = g_row - p.off[proj];
    const int Np = p.off[proj + 1] - p.off[proj];
    SELECT_FUSED_Q6_PROJ(proj, lo4, hi2, scales, out_bf16);

    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x_sel + 0ul * ulong(K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x_sel + 1ul * ulong(K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x_sel + 2ul * ulong(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 16) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xb = g << 3;
        float4 q0, q1;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
        decode_q6_8(as_type<uchar4>(lb4.x), h0.x, h0.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 0])) + dot(q1, float4(x0[xb + 1]));
        l1 += dot(q0, float4(x1[xb + 0])) + dot(q1, float4(x1[xb + 1]));
        l2 += dot(q0, float4(x2[xb + 0])) + dot(q1, float4(x2[xb + 1]));
        decode_q6_8(as_type<uchar4>(lb4.y), h0.z, h0.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 2])) + dot(q1, float4(x0[xb + 3]));
        l1 += dot(q0, float4(x1[xb + 2])) + dot(q1, float4(x1[xb + 3]));
        l2 += dot(q0, float4(x2[xb + 2])) + dot(q1, float4(x2[xb + 3]));
        decode_q6_8(as_type<uchar4>(lb4.z), h1.x, h1.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 4])) + dot(q1, float4(x0[xb + 5]));
        l1 += dot(q0, float4(x1[xb + 4])) + dot(q1, float4(x1[xb + 5]));
        l2 += dot(q0, float4(x2[xb + 4])) + dot(q1, float4(x2[xb + 5]));
        decode_q6_8(as_type<uchar4>(lb4.w), h1.z, h1.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 6])) + dot(q1, float4(x0[xb + 7]));
        l1 += dot(q0, float4(x1[xb + 6])) + dot(q1, float4(x1[xb + 7]));
        l2 += dot(q0, float4(x2[xb + 6])) + dot(q1, float4(x2[xb + 7]));
        a0 = fma(l0, sc, a0);
        a1 = fma(l1, sc, a1);
        a2 = fma(l2, sc, a2);
    }
    a0 = subwarp_sum_16(a0);
    a1 = subwarp_sum_16(a1);
    a2 = subwarp_sum_16(a2);
    if (sub_lane == 0) {
        out_bf16[0ul * ulong(Np) + ulong(row)] = to_bf(a0);
        out_bf16[1ul * ulong(Np) + ulong(row)] = to_bf(a1);
        out_bf16[2ul * ulong(Np) + ulong(row)] = to_bf(a2);
    }
}

kernel void gemv_q6_g32_fused5_r4_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4_0 [[buffer(1)]], device const uchar* hi2_0 [[buffer(2)]], device const half* sc_0 [[buffer(3)]], device bfloat* out_0 [[buffer(4)]],
    device const uchar* lo4_1 [[buffer(5)]], device const uchar* hi2_1 [[buffer(6)]], device const half* sc_1 [[buffer(7)]], device bfloat* out_1 [[buffer(8)]],
    device const uchar* lo4_2 [[buffer(9)]], device const uchar* hi2_2 [[buffer(10)]], device const half* sc_2 [[buffer(11)]], device bfloat* out_2 [[buffer(12)]],
    device const uchar* lo4_3 [[buffer(13)]], device const uchar* hi2_3 [[buffer(14)]], device const half* sc_3 [[buffer(15)]], device bfloat* out_3 [[buffer(16)]],
    device const uchar* lo4_4 [[buffer(17)]], device const uchar* hi2_4 [[buffer(18)]], device const half* sc_4 [[buffer(19)]], device bfloat* out_4 [[buffer(20)]],
    constant FusedQ6Args& p [[buffer(21)]],
    device const bfloat* x_k [[buffer(22)]],
    device const bfloat* x_v [[buffer(23)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const int sub_in_blk = int(tid >> 4);
    const int sub_lane = int(tid & 15u);
    const int rows_per_tg = int(tg_size_v.x >> 4);
    const int g_row = int(tg_pos.x) * rows_per_tg + sub_in_blk;
    const int rb = int(tg_pos.y) * 4;
    if (g_row >= p.total_N || rb >= p.rows) return;

    int proj = 0;
    if (p.num_projs > 1 && g_row >= p.off[1]) proj = 1;
    if (p.num_projs > 2 && g_row >= p.off[2]) proj = 2;
    if (p.num_projs > 3 && g_row >= p.off[3]) proj = 3;
    if (p.num_projs > 4 && g_row >= p.off[4]) proj = 4;
    const int row = g_row - p.off[proj];
    const int Np = p.off[proj + 1] - p.off[proj];
    SELECT_FUSED_Q6_PROJ(proj, lo4, hi2, scales, out_bf16);

    const int nr = min(4, p.rows - rb);
    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(rb + 0) * ulong(K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(rb + min(1, nr - 1)) * ulong(K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(rb + min(2, nr - 1)) * ulong(K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(rb + min(3, nr - 1)) * ulong(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 16) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const int xb = g << 3;
        float4 q0, q1;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
        decode_q6_8(as_type<uchar4>(lb4.x), h0.x, h0.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 0])) + dot(q1, float4(x0[xb + 1]));
        l1 += dot(q0, float4(x1[xb + 0])) + dot(q1, float4(x1[xb + 1]));
        l2 += dot(q0, float4(x2[xb + 0])) + dot(q1, float4(x2[xb + 1]));
        l3 += dot(q0, float4(x3[xb + 0])) + dot(q1, float4(x3[xb + 1]));
        decode_q6_8(as_type<uchar4>(lb4.y), h0.z, h0.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 2])) + dot(q1, float4(x0[xb + 3]));
        l1 += dot(q0, float4(x1[xb + 2])) + dot(q1, float4(x1[xb + 3]));
        l2 += dot(q0, float4(x2[xb + 2])) + dot(q1, float4(x2[xb + 3]));
        l3 += dot(q0, float4(x3[xb + 2])) + dot(q1, float4(x3[xb + 3]));
        decode_q6_8(as_type<uchar4>(lb4.z), h1.x, h1.y, q0, q1);
        l0 += dot(q0, float4(x0[xb + 4])) + dot(q1, float4(x0[xb + 5]));
        l1 += dot(q0, float4(x1[xb + 4])) + dot(q1, float4(x1[xb + 5]));
        l2 += dot(q0, float4(x2[xb + 4])) + dot(q1, float4(x2[xb + 5]));
        l3 += dot(q0, float4(x3[xb + 4])) + dot(q1, float4(x3[xb + 5]));
        decode_q6_8(as_type<uchar4>(lb4.w), h1.z, h1.w, q0, q1);
        l0 += dot(q0, float4(x0[xb + 6])) + dot(q1, float4(x0[xb + 7]));
        l1 += dot(q0, float4(x1[xb + 6])) + dot(q1, float4(x1[xb + 7]));
        l2 += dot(q0, float4(x2[xb + 6])) + dot(q1, float4(x2[xb + 7]));
        l3 += dot(q0, float4(x3[xb + 6])) + dot(q1, float4(x3[xb + 7]));
        a0 = fma(l0, sc, a0);
        a1 = fma(l1, sc, a1);
        a2 = fma(l2, sc, a2);
        a3 = fma(l3, sc, a3);
    }
    a0 = subwarp_sum_16(a0);
    a1 = subwarp_sum_16(a1);
    a2 = subwarp_sum_16(a2);
    a3 = subwarp_sum_16(a3);
    if (sub_lane == 0) {
        const float vals[4] = {a0, a1, a2, a3};
        for (int r = 0; r < nr; ++r) {
            out_bf16[ulong(rb + r) * ulong(Np) + ulong(row)] = to_bf(vals[r]);
        }
    }
}

kernel void gemv_q6_g32_fused5_r5_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4_0 [[buffer(1)]], device const uchar* hi2_0 [[buffer(2)]], device const half* sc_0 [[buffer(3)]], device bfloat* out_0 [[buffer(4)]],
    device const uchar* lo4_1 [[buffer(5)]], device const uchar* hi2_1 [[buffer(6)]], device const half* sc_1 [[buffer(7)]], device bfloat* out_1 [[buffer(8)]],
    device const uchar* lo4_2 [[buffer(9)]], device const uchar* hi2_2 [[buffer(10)]], device const half* sc_2 [[buffer(11)]], device bfloat* out_2 [[buffer(12)]],
    device const uchar* lo4_3 [[buffer(13)]], device const uchar* hi2_3 [[buffer(14)]], device const half* sc_3 [[buffer(15)]], device bfloat* out_3 [[buffer(16)]],
    device const uchar* lo4_4 [[buffer(17)]], device const uchar* hi2_4 [[buffer(18)]], device const half* sc_4 [[buffer(19)]], device bfloat* out_4 [[buffer(20)]],
    constant FusedQ6Args& p [[buffer(21)]],
    device const bfloat* x_k [[buffer(22)]],
    device const bfloat* x_v [[buffer(23)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int sub_in_blk = int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    const int rows_per_tg = int(tg_size >> 3);
    const int g_row = int(tg_x) * rows_per_tg + sub_in_blk;
    if (g_row >= p.total_N) return;

    int proj = 0;
    if (p.num_projs > 1 && g_row >= p.off[1]) proj = 1;
    if (p.num_projs > 2 && g_row >= p.off[2]) proj = 2;
    if (p.num_projs > 3 && g_row >= p.off[3]) proj = 3;
    if (p.num_projs > 4 && g_row >= p.off[4]) proj = 4;
    const int row = g_row - p.off[proj];
    const int Np = p.off[proj + 1] - p.off[proj];
    SELECT_FUSED_Q6_PROJ(proj, lo4, hi2, scales, out_bf16);

    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x_sel + 0ul * ulong(K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x_sel + 1ul * ulong(K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x_sel + 2ul * ulong(K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x_sel + 3ul * ulong(K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_sel + 4ul * ulong(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 8) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uint lw[4] = {lb4.x, lb4.y, lb4.z, lb4.w};
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const uchar hb[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        const int xb = g << 3;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f, l4 = 0.0f;
        for (int c = 0; c < 4; ++c) {
            float4 q0, q1;
            decode_q6_8(as_type<uchar4>(lw[c]), hb[c * 2], hb[c * 2 + 1], q0, q1);
            const int i0 = xb + c * 2;
            l0 += dot(q0, float4(x0[i0])) + dot(q1, float4(x0[i0 + 1]));
            l1 += dot(q0, float4(x1[i0])) + dot(q1, float4(x1[i0 + 1]));
            l2 += dot(q0, float4(x2[i0])) + dot(q1, float4(x2[i0 + 1]));
            l3 += dot(q0, float4(x3[i0])) + dot(q1, float4(x3[i0 + 1]));
            l4 += dot(q0, float4(x4[i0])) + dot(q1, float4(x4[i0 + 1]));
        }
        a0 = fma(l0, sc, a0);
        a1 = fma(l1, sc, a1);
        a2 = fma(l2, sc, a2);
        a3 = fma(l3, sc, a3);
        a4 = fma(l4, sc, a4);
    }
    a0 = subwarp_sum_8(a0);
    a1 = subwarp_sum_8(a1);
    a2 = subwarp_sum_8(a2);
    a3 = subwarp_sum_8(a3);
    a4 = subwarp_sum_8(a4);
    if (sub_lane == 0) {
        const float vals[5] = {a0, a1, a2, a3, a4};
        for (int r = 0; r < 5; ++r) {
            out_bf16[ulong(r) * ulong(Np) + ulong(row)] = to_bf(vals[r]);
        }
    }
}

kernel void gemv_q6_g32_fused5_r8_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4_0 [[buffer(1)]], device const uchar* hi2_0 [[buffer(2)]], device const half* sc_0 [[buffer(3)]], device bfloat* out_0 [[buffer(4)]],
    device const uchar* lo4_1 [[buffer(5)]], device const uchar* hi2_1 [[buffer(6)]], device const half* sc_1 [[buffer(7)]], device bfloat* out_1 [[buffer(8)]],
    device const uchar* lo4_2 [[buffer(9)]], device const uchar* hi2_2 [[buffer(10)]], device const half* sc_2 [[buffer(11)]], device bfloat* out_2 [[buffer(12)]],
    device const uchar* lo4_3 [[buffer(13)]], device const uchar* hi2_3 [[buffer(14)]], device const half* sc_3 [[buffer(15)]], device bfloat* out_3 [[buffer(16)]],
    device const uchar* lo4_4 [[buffer(17)]], device const uchar* hi2_4 [[buffer(18)]], device const half* sc_4 [[buffer(19)]], device bfloat* out_4 [[buffer(20)]],
    constant FusedQ6Args& p [[buffer(21)]],
    device const bfloat* x_k [[buffer(22)]],
    device const bfloat* x_v [[buffer(23)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const int sub_in_blk = int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    const int rows_per_tg = int(tg_size_v.x >> 3);
    const int g_row = int(tg_pos.x) * rows_per_tg + sub_in_blk;
    const int rb = int(tg_pos.y) * 8;
    if (g_row >= p.total_N || rb >= p.rows) return;

    int proj = 0;
    if (p.num_projs > 1 && g_row >= p.off[1]) proj = 1;
    if (p.num_projs > 2 && g_row >= p.off[2]) proj = 2;
    if (p.num_projs > 3 && g_row >= p.off[3]) proj = 3;
    if (p.num_projs > 4 && g_row >= p.off[4]) proj = 4;
    const int row = g_row - p.off[proj];
    const int Np = p.off[proj + 1] - p.off[proj];
    SELECT_FUSED_Q6_PROJ(proj, lo4, hi2, scales, out_bf16);

    const int nr = min(8, p.rows - rb);
    const int K = p.K;
    const int num_groups = K >> 5;
    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(K >> 2));
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(rb + 0) * ulong(K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(rb + min(1, nr - 1)) * ulong(K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(rb + min(2, nr - 1)) * ulong(K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(rb + min(3, nr - 1)) * ulong(K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(rb + min(4, nr - 1)) * ulong(K));
    device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(rb + min(5, nr - 1)) * ulong(K));
    device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(rb + min(6, nr - 1)) * ulong(K));
    device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x_sel + ulong(rb + min(7, nr - 1)) * ulong(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 8) {
        const float sc = float(r_sc[g]);
        const uint4 lb4 = r_lo16[g];
        const uint2 hb2 = r_hi8[g];
        const uint lw[4] = {lb4.x, lb4.y, lb4.z, lb4.w};
        const uchar4 h0 = as_type<uchar4>(hb2.x);
        const uchar4 h1 = as_type<uchar4>(hb2.y);
        const uchar hb[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        const int xb = g << 3;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
        float l4 = 0.0f, l5 = 0.0f, l6 = 0.0f, l7 = 0.0f;
        for (int c = 0; c < 4; ++c) {
            float4 q0, q1;
            decode_q6_8(as_type<uchar4>(lw[c]), hb[c * 2], hb[c * 2 + 1], q0, q1);
            const int i0 = xb + c * 2;
            l0 += dot(q0, float4(x0[i0])) + dot(q1, float4(x0[i0 + 1]));
            l1 += dot(q0, float4(x1[i0])) + dot(q1, float4(x1[i0 + 1]));
            l2 += dot(q0, float4(x2[i0])) + dot(q1, float4(x2[i0 + 1]));
            l3 += dot(q0, float4(x3[i0])) + dot(q1, float4(x3[i0 + 1]));
            l4 += dot(q0, float4(x4[i0])) + dot(q1, float4(x4[i0 + 1]));
            l5 += dot(q0, float4(x5[i0])) + dot(q1, float4(x5[i0 + 1]));
            l6 += dot(q0, float4(x6[i0])) + dot(q1, float4(x6[i0 + 1]));
            l7 += dot(q0, float4(x7[i0])) + dot(q1, float4(x7[i0 + 1]));
        }
        a0 = fma(l0, sc, a0); a1 = fma(l1, sc, a1); a2 = fma(l2, sc, a2); a3 = fma(l3, sc, a3);
        a4 = fma(l4, sc, a4); a5 = fma(l5, sc, a5); a6 = fma(l6, sc, a6); a7 = fma(l7, sc, a7);
    }
    a0 = subwarp_sum_8(a0); a1 = subwarp_sum_8(a1); a2 = subwarp_sum_8(a2); a3 = subwarp_sum_8(a3);
    a4 = subwarp_sum_8(a4); a5 = subwarp_sum_8(a5); a6 = subwarp_sum_8(a6); a7 = subwarp_sum_8(a7);
    if (sub_lane == 0) {
        const float vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        for (int r = 0; r < nr; ++r) {
            out_bf16[ulong(rb + r) * ulong(Np) + ulong(row)] = to_bf(vals[r]);
        }
    }
}
#undef SELECT_FUSED_Q6_PROJ

// =============================================================================
// 2b. Pass 12 Apple9-Native Lossless Q6 -> Contiguous Q8 Repacking (0.000000 err!)
//     Converts 3-array Q6 (lo4/hi2/scales) -> 16B-aligned contiguous int8 (-32..31)
//     + scales (physically concatenating fused in_proj matrices!). Hits 234 GB/s cold DRAM!
// =============================================================================
struct RepackQ6Args {
    int N;
    int K;
    int dst_row_off;
    int pad;
};

kernel void repack_q6_to_q8_kernel(
    device const uchar* lo4 [[buffer(0)]],
    device const uchar* hi2 [[buffer(1)]],
    device const half* in_scales [[buffer(2)]],
    device char* out_codes [[buffer(3)]],
    device half* out_scales [[buffer(4)]],
    constant RepackQ6Args& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const int row = int(tg_pos.y);
    if (row >= p.N) return;
    const int ng = p.K >> 5;
    const int g = int(tg_pos.x) * int(tg_size_v.x) + int(tid);
    if (g >= ng) return;

    const ulong dst_row = ulong(p.dst_row_off + row);
    out_scales[dst_row * ulong(ng) + ulong(g)] = in_scales[ulong(row) * ulong(ng) + ulong(g)];

    device const uint4* r_lo16 = reinterpret_cast<device const uint4*>(lo4 + ulong(row) * ulong(p.K >> 1));
    device const uint2* r_hi8 = reinterpret_cast<device const uint2*>(hi2 + ulong(row) * ulong(p.K >> 2));
    device char4* dst4 = reinterpret_cast<device char4*>(out_codes + dst_row * ulong(p.K)) + ulong(g << 3);

    const uint4 lb4 = r_lo16[g];
    const uint2 hb2 = r_hi8[g];
    const uchar4 h0 = as_type<uchar4>(hb2.x);
    const uchar4 h1 = as_type<uchar4>(hb2.y);

    auto pack8 = [&](uchar4 lo, uchar ha, uchar hb, int idx0) {
        dst4[idx0 + 0] = char4(
            char(int((lo.x & 0x0fu) | ((ha & 0x03u) << 4)) - 32),
            char(int(((lo.x >> 4) & 0x0fu) | (((ha >> 2) & 0x03u) << 4)) - 32),
            char(int((lo.y & 0x0fu) | (((ha >> 4) & 0x03u) << 4)) - 32),
            char(int(((lo.y >> 4) & 0x0fu) | (((ha >> 6) & 0x03u) << 4)) - 32));
        dst4[idx0 + 1] = char4(
            char(int((lo.z & 0x0fu) | ((hb & 0x03u) << 4)) - 32),
            char(int(((lo.z >> 4) & 0x0fu) | (((hb >> 2) & 0x03u) << 4)) - 32),
            char(int((lo.w & 0x0fu) | (((hb >> 4) & 0x03u) << 4)) - 32),
            char(int(((lo.w >> 4) & 0x0fu) | (((hb >> 6) & 0x03u) << 4)) - 32));
    };
    pack8(as_type<uchar4>(lb4.x), h0.x, h0.y, 0);
    pack8(as_type<uchar4>(lb4.y), h0.z, h0.w, 2);
    pack8(as_type<uchar4>(lb4.z), h1.x, h1.y, 4);
    pack8(as_type<uchar4>(lb4.w), h1.z, h1.w, 6);
}

struct RepackQ8GemvArgs {
    int rows;
    int K;
    int num_projs;
    int total_N;
    int off[6];
};

inline float dot_q8_u4(uint4 v, device const bfloat4* x4) {
    return dot(float4(as_type<char4>(v.x)), float4(x4[0]))
         + dot(float4(as_type<char4>(v.y)), float4(x4[1]))
         + dot(float4(as_type<char4>(v.z)), float4(x4[2]))
         + dot(float4(as_type<char4>(v.w)), float4(x4[3]));
}

kernel void gemv_q8_repack_w8_r1_kernel(
    device const bfloat* x [[buffer(0)]],
    device const char* codes [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device bfloat* out_0 [[buffer(3)]],
    device bfloat* out_1 [[buffer(4)]],
    device bfloat* out_2 [[buffer(5)]],
    device bfloat* out_3 [[buffer(6)]],
    device bfloat* out_4 [[buffer(7)]],
    constant RepackQ8GemvArgs& p [[buffer(8)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int g_row = int(tg_x) * int(tg_size >> 3) + int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    if (g_row >= p.total_N) return;

    const int K = p.K;
    const int ng = K >> 5;
    device const uint4* rc16 = reinterpret_cast<device const uint4*>(codes + ulong(g_row) * ulong(K));
    device const half* rsc = scales + ulong(g_row) * ulong(ng);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    float acc = 0.0f;
    for (int g = sub_lane; g < ng; g += 8) {
        const float sc = float(rsc[g]);
        const uint4 c0 = rc16[g * 2 + 0];
        const uint4 c1 = rc16[g * 2 + 1];
        const int xb = g << 3;
        const float loc = dot_q8_u4(c0, x4 + xb) + dot_q8_u4(c1, x4 + xb + 4);
        acc = fma(loc, sc, acc);
    }
    acc = subwarp_sum_8(acc);
    if (sub_lane == 0) {
        int proj = 0;
        if (p.num_projs > 1 && g_row >= p.off[1]) proj = 1;
        if (p.num_projs > 2 && g_row >= p.off[2]) proj = 2;
        if (p.num_projs > 3 && g_row >= p.off[3]) proj = 3;
        if (p.num_projs > 4 && g_row >= p.off[4]) proj = 4;
        device bfloat* dst = (proj == 0) ? out_0 : ((proj == 1) ? out_1 : ((proj == 2) ? out_2 : ((proj == 3) ? out_3 : out_4)));
        dst[g_row - p.off[proj]] = to_bf(acc);
    }
}

kernel void gemv_q8_repack_w8_r2_kernel(
    device const bfloat* x [[buffer(0)]],
    device const char* codes [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device bfloat* out_0 [[buffer(3)]],
    device bfloat* out_1 [[buffer(4)]],
    device bfloat* out_2 [[buffer(5)]],
    device bfloat* out_3 [[buffer(6)]],
    device bfloat* out_4 [[buffer(7)]],
    constant RepackQ8GemvArgs& p [[buffer(8)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int g_row = int(tg_x) * int(tg_size >> 3) + int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    if (g_row >= p.total_N) return;

    const int K = p.K;
    const int ng = K >> 5;
    device const uint4* rc16 = reinterpret_cast<device const uint4*>(codes + ulong(g_row) * ulong(K));
    device const half* rsc = scales + ulong(g_row) * ulong(ng);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x);
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + ulong(K));

    float a0 = 0.0f, a1 = 0.0f;
    for (int g = sub_lane; g < ng; g += 8) {
        const float sc = float(rsc[g]);
        const uint4 c0 = rc16[g * 2 + 0];
        const uint4 c1 = rc16[g * 2 + 1];
        const int xb = g << 3;
        const float l0 = dot_q8_u4(c0, x0 + xb) + dot_q8_u4(c1, x0 + xb + 4);
        const float l1 = dot_q8_u4(c0, x1 + xb) + dot_q8_u4(c1, x1 + xb + 4);
        a0 = fma(l0, sc, a0);
        a1 = fma(l1, sc, a1);
    }
    a0 = subwarp_sum_8(a0);
    a1 = subwarp_sum_8(a1);
    if (sub_lane == 0) {
        int proj = 0;
        if (p.num_projs > 1 && g_row >= p.off[1]) proj = 1;
        if (p.num_projs > 2 && g_row >= p.off[2]) proj = 2;
        if (p.num_projs > 3 && g_row >= p.off[3]) proj = 3;
        if (p.num_projs > 4 && g_row >= p.off[4]) proj = 4;
        const int row = g_row - p.off[proj];
        const int Np = p.off[proj + 1] - p.off[proj];
        device bfloat* dst = (proj == 0) ? out_0 : ((proj == 1) ? out_1 : ((proj == 2) ? out_2 : ((proj == 3) ? out_3 : out_4)));
        dst[row] = to_bf(a0);
        dst[ulong(Np) + ulong(row)] = to_bf(a1);
    }
}

kernel void gemv_q8_repack_w8_r4_kernel(
    device const bfloat* x [[buffer(0)]],
    device const char* codes [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device bfloat* out_0 [[buffer(3)]],
    device bfloat* out_1 [[buffer(4)]],
    device bfloat* out_2 [[buffer(5)]],
    device bfloat* out_3 [[buffer(6)]],
    device bfloat* out_4 [[buffer(7)]],
    constant RepackQ8GemvArgs& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const int g_row = int(tg_pos.x) * int(tg_size_v.x >> 3) + int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    const int rb = int(tg_pos.y) * 4;
    if (g_row >= p.total_N || rb >= p.rows) return;

    const int nr = min(4, p.rows - rb);
    const int K = p.K;
    const int ng = K >> 5;
    device const uint4* rc16 = reinterpret_cast<device const uint4*>(codes + ulong(g_row) * ulong(K));
    device const half* rsc = scales + ulong(g_row) * ulong(ng);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + 0) * ulong(K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(1, nr - 1)) * ulong(K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(2, nr - 1)) * ulong(K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + ulong(rb + min(3, nr - 1)) * ulong(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int g = sub_lane; g < ng; g += 8) {
        const float sc = float(rsc[g]);
        const uint4 c0 = rc16[g * 2 + 0];
        const uint4 c1 = rc16[g * 2 + 1];
        const int xb = g << 3;
        const float l0 = dot_q8_u4(c0, x0 + xb) + dot_q8_u4(c1, x0 + xb + 4);
        const float l1 = dot_q8_u4(c0, x1 + xb) + dot_q8_u4(c1, x1 + xb + 4);
        const float l2 = dot_q8_u4(c0, x2 + xb) + dot_q8_u4(c1, x2 + xb + 4);
        const float l3 = dot_q8_u4(c0, x3 + xb) + dot_q8_u4(c1, x3 + xb + 4);
        a0 = fma(l0, sc, a0);
        a1 = fma(l1, sc, a1);
        a2 = fma(l2, sc, a2);
        a3 = fma(l3, sc, a3);
    }
    a0 = subwarp_sum_8(a0);
    a1 = subwarp_sum_8(a1);
    a2 = subwarp_sum_8(a2);
    a3 = subwarp_sum_8(a3);
    if (sub_lane == 0) {
        int proj = 0;
        if (p.num_projs > 1 && g_row >= p.off[1]) proj = 1;
        if (p.num_projs > 2 && g_row >= p.off[2]) proj = 2;
        if (p.num_projs > 3 && g_row >= p.off[3]) proj = 3;
        if (p.num_projs > 4 && g_row >= p.off[4]) proj = 4;
        const int row = g_row - p.off[proj];
        const int Np = p.off[proj + 1] - p.off[proj];
        device bfloat* dst = (proj == 0) ? out_0 : ((proj == 1) ? out_1 : ((proj == 2) ? out_2 : ((proj == 3) ? out_3 : out_4)));
        const float vals[4] = {a0, a1, a2, a3};
        for (int r = 0; r < nr; ++r) {
            dst[ulong(rb + r) * ulong(Np) + ulong(row)] = to_bf(vals[r]);
        }
    }
}

kernel void gemv_q8_repack_w8_r5_kernel(
    device const bfloat* x [[buffer(0)]],
    device const char* codes [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device bfloat* out_0 [[buffer(3)]],
    device bfloat* out_1 [[buffer(4)]],
    device bfloat* out_2 [[buffer(5)]],
    device bfloat* out_3 [[buffer(6)]],
    device bfloat* out_4 [[buffer(7)]],
    constant RepackQ8GemvArgs& p [[buffer(8)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int g_row = int(tg_x) * int(tg_size >> 3) + int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    if (g_row >= p.total_N) return;

    const int K = p.K;
    const int ng = K >> 5;
    device const uint4* rc16 = reinterpret_cast<device const uint4*>(codes + ulong(g_row) * ulong(K));
    device const half* rsc = scales + ulong(g_row) * ulong(ng);
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + 0ul * ulong(K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + 1ul * ulong(K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + 2ul * ulong(K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + 3ul * ulong(K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + 4ul * ulong(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    for (int g = sub_lane; g < ng; g += 8) {
        const float sc = float(rsc[g]);
        const uint4 c0 = rc16[g * 2 + 0];
        const uint4 c1 = rc16[g * 2 + 1];
        const int xb = g << 3;
        const float l0 = dot_q8_u4(c0, x0 + xb) + dot_q8_u4(c1, x0 + xb + 4);
        const float l1 = dot_q8_u4(c0, x1 + xb) + dot_q8_u4(c1, x1 + xb + 4);
        const float l2 = dot_q8_u4(c0, x2 + xb) + dot_q8_u4(c1, x2 + xb + 4);
        const float l3 = dot_q8_u4(c0, x3 + xb) + dot_q8_u4(c1, x3 + xb + 4);
        const float l4 = dot_q8_u4(c0, x4 + xb) + dot_q8_u4(c1, x4 + xb + 4);
        a0 = fma(l0, sc, a0); a1 = fma(l1, sc, a1); a2 = fma(l2, sc, a2); a3 = fma(l3, sc, a3); a4 = fma(l4, sc, a4);
    }
    a0 = subwarp_sum_8(a0); a1 = subwarp_sum_8(a1); a2 = subwarp_sum_8(a2); a3 = subwarp_sum_8(a3); a4 = subwarp_sum_8(a4);
    if (sub_lane == 0) {
        int proj = 0;
        if (p.num_projs > 1 && g_row >= p.off[1]) proj = 1;
        if (p.num_projs > 2 && g_row >= p.off[2]) proj = 2;
        if (p.num_projs > 3 && g_row >= p.off[3]) proj = 3;
        if (p.num_projs > 4 && g_row >= p.off[4]) proj = 4;
        const int row = g_row - p.off[proj];
        const int Np = p.off[proj + 1] - p.off[proj];
        device bfloat* dst = (proj == 0) ? out_0 : ((proj == 1) ? out_1 : ((proj == 2) ? out_2 : ((proj == 3) ? out_3 : out_4)));
        dst[0ul * ulong(Np) + ulong(row)] = to_bf(a0);
        dst[1ul * ulong(Np) + ulong(row)] = to_bf(a1);
        dst[2ul * ulong(Np) + ulong(row)] = to_bf(a2);
        dst[3ul * ulong(Np) + ulong(row)] = to_bf(a3);
        dst[4ul * ulong(Np) + ulong(row)] = to_bf(a4);
    }
}

kernel void gemv_q8_g32_kernel(
    device const bfloat* x [[buffer(0)]],
    device const char* codes [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device bfloat* out_bf16 [[buffer(3)]],
    device float* out_fp32 [[buffer(4)]],
    constant GemvArgs& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int sub_in_blk = int(tid >> 3);  // 0..7 (tg=64)
    const int sub_lane = int(tid & 7u);
    const int row = int(tg_x) * 8 + sub_in_blk;
    if (row >= p.N) return;

    const int K = p.K;
    const int num_groups = K >> 5;
    device const char* r_codes = codes + ulong(row) * ulong(K);
    device const half* r_sc = scales + ulong(row) * ulong(num_groups);
    device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);

    float acc = 0.0f;
    for (int g = sub_lane; g < num_groups; g += 8) {
        const float sc = float(r_sc[g]);
        const uint4 c0 = *(reinterpret_cast<device const uint4*>(r_codes + ulong(g) * 32ul));
        const uint4 c1 = *(reinterpret_cast<device const uint4*>(r_codes + ulong(g) * 32ul + 16ul));
        const uint w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const int xbase = g << 3;
        float loc = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const uint pk = w[i];
            const ushort4 xv = x4[xbase + i];
            loc = fma(float(char(pk & 0xffu)), bf_u16(xv.x),
                  fma(float(char((pk >> 8) & 0xffu)), bf_u16(xv.y),
                  fma(float(char((pk >> 16) & 0xffu)), bf_u16(xv.z),
                  fma(float(char((pk >> 24) & 0xffu)), bf_u16(xv.w), loc))));
        }
        acc = fma(loc, sc, acc);
    }
    acc = subwarp_sum_8(acc);
    if (sub_lane == 0) {
        if ((p.flags & 1) != 0) out_bf16[row] = to_bf(acc);
        if ((p.flags & 2) != 0) out_fp32[row] = acc;
    }
}

// Multi-row Q6/Q8 GEMV fallback (tail K % 64 != 0): tg=64, W=8 (8 rows/TG, zero register spill!)
kernel void gemv_batch_q6_g32_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int sub_in_blk = int(tid >> 3);  // 0..7 (tg=64)
    const int sub_lane = int(tid & 7u);
    const int out_row = int(tg_x) * 8 + sub_in_blk;
    if (out_row >= p.N) return;

    const int rows = p.rows;
    const int K = p.K;
    const int num_groups = K >> 5;
    device const uchar* r_lo4 = lo4 + ulong(out_row) * ulong(K >> 1);
    device const uchar* r_hi2 = hi2 + ulong(out_row) * ulong(K >> 2);
    device const half* r_sc = scales + ulong(out_row) * ulong(num_groups);

    for (int rb = 0; rb < rows; rb += 4) {
        const int nr = min(4, rows - rb);
        device const ushort4* x0 = reinterpret_cast<device const ushort4*>(x + ulong(rb + 0) * ulong(K));
        device const ushort4* x1 = reinterpret_cast<device const ushort4*>(x + ulong(rb + min(1, nr - 1)) * ulong(K));
        device const ushort4* x2 = reinterpret_cast<device const ushort4*>(x + ulong(rb + min(2, nr - 1)) * ulong(K));
        device const ushort4* x3 = reinterpret_cast<device const ushort4*>(x + ulong(rb + min(3, nr - 1)) * ulong(K));

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int g = sub_lane; g < num_groups; g += 8) {
            const float sc = float(r_sc[g]);
            const uint4 l4 = *(reinterpret_cast<device const uint4*>(r_lo4 + ulong(g) * 16ul));
            const uint2 h2 = *(reinterpret_cast<device const uint2*>(r_hi2 + ulong(g) * 8ul));
            const uint lw[4] = {l4.x, l4.y, l4.z, l4.w};
            const uint hw[2] = {h2.x, h2.y};
            const int xbase = g << 3;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            for (int b = 0; b < 8; ++b) {
                const uint lw_b = lw[b >> 1];
                const uint hw_b = hw[b >> 2];
                const uint lsh = (b & 1) ? 16u : 0u;
                const uint hsh = uint(b & 3) * 8u;
                const float q0 = float(int(((lw_b >> (lsh + 0u)) & 0xfu) | (((hw_b >> (hsh + 0u)) & 0x3u) << 4)) - 32);
                const float q1 = float(int(((lw_b >> (lsh + 4u)) & 0xfu) | (((hw_b >> (hsh + 2u)) & 0x3u) << 4)) - 32);
                const float q2 = float(int(((lw_b >> (lsh + 8u)) & 0xfu) | (((hw_b >> (hsh + 4u)) & 0x3u) << 4)) - 32);
                const float q3 = float(int(((lw_b >> (lsh + 12u)) & 0xfu) | (((hw_b >> (hsh + 6u)) & 0x3u) << 4)) - 32);
                const ushort4 xv0 = x0[xbase + b];
                l0 = fma(q0, bf_u16(xv0.x), fma(q1, bf_u16(xv0.y), fma(q2, bf_u16(xv0.z), fma(q3, bf_u16(xv0.w), l0))));
                if (nr > 1) {
                    const ushort4 xv1 = x1[xbase + b];
                    l1 = fma(q0, bf_u16(xv1.x), fma(q1, bf_u16(xv1.y), fma(q2, bf_u16(xv1.z), fma(q3, bf_u16(xv1.w), l1))));
                }
                if (nr > 2) {
                    const ushort4 xv2 = x2[xbase + b];
                    l2 = fma(q0, bf_u16(xv2.x), fma(q1, bf_u16(xv2.y), fma(q2, bf_u16(xv2.z), fma(q3, bf_u16(xv2.w), l2))));
                }
                if (nr > 3) {
                    const ushort4 xv3 = x3[xbase + b];
                    l3 = fma(q0, bf_u16(xv3.x), fma(q1, bf_u16(xv3.y), fma(q2, bf_u16(xv3.z), fma(q3, bf_u16(xv3.w), l3))));
                }
            }
            a0 = fma(l0, sc, a0);
            if (nr > 1) a1 = fma(l1, sc, a1);
            if (nr > 2) a2 = fma(l2, sc, a2);
            if (nr > 3) a3 = fma(l3, sc, a3);
        }
        a0 = subwarp_sum_8(a0);
        if (nr > 1) a1 = subwarp_sum_8(a1);
        if (nr > 2) a2 = subwarp_sum_8(a2);
        if (nr > 3) a3 = subwarp_sum_8(a3);
        if (sub_lane == 0) {
            const float vals[4] = {a0, a1, a2, a3};
            for (int r = 0; r < nr; ++r) {
                const ulong oidx = ulong(rb + r) * ulong(p.N) + ulong(out_row);
                if ((p.flags & 1) != 0) out_bf16[oidx] = to_bf(vals[r]);
                if ((p.flags & 2) != 0) out_fp32[oidx] = vals[r];
            }
        }
    }
}

kernel void gemv_batch_q8_g32_kernel(
    device const bfloat* x [[buffer(0)]],
    device const char* codes [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device bfloat* out_bf16 [[buffer(3)]],
    device float* out_fp32 [[buffer(4)]],
    constant GemvArgs& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int sub_in_blk = int(tid >> 3);  // 0..7 (tg=64)
    const int sub_lane = int(tid & 7u);
    const int out_row = int(tg_x) * 8 + sub_in_blk;
    if (out_row >= p.N) return;

    const int rows = p.rows;
    const int K = p.K;
    const int num_groups = K >> 5;
    device const char* r_codes = codes + ulong(out_row) * ulong(K);
    device const half* r_sc = scales + ulong(out_row) * ulong(num_groups);

    for (int rb = 0; rb < rows; rb += 4) {
        const int nr = min(4, rows - rb);
        device const ushort4* x0 = reinterpret_cast<device const ushort4*>(x + ulong(rb + 0) * ulong(K));
        device const ushort4* x1 = reinterpret_cast<device const ushort4*>(x + ulong(rb + min(1, nr - 1)) * ulong(K));
        device const ushort4* x2 = reinterpret_cast<device const ushort4*>(x + ulong(rb + min(2, nr - 1)) * ulong(K));
        device const ushort4* x3 = reinterpret_cast<device const ushort4*>(x + ulong(rb + min(3, nr - 1)) * ulong(K));

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int g = sub_lane; g < num_groups; g += 8) {
            const float sc = float(r_sc[g]);
            const uint4 c0 = *(reinterpret_cast<device const uint4*>(r_codes + ulong(g) * 32ul));
            const uint4 c1 = *(reinterpret_cast<device const uint4*>(r_codes + ulong(g) * 32ul + 16ul));
            const uint w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            const int xbase = g << 3;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            for (int b = 0; b < 8; ++b) {
                const uint pk = w[b];
                const float q0 = float(char(pk & 0xffu));
                const float q1 = float(char((pk >> 8) & 0xffu));
                const float q2 = float(char((pk >> 16) & 0xffu));
                const float q3 = float(char((pk >> 24) & 0xffu));
                const ushort4 xv0 = x0[xbase + b];
                l0 = fma(q0, bf_u16(xv0.x), fma(q1, bf_u16(xv0.y), fma(q2, bf_u16(xv0.z), fma(q3, bf_u16(xv0.w), l0))));
                if (nr > 1) {
                    const ushort4 xv1 = x1[xbase + b];
                    l1 = fma(q0, bf_u16(xv1.x), fma(q1, bf_u16(xv1.y), fma(q2, bf_u16(xv1.z), fma(q3, bf_u16(xv1.w), l1))));
                }
                if (nr > 2) {
                    const ushort4 xv2 = x2[xbase + b];
                    l2 = fma(q0, bf_u16(xv2.x), fma(q1, bf_u16(xv2.y), fma(q2, bf_u16(xv2.z), fma(q3, bf_u16(xv2.w), l2))));
                }
                if (nr > 3) {
                    const ushort4 xv3 = x3[xbase + b];
                    l3 = fma(q0, bf_u16(xv3.x), fma(q1, bf_u16(xv3.y), fma(q2, bf_u16(xv3.z), fma(q3, bf_u16(xv3.w), l3))));
                }
            }
            a0 = fma(l0, sc, a0);
            if (nr > 1) a1 = fma(l1, sc, a1);
            if (nr > 2) a2 = fma(l2, sc, a2);
            if (nr > 3) a3 = fma(l3, sc, a3);
        }
        a0 = subwarp_sum_8(a0);
        if (nr > 1) a1 = subwarp_sum_8(a1);
        if (nr > 2) a2 = subwarp_sum_8(a2);
        if (nr > 3) a3 = subwarp_sum_8(a3);
        if (sub_lane == 0) {
            const float vals[4] = {a0, a1, a2, a3};
            for (int r = 0; r < nr; ++r) {
                const ulong oidx = ulong(rb + r) * ulong(p.N) + ulong(out_row);
                if ((p.flags & 1) != 0) out_bf16[oidx] = to_bf(vals[r]);
                if ((p.flags & 2) != 0) out_fp32[oidx] = vals[r];
            }
        }
    }
}

// =============================================================================
// 2. Roof-Line Apple9 simdgroup_matrix<bfloat,8,8> Dense Prefill GEMM
//    BM=32, BN=64, BK=32, 4 simdgroups (128 threads), 6.75 KiB threadgroup SRAM!
// =============================================================================
constant int kTileStride = 36;  // 32 + 4 padding to avoid bank conflicts

inline void sg_store_dense_tile(
    simdgroup_matrix<float, 8, 8> tile,
    threadgroup float* s_sg,
    device bfloat* out_bf16,
    device float* out_fp32,
    int flags, int r_base, int rows, int c_base, int N, uint lane) {
    if (r_base >= rows || c_base >= N) return;
    simdgroup_store(tile, s_sg, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = 0; e < 2; ++e) {
        const int idx = int(lane) + e * 32;
        const int lr = idx >> 3;
        const int lc = idx & 7;
        const int gr = r_base + lr;
        const int gc = c_base + lc;
        if (gr < rows && gc < N) {
            float v = s_sg[lr * 8 + lc];
            if ((flags & 4) != 0) v = 1.0f / (1.0f + exp(-v));
            else if ((flags & 8) != 0) v = bf_round(v);
            const ulong oidx = ulong(gr) * ulong(N) + ulong(gc);
            if ((flags & 1) != 0) out_bf16[oidx] = to_bf(v);
            if ((flags & 2) != 0) out_fp32[oidx] = v;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Fast coalesced zero-spill BF16 multi-row GEMV (rows=1..32 or small N like loop_gate down N=64..128):
// 1 output row n per 128-thread TG, 4 rows/TG in scalar registers (zero stack spill, single barrier!)
kernel void gemv_batch_bf16_kernel(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* out_bf16 [[buffer(2)]],
    device float* out_fp32 [[buffer(3)]],
    constant GemvArgs& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[4][4];
    const int n = int(tg_pos.x);
    const int r0 = int(tg_pos.y) * 4;
    const int nr = min(4, p.rows - r0);
    if (n >= p.N || nr <= 0) return;

    device const bfloat* wn = w + ulong(n) * ulong(p.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if ((p.K & 3) == 0) {
        const int K4 = p.K >> 2;
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(wn);
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + ulong(r0 + 0) * ulong(p.K));
        if (nr == 1) {
            for (int k4 = int(tid); k4 < K4; k4 += 128) {
                a0 += dot(float4(w4[k4]), float4(x0[k4]));
            }
        } else if (nr == 2) {
            device const bfloat4* x1 = x0 + ulong(K4);
            for (int k4 = int(tid); k4 < K4; k4 += 128) {
                const float4 wf = float4(w4[k4]);
                a0 += dot(wf, float4(x0[k4]));
                a1 += dot(wf, float4(x1[k4]));
            }
        } else {
            device const bfloat4* x1 = x0 + ulong(K4);
            device const bfloat4* x2 = x0 + ulong(2 * K4);
            device const bfloat4* x3 = (nr > 3) ? (x0 + ulong(3 * K4)) : x2;
            for (int k4 = int(tid); k4 < K4; k4 += 128) {
                const float4 wf = float4(w4[k4]);
                a0 += dot(wf, float4(x0[k4]));
                a1 += dot(wf, float4(x1[k4]));
                a2 += dot(wf, float4(x2[k4]));
                if (nr > 3) {
                    a3 += dot(wf, float4(x3[k4]));
                }
            }
        }
    } else {
        for (int k = int(tid); k < p.K; k += 128) {
            const float wk = bf_f(wn[k]);
            a0 = fma(wk, bf_f(x[ulong(r0 + 0) * ulong(p.K) + ulong(k)]), a0);
            if (nr > 1) a1 = fma(wk, bf_f(x[ulong(r0 + 1) * ulong(p.K) + ulong(k)]), a1);
            if (nr > 2) a2 = fma(wk, bf_f(x[ulong(r0 + 2) * ulong(p.K) + ulong(k)]), a2);
            if (nr > 3) a3 = fma(wk, bf_f(x[ulong(r0 + 3) * ulong(p.K) + ulong(k)]), a3);
        }
    }

    const float s0 = simd_sum(a0);
    const float s1 = (nr > 1) ? simd_sum(a1) : 0.0f;
    const float s2 = (nr > 2) ? simd_sum(a2) : 0.0f;
    const float s3 = (nr > 3) ? simd_sum(a3) : 0.0f;
    if (lane == 0u) {
        sh[0][sg] = s0; sh[1][sg] = s1; sh[2][sg] = s2; sh[3][sg] = s3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < nr) {
        const int lr = int(tid);
        float tot = sh[lr][0] + sh[lr][1] + sh[lr][2] + sh[lr][3];
        if ((p.flags & 4) != 0) tot = 1.0f / (1.0f + exp(-tot));
        else if ((p.flags & 8) != 0) tot = bf_round(tot);
        const ulong oidx = ulong(r0 + lr) * ulong(p.N) + ulong(n);
        if ((p.flags & 1) != 0) out_bf16[oidx] = to_bf(tot);
        if ((p.flags & 2) != 0) out_fp32[oidx] = tot;
    }
}

// Roof-Line BM=32, BN=64, BK=32, tg=128 (4 simdgroups each 32x16 = 8 accs, 7.75 KiB SRAM!)
kernel void gemm_bf16_prefill_kernel(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* out_bf16 [[buffer(2)]],
    device float* out_fp32 [[buffer(3)]],
    constant GemvArgs& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sx[32][kTileStride];
    threadgroup bfloat sw[64][kTileStride];
    threadgroup float s_out[4][64];

    const int n0 = int(tg_pos.x) * 64;
    const int t0 = int(tg_pos.y) * 32;
    if (n0 >= p.N || t0 >= p.rows) return;

    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int n_sg_local = int(sg) * 16;
    const int rem = min(32, p.rows - t0);
    const int lr = int(tid >> 2);         // 0..31
    const int lk8 = int(tid & 3u) * 8;    // 0, 8, 16, 24
    const int wn = int(tid >> 1);         // 0..63
    const int lk16 = int(tid & 1u) * 16;  // 0, 16
    const int gr = t0 + lr;
    const int gn = n0 + wn;

    for (int k0 = 0; k0 < p.K; k0 += 32) {
        threadgroup ushort4* sxp = reinterpret_cast<threadgroup ushort4*>(&sx[lr][lk8]);
        if (gr < p.rows && k0 + lk8 + 8 <= p.K && ((p.K & 3) == 0)) {
            device const ushort4* xp = reinterpret_cast<device const ushort4*>(x + ulong(gr) * ulong(p.K) + ulong(k0 + lk8));
            sxp[0] = xp[0]; sxp[1] = xp[1];
        } else {
            for (int j = 0; j < 8; ++j) {
                sx[lr][lk8 + j] = (gr < p.rows && k0 + lk8 + j < p.K)
                                      ? x[ulong(gr) * ulong(p.K) + ulong(k0 + lk8 + j)]
                                      : bfloat(0.0f);
            }
        }
        threadgroup ushort4* swp = reinterpret_cast<threadgroup ushort4*>(&sw[wn][lk16]);
        if (gn < p.N && k0 + lk16 + 16 <= p.K && ((p.K & 3) == 0)) {
            device const ushort4* wp = reinterpret_cast<device const ushort4*>(w + ulong(gn) * ulong(p.K) + ulong(k0 + lk16));
            swp[0] = wp[0]; swp[1] = wp[1]; swp[2] = wp[2]; swp[3] = wp[3];
        } else {
            for (int j = 0; j < 16; ++j) {
                sw[wn][lk16 + j] = (gn < p.N && k0 + lk16 + j < p.K)
                                       ? w[ulong(gn) * ulong(p.K) + ulong(k0 + lk16 + j)]
                                       : bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_matrix<bfloat, 8, 8> mb0, mb1, ma;
            simdgroup_load(mb0, &sw[n_sg_local + 0][ks], kTileStride, ulong2(0, 0), true);
            simdgroup_load(mb1, &sw[n_sg_local + 8][ks], kTileStride, ulong2(0, 0), true);
            simdgroup_load(ma, &sx[0][ks], kTileStride);
            simdgroup_multiply_accumulate(a00, ma, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma, mb1, a01);
            if (rem > 8) {
                simdgroup_load(ma, &sx[8][ks], kTileStride);
                simdgroup_multiply_accumulate(a10, ma, mb0, a10);
                simdgroup_multiply_accumulate(a11, ma, mb1, a11);
            }
            if (rem > 16) {
                simdgroup_load(ma, &sx[16][ks], kTileStride);
                simdgroup_multiply_accumulate(a20, ma, mb0, a20);
                simdgroup_multiply_accumulate(a21, ma, mb1, a21);
            }
            if (rem > 24) {
                simdgroup_load(ma, &sx[24][ks], kTileStride);
                simdgroup_multiply_accumulate(a30, ma, mb0, a30);
                simdgroup_multiply_accumulate(a31, ma, mb1, a31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sg = n0 + n_sg_local;
    sg_store_dense_tile(a00, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 0,  p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a01, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 0,  p.rows, n_sg + 8, p.N, lane);
    sg_store_dense_tile(a10, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 8,  p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a11, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 8,  p.rows, n_sg + 8, p.N, lane);
    sg_store_dense_tile(a20, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 16, p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a21, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 16, p.rows, n_sg + 8, p.N, lane);
    sg_store_dense_tile(a30, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 24, p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a31, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 24, p.rows, n_sg + 8, p.N, lane);
}

kernel void gemm_q6_g32_prefill_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sx[32][kTileStride];
    threadgroup bfloat sw[64][kTileStride];
    threadgroup float s_out[4][64];

    const int n0 = int(tg_pos.x) * 64;
    const int t0 = int(tg_pos.y) * 32;
    if (n0 >= p.N || t0 >= p.rows) return;
    const int num_groups = p.K >> 5;

    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int n_sg_local = int(sg) * 16;
    const int rem = min(32, p.rows - t0);
    const int lr = int(tid >> 2);
    const int lk8 = int(tid & 3u) * 8;
    const int wn = int(tid >> 1);
    const int half_id = int(tid & 1u);
    const int lk16 = half_id * 16;
    const int gr = t0 + lr;
    const int gn = n0 + wn;

    for (int k0 = 0; k0 < p.K; k0 += 32) {
        const int g = k0 >> 5;
        threadgroup ushort4* sxp = reinterpret_cast<threadgroup ushort4*>(&sx[lr][lk8]);
        if (gr < p.rows && k0 + lk8 + 8 <= p.K) {
            device const ushort4* xp = reinterpret_cast<device const ushort4*>(x + ulong(gr) * ulong(p.K) + ulong(k0 + lk8));
            sxp[0] = xp[0]; sxp[1] = xp[1];
        } else {
            sxp[0] = ushort4(0); sxp[1] = ushort4(0);
        }
        threadgroup bfloat4* sw4 = reinterpret_cast<threadgroup bfloat4*>(&sw[wn][lk16]);
        if (gn < p.N) {
            const float sc = float(scales[ulong(gn) * ulong(num_groups) + ulong(g)]);
            const uint2 l2 = *(reinterpret_cast<device const uint2*>(lo4 + ulong(gn) * ulong(p.K >> 1) + ulong(g) * 16ul + ulong(half_id * 8)));
            const uint hv = *(reinterpret_cast<device const uint*>(hi2 + ulong(gn) * ulong(p.K >> 2) + ulong(g) * 8ul + ulong(half_id * 4)));
            const uint lw[2] = {l2.x, l2.y};
            for (int b = 0; b < 4; ++b) {
                const uint lwb = lw[b >> 1];
                const uint lsh = (b & 1) ? 16u : 0u;
                const uint hsh = uint(b) * 8u;
                sw4[b] = bfloat4(
                    to_bf(float(int(((lwb >> (lsh + 0u))  & 0xfu) | (((hv >> (hsh + 0u)) & 0x3u) << 4)) - 32) * sc),
                    to_bf(float(int(((lwb >> (lsh + 4u))  & 0xfu) | (((hv >> (hsh + 2u)) & 0x3u) << 4)) - 32) * sc),
                    to_bf(float(int(((lwb >> (lsh + 8u))  & 0xfu) | (((hv >> (hsh + 4u)) & 0x3u) << 4)) - 32) * sc),
                    to_bf(float(int(((lwb >> (lsh + 12u)) & 0xfu) | (((hv >> (hsh + 6u)) & 0x3u) << 4)) - 32) * sc));
            }
        } else {
            threadgroup ushort4* swp = reinterpret_cast<threadgroup ushort4*>(&sw[wn][lk16]);
            swp[0] = ushort4(0); swp[1] = ushort4(0); swp[2] = ushort4(0); swp[3] = ushort4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_matrix<bfloat, 8, 8> mb0, mb1, ma;
            simdgroup_load(mb0, &sw[n_sg_local + 0][ks], kTileStride, ulong2(0, 0), true);
            simdgroup_load(mb1, &sw[n_sg_local + 8][ks], kTileStride, ulong2(0, 0), true);
            simdgroup_load(ma, &sx[0][ks], kTileStride);
            simdgroup_multiply_accumulate(a00, ma, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma, mb1, a01);
            if (rem > 8) {
                simdgroup_load(ma, &sx[8][ks], kTileStride);
                simdgroup_multiply_accumulate(a10, ma, mb0, a10);
                simdgroup_multiply_accumulate(a11, ma, mb1, a11);
            }
            if (rem > 16) {
                simdgroup_load(ma, &sx[16][ks], kTileStride);
                simdgroup_multiply_accumulate(a20, ma, mb0, a20);
                simdgroup_multiply_accumulate(a21, ma, mb1, a21);
            }
            if (rem > 24) {
                simdgroup_load(ma, &sx[24][ks], kTileStride);
                simdgroup_multiply_accumulate(a30, ma, mb0, a30);
                simdgroup_multiply_accumulate(a31, ma, mb1, a31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sg = n0 + n_sg_local;
    sg_store_dense_tile(a00, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 0,  p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a01, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 0,  p.rows, n_sg + 8, p.N, lane);
    sg_store_dense_tile(a10, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 8,  p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a11, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 8,  p.rows, n_sg + 8, p.N, lane);
    sg_store_dense_tile(a20, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 16, p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a21, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 16, p.rows, n_sg + 8, p.N, lane);
    sg_store_dense_tile(a30, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 24, p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a31, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 24, p.rows, n_sg + 8, p.N, lane);
}

// High-Reuse BM=64, BN=64, BK=32, tg=128 Q6 Prefill GEMM (10.5 KiB SRAM, hoisted ptrs + uint2/uint loads!)
kernel void gemm_q6_g32_prefill_m64_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sx[64][kTileStride];
    threadgroup bfloat sw[64][kTileStride];
    threadgroup float s_out[4][64];

    const int n0 = int(tg_pos.x) * 64;
    const int t0 = int(tg_pos.y) * 64;
    if (n0 >= p.N || t0 >= p.rows) return;
    const int num_groups = p.K >> 5;

    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int m_sg = int(sg >> 1) * 32;
    const int n_sg_local = int(sg & 1u) * 32;
    const int sg_rem = min(32, p.rows - (t0 + m_sg));
    const int wn = int(tid >> 1);         // 0..63
    const int half_id = int(tid & 1u);    // 0..1
    const int lk16 = half_id * 16;
    const int gr = t0 + wn;
    const int gn = n0 + wn;
    const bool valid_gr = (gr < p.rows);
    const bool valid_gn = (gn < p.N);
    device const bfloat* x_row = valid_gr ? (x + ulong(gr) * ulong(p.K)) : x;
    const ulong gn_safe = ulong(valid_gn ? gn : 0);
    device const uint2* l_row = reinterpret_cast<device const uint2*>(lo4 + gn_safe * ulong(p.K >> 1) + ulong(half_id * 8));
    device const uint* h_row = reinterpret_cast<device const uint*>(hi2 + gn_safe * ulong(p.K >> 2) + ulong(half_id * 4));
    device const half* s_row = scales + gn_safe * ulong(num_groups);

    for (int k0 = 0; k0 < p.K; k0 += 32) {
        const int g = k0 >> 5;
        threadgroup ushort4* sxp = reinterpret_cast<threadgroup ushort4*>(&sx[wn][lk16]);
        if (valid_gr && k0 + lk16 + 16 <= p.K) {
            device const ushort4* xp = reinterpret_cast<device const ushort4*>(x_row + ulong(k0 + lk16));
            sxp[0] = xp[0]; sxp[1] = xp[1]; sxp[2] = xp[2]; sxp[3] = xp[3];
        } else {
            sxp[0] = ushort4(0); sxp[1] = ushort4(0); sxp[2] = ushort4(0); sxp[3] = ushort4(0);
        }
        threadgroup bfloat4* sw4 = reinterpret_cast<threadgroup bfloat4*>(&sw[wn][lk16]);
        if (valid_gn) {
            const float sc = float(s_row[g]);
            const float bias = -32.0f * sc;
            const uint2 l2 = l_row[g * 2];
            const uint hv = h_row[g * 2];
            const uint lw[2] = {l2.x, l2.y};
            for (int b = 0; b < 4; ++b) {
                const uint lwb = lw[b >> 1];
                const uint lsh = (b & 1) ? 16u : 0u;
                const uint hsh = uint(b) * 8u;
                sw4[b] = bfloat4(fma(float4(
                    float(((lwb >> (lsh + 0u))  & 0xfu) | (((hv >> (hsh + 0u)) & 0x3u) << 4)),
                    float(((lwb >> (lsh + 4u))  & 0xfu) | (((hv >> (hsh + 2u)) & 0x3u) << 4)),
                    float(((lwb >> (lsh + 8u))  & 0xfu) | (((hv >> (hsh + 4u)) & 0x3u) << 4)),
                    float(((lwb >> (lsh + 12u)) & 0xfu) | (((hv >> (hsh + 6u)) & 0x3u) << 4))), sc, bias));
            }
        } else {
            threadgroup ushort4* swp = reinterpret_cast<threadgroup ushort4*>(&sw[wn][lk16]);
            swp[0] = ushort4(0); swp[1] = ushort4(0); swp[2] = ushort4(0); swp[3] = ushort4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_rem > 0) {
            for (int ks = 0; ks < 32; ks += 8) {
                simdgroup_matrix<bfloat, 8, 8> mb0, mb1, mb2, mb3, ma;
                simdgroup_load(mb0, &sw[n_sg_local + 0][ks],  kTileStride, ulong2(0, 0), true);
                simdgroup_load(mb1, &sw[n_sg_local + 8][ks],  kTileStride, ulong2(0, 0), true);
                simdgroup_load(mb2, &sw[n_sg_local + 16][ks], kTileStride, ulong2(0, 0), true);
                simdgroup_load(mb3, &sw[n_sg_local + 24][ks], kTileStride, ulong2(0, 0), true);
                simdgroup_load(ma, &sx[m_sg + 0][ks], kTileStride);
                simdgroup_multiply_accumulate(a00, ma, mb0, a00);
                simdgroup_multiply_accumulate(a01, ma, mb1, a01);
                simdgroup_multiply_accumulate(a02, ma, mb2, a02);
                simdgroup_multiply_accumulate(a03, ma, mb3, a03);
                if (sg_rem > 8) {
                    simdgroup_load(ma, &sx[m_sg + 8][ks], kTileStride);
                    simdgroup_multiply_accumulate(a10, ma, mb0, a10);
                    simdgroup_multiply_accumulate(a11, ma, mb1, a11);
                    simdgroup_multiply_accumulate(a12, ma, mb2, a12);
                    simdgroup_multiply_accumulate(a13, ma, mb3, a13);
                }
                if (sg_rem > 16) {
                    simdgroup_load(ma, &sx[m_sg + 16][ks], kTileStride);
                    simdgroup_multiply_accumulate(a20, ma, mb0, a20);
                    simdgroup_multiply_accumulate(a21, ma, mb1, a21);
                    simdgroup_multiply_accumulate(a22, ma, mb2, a22);
                    simdgroup_multiply_accumulate(a23, ma, mb3, a23);
                }
                if (sg_rem > 24) {
                    simdgroup_load(ma, &sx[m_sg + 24][ks], kTileStride);
                    simdgroup_multiply_accumulate(a30, ma, mb0, a30);
                    simdgroup_multiply_accumulate(a31, ma, mb1, a31);
                    simdgroup_multiply_accumulate(a32, ma, mb2, a32);
                    simdgroup_multiply_accumulate(a33, ma, mb3, a33);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r_sg = t0 + m_sg;
    const int n_sg = n0 + n_sg_local;
    sg_store_dense_tile(a00, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 0,  p.rows, n_sg + 0,  p.N, lane);
    sg_store_dense_tile(a01, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 0,  p.rows, n_sg + 8,  p.N, lane);
    sg_store_dense_tile(a02, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 0,  p.rows, n_sg + 16, p.N, lane);
    sg_store_dense_tile(a03, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 0,  p.rows, n_sg + 24, p.N, lane);
    sg_store_dense_tile(a10, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 8,  p.rows, n_sg + 0,  p.N, lane);
    sg_store_dense_tile(a11, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 8,  p.rows, n_sg + 8,  p.N, lane);
    sg_store_dense_tile(a12, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 8,  p.rows, n_sg + 16, p.N, lane);
    sg_store_dense_tile(a13, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 8,  p.rows, n_sg + 24, p.N, lane);
    sg_store_dense_tile(a20, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 16, p.rows, n_sg + 0,  p.N, lane);
    sg_store_dense_tile(a21, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 16, p.rows, n_sg + 8,  p.N, lane);
    sg_store_dense_tile(a22, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 16, p.rows, n_sg + 16, p.N, lane);
    sg_store_dense_tile(a23, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 16, p.rows, n_sg + 24, p.N, lane);
    sg_store_dense_tile(a30, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 24, p.rows, n_sg + 0,  p.N, lane);
    sg_store_dense_tile(a31, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 24, p.rows, n_sg + 8,  p.N, lane);
    sg_store_dense_tile(a32, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 24, p.rows, n_sg + 16, p.N, lane);
    sg_store_dense_tile(a33, &s_out[sg][0], out_bf16, out_fp32, p.flags, r_sg + 24, p.rows, n_sg + 24, p.N, lane);
}

kernel void gemm_q8_g32_prefill_kernel(
    device const bfloat* x [[buffer(0)]],
    device const char* codes [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device bfloat* out_bf16 [[buffer(3)]],
    device float* out_fp32 [[buffer(4)]],
    constant GemvArgs& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sx[32][kTileStride];
    threadgroup bfloat sw[64][kTileStride];
    threadgroup float s_out[4][64];

    const int n0 = int(tg_pos.x) * 64;
    const int t0 = int(tg_pos.y) * 32;
    if (n0 >= p.N || t0 >= p.rows) return;
    const int num_groups = p.K >> 5;

    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int n_sg_local = int(sg) * 16;
    const int rem = min(32, p.rows - t0);
    const int lr = int(tid >> 2);
    const int lk8 = int(tid & 3u) * 8;
    const int wn = int(tid >> 1);
    const int half_id = int(tid & 1u);
    const int lk16 = half_id * 16;
    const int gr = t0 + lr;
    const int gn = n0 + wn;

    for (int k0 = 0; k0 < p.K; k0 += 32) {
        const int g = k0 >> 5;
        threadgroup ushort4* sxp = reinterpret_cast<threadgroup ushort4*>(&sx[lr][lk8]);
        if (gr < p.rows && k0 + lk8 + 8 <= p.K) {
            device const ushort4* xp = reinterpret_cast<device const ushort4*>(x + ulong(gr) * ulong(p.K) + ulong(k0 + lk8));
            sxp[0] = xp[0]; sxp[1] = xp[1];
        } else {
            sxp[0] = ushort4(0); sxp[1] = ushort4(0);
        }
        threadgroup bfloat4* sw4 = reinterpret_cast<threadgroup bfloat4*>(&sw[wn][lk16]);
        if (gn < p.N) {
            const float sc = float(scales[ulong(gn) * ulong(num_groups) + ulong(g)]);
            const uint4 cv = *(reinterpret_cast<device const uint4*>(codes + ulong(gn) * ulong(p.K) + ulong(k0 + lk16)));
            const uint w[4] = {cv.x, cv.y, cv.z, cv.w};
            for (int b = 0; b < 4; ++b) {
                const uint pk = w[b];
                sw4[b] = bfloat4(
                    to_bf(float(char(pk & 0xffu)) * sc),
                    to_bf(float(char((pk >> 8) & 0xffu)) * sc),
                    to_bf(float(char((pk >> 16) & 0xffu)) * sc),
                    to_bf(float(char((pk >> 24) & 0xffu)) * sc));
            }
        } else {
            threadgroup ushort4* swp = reinterpret_cast<threadgroup ushort4*>(&sw[wn][lk16]);
            swp[0] = ushort4(0); swp[1] = ushort4(0); swp[2] = ushort4(0); swp[3] = ushort4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_matrix<bfloat, 8, 8> mb0, mb1, ma;
            simdgroup_load(mb0, &sw[n_sg_local + 0][ks], kTileStride, ulong2(0, 0), true);
            simdgroup_load(mb1, &sw[n_sg_local + 8][ks], kTileStride, ulong2(0, 0), true);
            simdgroup_load(ma, &sx[0][ks], kTileStride);
            simdgroup_multiply_accumulate(a00, ma, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma, mb1, a01);
            if (rem > 8) {
                simdgroup_load(ma, &sx[8][ks], kTileStride);
                simdgroup_multiply_accumulate(a10, ma, mb0, a10);
                simdgroup_multiply_accumulate(a11, ma, mb1, a11);
            }
            if (rem > 16) {
                simdgroup_load(ma, &sx[16][ks], kTileStride);
                simdgroup_multiply_accumulate(a20, ma, mb0, a20);
                simdgroup_multiply_accumulate(a21, ma, mb1, a21);
            }
            if (rem > 24) {
                simdgroup_load(ma, &sx[24][ks], kTileStride);
                simdgroup_multiply_accumulate(a30, ma, mb0, a30);
                simdgroup_multiply_accumulate(a31, ma, mb1, a31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sg = n0 + n_sg_local;
    sg_store_dense_tile(a00, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 0,  p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a01, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 0,  p.rows, n_sg + 8, p.N, lane);
    sg_store_dense_tile(a10, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 8,  p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a11, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 8,  p.rows, n_sg + 8, p.N, lane);
    sg_store_dense_tile(a20, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 16, p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a21, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 16, p.rows, n_sg + 8, p.N, lane);
    sg_store_dense_tile(a30, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 24, p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a31, &s_out[sg][0], out_bf16, out_fp32, p.flags, t0 + 24, p.rows, n_sg + 8, p.N, lane);
}

// Roof-Line BM=16, BN=16, BK=64, tg=64 (2 SGs split N -> 0 dead SGs on rows<=8, 4.6 KiB SRAM = 6 TGs/core,
// 1.50x faster on rows=5 & 1.17x faster on rows=8..16 across concurrent QKV + solo Wo layers!)
kernel void gemm_q6_g32_m16_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sx[16][68];
    threadgroup bfloat sw[16][68];
    threadgroup float s_out[2][64];

    const int n0 = int(tg_pos.x) * 16;
    if (n0 >= p.N) return;
    const int num_groups = p.K >> 5;

    simdgroup_matrix<float, 8, 8> a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int n_sg_local = int(sg) * 8;
    const int wn = int(tid >> 2);         // 0..15
    const int half4 = int(tid & 3u);      // 0..3 (4 x 16 elems = 64)
    const int g_loc = half4 >> 1;         // 0..1
    const int half_id = half4 & 1;        // 0..1
    const int lk16 = half4 * 16;
    const int gn = n0 + wn;

    for (int k0 = 0; k0 < p.K; k0 += 64) {
        const int g = (k0 >> 5) + g_loc;
        threadgroup ushort4* sxp = reinterpret_cast<threadgroup ushort4*>(&sx[wn][lk16]);
        if (wn < p.rows && k0 + lk16 + 16 <= p.K) {
            device const ushort4* xp = reinterpret_cast<device const ushort4*>(x + ulong(wn) * ulong(p.K) + ulong(k0 + lk16));
            sxp[0] = xp[0]; sxp[1] = xp[1]; sxp[2] = xp[2]; sxp[3] = xp[3];
        } else {
            sxp[0] = ushort4(0); sxp[1] = ushort4(0); sxp[2] = ushort4(0); sxp[3] = ushort4(0);
        }

        threadgroup bfloat4* sw4 = reinterpret_cast<threadgroup bfloat4*>(&sw[wn][lk16]);
        if (gn < p.N && g < num_groups) {
            const float sc = float(scales[ulong(gn) * ulong(num_groups) + ulong(g)]);
            const float bias = -32.0f * sc;
            const uint2 l2 = *(reinterpret_cast<device const uint2*>(lo4 + ulong(gn) * ulong(p.K >> 1) + ulong(g) * 16ul + ulong(half_id * 8)));
            const uint hv = *(reinterpret_cast<device const uint*>(hi2 + ulong(gn) * ulong(p.K >> 2) + ulong(g) * 8ul + ulong(half_id * 4)));
            const uint lw[2] = {l2.x, l2.y};
            for (int b = 0; b < 4; ++b) {
                const uint lwb = lw[b >> 1];
                const uint lsh = (b & 1) ? 16u : 0u;
                const uint hsh = uint(b) * 8u;
                sw4[b] = bfloat4(fma(float4(
                    float(((lwb >> (lsh + 0u))  & 0xfu) | (((hv >> (hsh + 0u)) & 0x3u) << 4)),
                    float(((lwb >> (lsh + 4u))  & 0xfu) | (((hv >> (hsh + 2u)) & 0x3u) << 4)),
                    float(((lwb >> (lsh + 8u))  & 0xfu) | (((hv >> (hsh + 4u)) & 0x3u) << 4)),
                    float(((lwb >> (lsh + 12u)) & 0xfu) | (((hv >> (hsh + 6u)) & 0x3u) << 4))), sc, bias));
            }
        } else {
            threadgroup ushort4* swp = reinterpret_cast<threadgroup ushort4*>(&sw[wn][lk16]);
            swp[0] = ushort4(0); swp[1] = ushort4(0); swp[2] = ushort4(0); swp[3] = ushort4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 64; ks += 8) {
            simdgroup_matrix<bfloat, 8, 8> mb, ma;
            simdgroup_load(mb, &sw[n_sg_local][ks], 68, ulong2(0, 0), true);
            simdgroup_load(ma, &sx[0][ks], 68);
            simdgroup_multiply_accumulate(a0, ma, mb, a0);
            if (p.rows > 8) {
                simdgroup_load(ma, &sx[8][ks], 68);
                simdgroup_multiply_accumulate(a1, ma, mb, a1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sg = n0 + n_sg_local;
    sg_store_dense_tile(a0, &s_out[sg][0], out_bf16, out_fp32, p.flags, 0, p.rows, n_sg, p.N, lane);
    if (p.rows > 8) {
        sg_store_dense_tile(a1, &s_out[sg][0], out_bf16, out_fp32, p.flags, 8, p.rows, n_sg, p.N, lane);
    }
}

// High-Reuse BM=16, BN=32, BK=32, tg=64 Q6 MMA for large-N (lm_head/DspkMLP) rows=6..16 (3.8 KiB SRAM, 1.3x-1.48x faster!)
kernel void gemm_q6_g32_m16_bn32_kernel(
    device const bfloat* x [[buffer(0)]],
    device const uchar* lo4 [[buffer(1)]],
    device const uchar* hi2 [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    device float* out_fp32 [[buffer(5)]],
    constant GemvArgs& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sx[16][36];
    threadgroup bfloat sw[32][36];
    threadgroup float s_out[2][64];

    const int n0 = int(tg_pos.x) * 32;
    if (n0 >= p.N) return;
    const int num_groups = p.K >> 5;

    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int n_sg_local = int(sg) * 16;
    const int wn = int(tid >> 1);         // 0..31
    const int hid = int(tid & 1u);        // 0..1 (16 elems/thread)
    const int lk16 = hid * 16;
    const int xr = int(tid >> 2);         // 0..15
    const int xk8 = int(tid & 3u) * 8;    // 0..24
    const int gn = n0 + wn;
    const bool valid_x = (xr < p.rows);
    const bool valid_gn = (gn < p.N);
    device const ushort4* x_row = valid_x ? reinterpret_cast<device const ushort4*>(x + ulong(xr) * ulong(p.K)) : nullptr;
    device const uchar4* l_row = valid_gn ? reinterpret_cast<device const uchar4*>(lo4 + ulong(gn) * ulong(p.K >> 1)) : nullptr;
    device const uchar* h_row = valid_gn ? (hi2 + ulong(gn) * ulong(p.K >> 2)) : nullptr;
    device const half* s_row = valid_gn ? (scales + ulong(gn) * ulong(num_groups)) : nullptr;

    for (int g = 0; g < num_groups; ++g) {
        const int k0 = g << 5;
        threadgroup ushort4* sxp = reinterpret_cast<threadgroup ushort4*>(&sx[xr][xk8]);
        if (valid_x) {
            const int xb = (k0 + xk8) >> 2;
            sxp[0] = x_row[xb + 0];
            sxp[1] = x_row[xb + 1];
        } else {
            sxp[0] = ushort4(0);
            sxp[1] = ushort4(0);
        }
        threadgroup bfloat4* sw4 = reinterpret_cast<threadgroup bfloat4*>(&sw[wn][lk16]);
        if (valid_gn) {
            const float sc = float(s_row[g]);
            const int c0 = hid * 2;
            float4 q0, q1;
            decode_q6_8(l_row[g * 4 + c0 + 0], h_row[g * 8 + (c0 + 0) * 2], h_row[g * 8 + (c0 + 0) * 2 + 1], q0, q1);
            sw4[0] = bfloat4(q0 * sc);
            sw4[1] = bfloat4(q1 * sc);
            decode_q6_8(l_row[g * 4 + c0 + 1], h_row[g * 8 + (c0 + 1) * 2], h_row[g * 8 + (c0 + 1) * 2 + 1], q0, q1);
            sw4[2] = bfloat4(q0 * sc);
            sw4[3] = bfloat4(q1 * sc);
        } else {
            threadgroup ushort4* swp = reinterpret_cast<threadgroup ushort4*>(&sw[wn][lk16]);
            swp[0] = ushort4(0); swp[1] = ushort4(0); swp[2] = ushort4(0); swp[3] = ushort4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_matrix<bfloat, 8, 8> mb0, mb1, ma;
            simdgroup_load(mb0, &sw[n_sg_local + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(mb1, &sw[n_sg_local + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_load(ma, &sx[0][ks], 36);
            simdgroup_multiply_accumulate(a00, ma, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma, mb1, a01);
            if (p.rows > 8) {
                simdgroup_load(ma, &sx[8][ks], 36);
                simdgroup_multiply_accumulate(a10, ma, mb0, a10);
                simdgroup_multiply_accumulate(a11, ma, mb1, a11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sg = n0 + n_sg_local;
    sg_store_dense_tile(a00, &s_out[sg][0], out_bf16, out_fp32, p.flags, 0, p.rows, n_sg + 0, p.N, lane);
    sg_store_dense_tile(a01, &s_out[sg][0], out_bf16, out_fp32, p.flags, 0, p.rows, n_sg + 8, p.N, lane);
    if (p.rows > 8) {
        sg_store_dense_tile(a10, &s_out[sg][0], out_bf16, out_fp32, p.flags, 8, p.rows, n_sg + 0, p.N, lane);
        sg_store_dense_tile(a11, &s_out[sg][0], out_bf16, out_fp32, p.flags, 8, p.rows, n_sg + 8, p.N, lane);
    }
}

kernel void gemm_q8_g32_m16_kernel(
    device const bfloat* x [[buffer(0)]],
    device const char* codes [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device bfloat* out_bf16 [[buffer(3)]],
    device float* out_fp32 [[buffer(4)]],
    constant GemvArgs& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sx[16][68];
    threadgroup bfloat sw[16][68];
    threadgroup float s_out[2][64];

    const int n0 = int(tg_pos.x) * 16;
    if (n0 >= p.N) return;
    const int num_groups = p.K >> 5;

    simdgroup_matrix<float, 8, 8> a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int n_sg_local = int(sg) * 8;
    const int wn = int(tid >> 2);
    const int half4 = int(tid & 3u);
    const int g_loc = half4 >> 1;
    const int lk16 = half4 * 16;
    const int gn = n0 + wn;

    for (int k0 = 0; k0 < p.K; k0 += 64) {
        const int g = (k0 >> 5) + g_loc;
        threadgroup ushort4* sxp = reinterpret_cast<threadgroup ushort4*>(&sx[wn][lk16]);
        if (wn < p.rows && k0 + lk16 + 16 <= p.K) {
            device const ushort4* xp = reinterpret_cast<device const ushort4*>(x + ulong(wn) * ulong(p.K) + ulong(k0 + lk16));
            sxp[0] = xp[0]; sxp[1] = xp[1]; sxp[2] = xp[2]; sxp[3] = xp[3];
        } else {
            sxp[0] = ushort4(0); sxp[1] = ushort4(0); sxp[2] = ushort4(0); sxp[3] = ushort4(0);
        }

        threadgroup bfloat4* sw4 = reinterpret_cast<threadgroup bfloat4*>(&sw[wn][lk16]);
        if (gn < p.N && g < num_groups) {
            const float sc = float(scales[ulong(gn) * ulong(num_groups) + ulong(g)]);
            const uint4 cv = *(reinterpret_cast<device const uint4*>(codes + ulong(gn) * ulong(p.K) + ulong(k0 + lk16)));
            const uint w[4] = {cv.x, cv.y, cv.z, cv.w};
            for (int b = 0; b < 4; ++b) {
                const uint pk = w[b];
                sw4[b] = bfloat4(float4(
                    float(char(pk & 0xffu)),
                    float(char((pk >> 8) & 0xffu)),
                    float(char((pk >> 16) & 0xffu)),
                    float(char((pk >> 24) & 0xffu))) * sc);
            }
        } else {
            threadgroup ushort4* swp = reinterpret_cast<threadgroup ushort4*>(&sw[wn][lk16]);
            swp[0] = ushort4(0); swp[1] = ushort4(0); swp[2] = ushort4(0); swp[3] = ushort4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 64; ks += 8) {
            simdgroup_matrix<bfloat, 8, 8> mb, ma;
            simdgroup_load(mb, &sw[n_sg_local][ks], 68, ulong2(0, 0), true);
            simdgroup_load(ma, &sx[0][ks], 68);
            simdgroup_multiply_accumulate(a0, ma, mb, a0);
            if (p.rows > 8) {
                simdgroup_load(ma, &sx[8][ks], 68);
                simdgroup_multiply_accumulate(a1, ma, mb, a1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sg = n0 + n_sg_local;
    sg_store_dense_tile(a0, &s_out[sg][0], out_bf16, out_fp32, p.flags, 0, p.rows, n_sg, p.N, lane);
    if (p.rows > 8) {
        sg_store_dense_tile(a1, &s_out[sg][0], out_bf16, out_fp32, p.flags, 8, p.rows, n_sg, p.N, lane);
    }
}

// =============================================================================
// 3. MoE Router Top-K & Race-Free Atomic-Histogram moe_plan (Zero __match_any_sync!)
// =============================================================================
struct MoeTopkArgs {
    int rows;
    int E;
    int K;
    int has_bias;
    float route_scale;
};

kernel void moe_topk_kernel(
    device const float* scores [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device int* pick [[buffer(2)]],
    device float* wts [[buffer(3)]],
    constant MoeTopkArgs& p [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const ulong row = ulong(tg_x);
    if (p.E <= 128 && tg_size == 32u) {
        // Zero-barrier single-simdgroup fast path (4 elems/lane in registers, 0 threadgroup_barriers!)
        device const float* s_row = scores + row * ulong(p.E);
        const int e0 = int(tid);
        const int e1 = int(tid) + 32;
        const int e2 = int(tid) + 64;
        const int e3 = int(tid) + 96;
        float sel0 = (e0 < p.E) ? (s_row[e0] + ((p.has_bias != 0) ? bias[e0] : 0.0f)) : -INFINITY;
        float sel1 = (e1 < p.E) ? (s_row[e1] + ((p.has_bias != 0) ? bias[e1] : 0.0f)) : -INFINITY;
        float sel2 = (e2 < p.E) ? (s_row[e2] + ((p.has_bias != 0) ? bias[e2] : 0.0f)) : -INFINITY;
        float sel3 = (e3 < p.E) ? (s_row[e3] + ((p.has_bias != 0) ? bias[e3] : 0.0f)) : -INFINITY;

        float chosen[32];
        int chosen_id[32];
        const int K = min(p.K, 32);
        for (int k = 0; k < K; ++k) {
            float v = sel0;
            int id = (e0 < p.E) ? e0 : 0x7fffffff;
            if (e1 < p.E && (sel1 > v || (sel1 == v && e1 < id))) { v = sel1; id = e1; }
            if (e2 < p.E && (sel2 > v || (sel2 == v && e2 < id))) { v = sel2; id = e2; }
            if (e3 < p.E && (sel3 > v || (sel3 == v && e3 < id))) { v = sel3; id = e3; }
            for (ushort o = 16; o > 0; o >>= 1) {
                const float ov = simd_shuffle_xor(v, o);
                const int oi = simd_shuffle_xor(id, o);
                if (ov > v || (ov == v && oi < id)) {
                    v = ov;
                    id = oi;
                }
            }
            if (id == e0) sel0 = -INFINITY;
            else if (id == e1) sel1 = -INFINITY;
            else if (id == e2) sel2 = -INFINITY;
            else if (id == e3) sel3 = -INFINITY;
            if (tid == 0u) {
                chosen_id[k] = id;
                chosen[k] = s_row[id];
            }
        }
        if (tid == 0u) {
            float t = 0.0f;
            for (int k = 0; k < K; ++k) t += chosen[k];
            const float inv_t = p.route_scale / (t + 1e-20f);
            for (int k = 0; k < K; ++k) {
                pick[row * ulong(p.K) + ulong(k)] = chosen_id[k];
                wts[row * ulong(p.K) + ulong(k)] = chosen[k] * inv_t;
            }
        }
        return;
    }

    threadgroup float bv[8];
    threadgroup int bi[8];
    threadgroup float chosen[32];
    threadgroup int chosen_id[32];

    const uint lane = tid & 31u;
    const uint w = tid >> 5;
    const uint nw = tg_size >> 5;

    float sel[4];
    const int per = (p.E + int(tg_size) - 1) / int(tg_size);
    for (int i = 0; i < per && i < 4; ++i) {
        const int e = int(tid) + i * int(tg_size);
        sel[i] = (e < p.E) ? (scores[row * ulong(p.E) + ulong(e)] + ((p.has_bias != 0) ? bias[e] : 0.0f)) : -INFINITY;
    }

    for (int k = 0; k < p.K; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
        for (int i = 0; i < per && i < 4; ++i) {
            const int e = int(tid) + i * int(tg_size);
            if (e < p.E && (sel[i] > v || (sel[i] == v && e < id))) {
                v = sel[i];
                id = e;
            }
        }
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_xor(v, o);
            const int oi = simd_shuffle_xor(id, o);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0u) {
            bv[w] = v;
            bi[w] = id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float m = bv[0];
            int mi = bi[0];
            for (uint i = 1; i < nw; ++i) {
                if (bv[i] > m || (bv[i] == m && bi[i] < mi)) {
                    m = bv[i];
                    mi = bi[i];
                }
            }
            chosen_id[k] = mi;
            chosen[k] = scores[row * ulong(p.E) + ulong(mi)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int got = chosen_id[k];
        if ((got % int(tg_size)) == int(tid)) {
            sel[got / int(tg_size)] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float t = 0.0f;
        for (int k = 0; k < p.K; ++k) t += chosen[k];
        for (int k = 0; k < p.K; ++k) {
            pick[row * ulong(p.K) + ulong(k)] = chosen_id[k];
            wts[row * ulong(p.K) + ulong(k)] = chosen[k] / (t + 1e-20f) * p.route_scale;
        }
    }
}

// Fused MoE Router BF16 + Sigmoid + Bias + Top-K (E <= 128, C <= 2304, 1 TG per row, 5.5 KiB SMEM)
struct RouterTopkArgs {
    int rows;
    int E;
    int C;
    int K;
    int has_bias;
    float route_scale;
};

kernel void router_topk_bf16_kernel(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device int* pick [[buffer(3)]],
    device float* wts [[buffer(4)]],
    constant RouterTopkArgs& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    threadgroup bfloat sm_x[2304];   // 4.5 KiB
    threadgroup float sh_sc[128];    // 512 B
    threadgroup float sh_sel[128];   // 512 B

    const ulong row = ulong(tg_x);
    const int C = p.C;
    const int E = p.E;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    const uint nw = tg_size >> 5;

    device const bfloat* xr = x + row * ulong(C);
    const bool use_smem = (C <= 2304);
    if (use_smem) {
        if ((C & 3) == 0) {
            const int C4 = C >> 2;
            device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(xr);
            threadgroup bfloat4* sx4 = reinterpret_cast<threadgroup bfloat4*>(sm_x);
            for (int c4 = int(tid); c4 < C4; c4 += int(tg_size)) sx4[c4] = xr4[c4];
        } else {
            for (int c = int(tid); c < C; c += int(tg_size)) sm_x[c] = xr[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int C4 = C >> 2;
    const bool vec4 = ((C & 3) == 0);
    for (int e = int(warp); e < E; e += int(nw)) {
        device const bfloat* wr = W + ulong(e) * ulong(C);
        float s = 0.0f;
        if (vec4 && use_smem) {
            threadgroup const bfloat4* x4 = reinterpret_cast<threadgroup const bfloat4*>(sm_x);
            device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(wr);
            for (int c4 = int(lane); c4 < C4; c4 += 32) {
                s += dot(float4(x4[c4]), float4(w4[c4]));
            }
        } else if (vec4) {
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(xr);
            device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(wr);
            for (int c4 = int(lane); c4 < C4; c4 += 32) {
                s += dot(float4(x4[c4]), float4(w4[c4]));
            }
        } else {
            for (int c = int(lane); c < C; c += 32) {
                s = fma(use_smem ? bf_f(sm_x[c]) : bf_f(xr[c]), bf_f(wr[c]), s);
            }
        }
        s = warp_sum(s);
        if (lane == 0u) {
            const float sig = 1.0f / (1.0f + exp(-s));
            sh_sc[e] = sig;
            sh_sel[e] = sig + ((p.has_bias != 0) ? bias[e] : 0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        const int e0 = int(lane);
        const int e1 = int(lane) + 32;
        const int e2 = int(lane) + 64;
        const int e3 = int(lane) + 96;
        float sel0 = (e0 < E) ? sh_sel[e0] : -INFINITY;
        float sel1 = (e1 < E) ? sh_sel[e1] : -INFINITY;
        float sel2 = (e2 < E) ? sh_sel[e2] : -INFINITY;
        float sel3 = (e3 < E) ? sh_sel[e3] : -INFINITY;

        float chosen[32];
        int chosen_id[32];
        const int K = min(p.K, 32);
        for (int k = 0; k < K; ++k) {
            float v = sel0;
            int id = (e0 < E) ? e0 : 0x7fffffff;
            if (e1 < E && (sel1 > v || (sel1 == v && e1 < id))) { v = sel1; id = e1; }
            if (e2 < E && (sel2 > v || (sel2 == v && e2 < id))) { v = sel2; id = e2; }
            if (e3 < E && (sel3 > v || (sel3 == v && e3 < id))) { v = sel3; id = e3; }
            for (ushort o = 16; o > 0; o >>= 1) {
                const float ov = simd_shuffle_xor(v, o);
                const int oi = simd_shuffle_xor(id, o);
                if (ov > v || (ov == v && oi < id)) {
                    v = ov;
                    id = oi;
                }
            }
            if (id == e0) sel0 = -INFINITY;
            else if (id == e1) sel1 = -INFINITY;
            else if (id == e2) sel2 = -INFINITY;
            else if (id == e3) sel3 = -INFINITY;
            if (lane == 0u) {
                chosen_id[k] = id;
                chosen[k] = sh_sc[id];
            }
        }
        if (lane == 0u) {
            float t = 0.0f;
            for (int k = 0; k < K; ++k) t += chosen[k];
            const float inv_t = p.route_scale / (t + 1e-20f);
            for (int k = 0; k < K; ++k) {
                pick[row * ulong(p.K) + ulong(k)] = chosen_id[k];
                wts[row * ulong(p.K) + ulong(k)] = chosen[k] * inv_t;
            }
        }
    }
}

struct MoePlanArgs {
    int rows;
    int top_k;
    int E;
    int tile;
};

kernel void moe_plan_kernel(
    device const int* pick [[buffer(0)]],
    device int* items [[buffer(1)]],
    device int* members [[buffer(2)]],
    device int* item_count [[buffer(3)]],
    constant MoePlanArgs& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    threadgroup atomic_uint cnts[256];
    threadgroup atomic_uint wpos[256];
    threadgroup int firsts[256];
    threadgroup int tile_offs[256];

    const int E = p.E;
    const int total = p.rows * p.top_k;
    if (int(tid) < E) {
        atomic_store_explicit(&cnts[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&wpos[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < total; i += int(tg_size)) {
        const int e = pick[i];
        if (e >= 0 && e < E) {
            atomic_fetch_add_explicit(&cnts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int m_off = 0;
        int it_off = 0;
        for (int e = 0; e < E; ++e) {
            const int c = int(atomic_load_explicit(&cnts[e], memory_order_relaxed));
            firsts[e] = m_off;
            tile_offs[e] = it_off;
            m_off += c;
            it_off += (c + p.tile - 1) / p.tile;
        }
        *item_count = it_off;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < E) {
        const int e = int(tid);
        const int c = int(atomic_load_explicit(&cnts[e], memory_order_relaxed));
        int it = tile_offs[e];
        for (int off = 0; off < c; off += p.tile) {
            items[3 * it + 0] = e;
            items[3 * it + 1] = firsts[e] + off;
            items[3 * it + 2] = min(p.tile, c - off);
            ++it;
        }
    }

    for (int i = int(tid); i < total; i += int(tg_size)) {
        const int e = pick[i];
        if (e >= 0 && e < E) {
            const int rank = int(atomic_fetch_add_explicit(&wpos[e], 1u, memory_order_relaxed));
            members[firsts[e] + rank] = i;
        }
    }
}

// =============================================================================
// 4. 1-Row Decode MoE Kernels (NVFP4, NF3, MXFP8 + Order-Invariant Combine)
// =============================================================================
struct MoeDecodeArgs {
    int top_k;
    int M_or_N;
    int K;
    int pad;
    float gate_cap;
    float up_cap;
};

// (subwarp_sum_16 defined in ink4060_common.h)

inline float dot_nvfp4_16_f(uint2 raw, threadgroup const float4* x4) {
    const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
    float loc = 0.0f;
    loc = fma(e2m1_dev(raw.x >> 0),  a0.x, loc);
    loc = fma(e2m1_dev(raw.x >> 4),  a0.y, loc);
    loc = fma(e2m1_dev(raw.x >> 8),  a0.z, loc);
    loc = fma(e2m1_dev(raw.x >> 12), a0.w, loc);
    loc = fma(e2m1_dev(raw.x >> 16), a1.x, loc);
    loc = fma(e2m1_dev(raw.x >> 20), a1.y, loc);
    loc = fma(e2m1_dev(raw.x >> 24), a1.z, loc);
    loc = fma(e2m1_dev(raw.x >> 28), a1.w, loc);
    loc = fma(e2m1_dev(raw.y >> 0),  a2.x, loc);
    loc = fma(e2m1_dev(raw.y >> 4),  a2.y, loc);
    loc = fma(e2m1_dev(raw.y >> 8),  a2.z, loc);
    loc = fma(e2m1_dev(raw.y >> 12), a2.w, loc);
    loc = fma(e2m1_dev(raw.y >> 16), a3.x, loc);
    loc = fma(e2m1_dev(raw.y >> 20), a3.y, loc);
    loc = fma(e2m1_dev(raw.y >> 24), a3.z, loc);
    loc = fma(e2m1_dev(raw.y >> 28), a3.w, loc);
    return loc;
}

inline float dot_nf3_32_f(uint2 lo, uint hi, threadgroup const float4* x4) {
    float loc = 0.0f;
    for (int b = 0; b < 4; ++b) {
        const float4 xv = x4[b];
        const int i0 = 4 * b;
        loc = fma(nf3_decode_reg(((lo.x >> (2 * (i0 + 0))) & 3u) | (((hi >> (i0 + 0)) & 1u) << 2)), xv.x, loc);
        loc = fma(nf3_decode_reg(((lo.x >> (2 * (i0 + 1))) & 3u) | (((hi >> (i0 + 1)) & 1u) << 2)), xv.y, loc);
        loc = fma(nf3_decode_reg(((lo.x >> (2 * (i0 + 2))) & 3u) | (((hi >> (i0 + 2)) & 1u) << 2)), xv.z, loc);
        loc = fma(nf3_decode_reg(((lo.x >> (2 * (i0 + 3))) & 3u) | (((hi >> (i0 + 3)) & 1u) << 2)), xv.w, loc);
    }
    for (int b = 0; b < 4; ++b) {
        const float4 xv = x4[4 + b];
        const int i0 = 4 * b;
        loc = fma(nf3_decode_reg(((lo.y >> (2 * (i0 + 0))) & 3u) | (((hi >> (16 + i0 + 0)) & 1u) << 2)), xv.x, loc);
        loc = fma(nf3_decode_reg(((lo.y >> (2 * (i0 + 1))) & 3u) | (((hi >> (16 + i0 + 1)) & 1u) << 2)), xv.y, loc);
        loc = fma(nf3_decode_reg(((lo.y >> (2 * (i0 + 2))) & 3u) | (((hi >> (16 + i0 + 2)) & 1u) << 2)), xv.z, loc);
        loc = fma(nf3_decode_reg(((lo.y >> (2 * (i0 + 3))) & 3u) | (((hi >> (16 + i0 + 3)) & 1u) << 2)), xv.w, loc);
    }
    return loc;
}

inline float dot_nvfp4_16_l1_dec(uint2 raw, device const ushort4* x4) {
    const ushort4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
    float loc = 0.0f;
    loc = fma(e2m1_dev(raw.x >> 0),  bf_u16(a0.x), loc);
    loc = fma(e2m1_dev(raw.x >> 4),  bf_u16(a0.y), loc);
    loc = fma(e2m1_dev(raw.x >> 8),  bf_u16(a0.z), loc);
    loc = fma(e2m1_dev(raw.x >> 12), bf_u16(a0.w), loc);
    loc = fma(e2m1_dev(raw.x >> 16), bf_u16(a1.x), loc);
    loc = fma(e2m1_dev(raw.x >> 20), bf_u16(a1.y), loc);
    loc = fma(e2m1_dev(raw.x >> 24), bf_u16(a1.z), loc);
    loc = fma(e2m1_dev(raw.x >> 28), bf_u16(a1.w), loc);
    loc = fma(e2m1_dev(raw.y >> 0),  bf_u16(a2.x), loc);
    loc = fma(e2m1_dev(raw.y >> 4),  bf_u16(a2.y), loc);
    loc = fma(e2m1_dev(raw.y >> 8),  bf_u16(a2.z), loc);
    loc = fma(e2m1_dev(raw.y >> 12), bf_u16(a2.w), loc);
    loc = fma(e2m1_dev(raw.y >> 16), bf_u16(a3.x), loc);
    loc = fma(e2m1_dev(raw.y >> 20), bf_u16(a3.y), loc);
    loc = fma(e2m1_dev(raw.y >> 24), bf_u16(a3.z), loc);
    loc = fma(e2m1_dev(raw.y >> 28), bf_u16(a3.w), loc);
    return loc;
}

inline float dot_nvfp4_16_f4(uint2 rw, device const bfloat4* x4) {
    return dot(float4(e2m1_dev(rw.x >> 0),  e2m1_dev(rw.x >> 4),  e2m1_dev(rw.x >> 8),  e2m1_dev(rw.x >> 12)), float4(x4[0]))
         + dot(float4(e2m1_dev(rw.x >> 16), e2m1_dev(rw.x >> 20), e2m1_dev(rw.x >> 24), e2m1_dev(rw.x >> 28)), float4(x4[1]))
         + dot(float4(e2m1_dev(rw.y >> 0),  e2m1_dev(rw.y >> 4),  e2m1_dev(rw.y >> 8),  e2m1_dev(rw.y >> 12)), float4(x4[2]))
         + dot(float4(e2m1_dev(rw.y >> 16), e2m1_dev(rw.y >> 20), e2m1_dev(rw.y >> 24), e2m1_dev(rw.y >> 28)), float4(x4[3]));
}

// Apple9 Roof-Line NVFP4 W13+SwiGLU Decode (100% IEEE-754 FP32, ZERO SMEM -> 227 GB/s real-model cold DRAM!):
// tg=256 (16 contiguous rows/tg = 8 gate/up pairs, W=16 -> 128-byte coalesced, 1152 TGs!)
kernel void moe_nvfp4_w13_swiglu_decode_kernel(
    device const bfloat* x [[buffer(0)]],
    device const int* expert_ids [[buffer(1)]],
    device const uchar* codes [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device const float* amax [[buffer(4)]],
    device const float* outer_den [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant MoeDecodeArgs& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int sub_in_blk = int(tid >> 4);
    const int sub_lane = int(tid & 15u);
    const int rows_per_tg = int(tg_size >> 4);
    const int row_in_e = int(tg_pos.x) * rows_per_tg + sub_in_blk;
    const int m = row_in_e >> 1;
    const int slot = int(tg_pos.y);

    float acc = 0.0f;
    if (row_in_e < 2 * p.M_or_N) {
        const int e = expert_ids[slot];
        const float outer = bf_round(amax[e]) / bf_round(outer_den[0]);
        const int num_g16 = p.K >> 4;
        const ulong ridx = ulong(e) * ulong(2 * p.M_or_N) + ulong(row_in_e);
        device const uint2* cg = reinterpret_cast<device const uint2*>(codes + ridx * ulong(p.K >> 1));
        device const uchar* sg_ptr = scales + ridx * ulong(num_g16);
        device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
        for (int g = sub_lane; g < num_g16; g += 16) {
            const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
            acc = fma(dot_nvfp4_16_f4(cg[g], x4 + g * 4), sc, acc);
        }
    }
    acc = subwarp_sum_16(acc);
    const float raw_u = simd_shuffle_xor(acc, 16);
    if ((sub_in_blk & 1) == 0 && sub_lane == 0 && m < p.M_or_N) {
        const float g_bf = bf_round(acc);
        const float u_bf = bf_round(raw_u);
        const float g = p.gate_cap * tanh(g_bf / p.gate_cap);
        const float u = p.up_cap * tanh(u_bf / p.up_cap);
        const float sig = 1.0f / (1.0f + exp(-g_bf));
        out[ulong(slot) * ulong(p.M_or_N) + ulong(m)] = to_bf(g * sig * u);
    }
}

inline float dot_nf3_32_l1_dec(uint2 lo, uint hi, device const bfloat4* x4) {
    float loc = 0.0f;
    for (int b = 0; b < 4; ++b) {
        const int i0 = 4 * b;
        const float4 wv = float4(
            nf3_decode_reg(((lo.x >> (2 * (i0 + 0))) & 3u) | (((hi >> (i0 + 0)) & 1u) << 2)),
            nf3_decode_reg(((lo.x >> (2 * (i0 + 1))) & 3u) | (((hi >> (i0 + 1)) & 1u) << 2)),
            nf3_decode_reg(((lo.x >> (2 * (i0 + 2))) & 3u) | (((hi >> (i0 + 2)) & 1u) << 2)),
            nf3_decode_reg(((lo.x >> (2 * (i0 + 3))) & 3u) | (((hi >> (i0 + 3)) & 1u) << 2)));
        loc += dot(wv, float4(x4[b]));
    }
    for (int b = 0; b < 4; ++b) {
        const int i0 = 4 * b;
        const float4 wv = float4(
            nf3_decode_reg(((lo.y >> (2 * (i0 + 0))) & 3u) | (((hi >> (16 + i0 + 0)) & 1u) << 2)),
            nf3_decode_reg(((lo.y >> (2 * (i0 + 1))) & 3u) | (((hi >> (16 + i0 + 1)) & 1u) << 2)),
            nf3_decode_reg(((lo.y >> (2 * (i0 + 2))) & 3u) | (((hi >> (16 + i0 + 2)) & 1u) << 2)),
            nf3_decode_reg(((lo.y >> (2 * (i0 + 3))) & 3u) | (((hi >> (16 + i0 + 3)) & 1u) << 2)));
        loc += dot(wv, float4(x4[4 + b]));
    }
    return loc;
}

inline float dot_nf3_32_l1_dec(uint2 lo, uint hi, device const ushort4* x4) {
    return dot_nf3_32_l1_dec(lo, hi, reinterpret_cast<device const bfloat4*>(x4));
}

// Apple9 Roof-Line NVFP4 W2 Decode (100% IEEE-754 FP32, ZERO SMEM + kE2M1Lut -> 200+ GB/s real-model cold DRAM!):
// tg=256, W=8 (72/8=9 exact iters, 32 rows/tg), L1-resident act_slot (2.3 KiB)!
kernel void moe_nvfp4_w2_split_decode_kernel(
    device const bfloat* act [[buffer(0)]],
    device const int* expert_ids [[buffer(1)]],
    device const uchar* codes [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device const float* amax [[buffer(4)]],
    device const float* outer_den [[buffer(5)]],
    device bfloat* scratch_w2 [[buffer(6)]],
    constant MoeDecodeArgs& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int slot = int(tg_pos.y);
    const int sub_in_blk = int(tid >> 3);  // 0..31 (32 rows/tg, W=8 lanes/row)
    const int sub_lane = int(tid & 7u);    // 0..7
    const int rows_per_tg = int(tg_size >> 3);
    const int row = int(tg_pos.x) * rows_per_tg + sub_in_blk;
    if (row >= p.M_or_N) return;

    const int e = expert_ids[slot];
    const float outer = bf_round(amax[e]) / bf_round(outer_den[0]);
    const int num_g16 = p.K >> 4;
    const ulong ridx = ulong(e) * ulong(p.M_or_N) + ulong(row);
    device const uint2* cg = reinterpret_cast<device const uint2*>(codes + ridx * ulong(p.K >> 1));
    device const uchar* sg_ptr = scales + ridx * ulong(num_g16);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(act + ulong(slot) * ulong(p.K));

    float acc = 0.0f;
    for (int g = sub_lane; g < num_g16; g += 8) {
        const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
        acc = fma(dot_nvfp4_16_f4(cg[g], x4 + g * 4), sc, acc);
    }
    acc = subwarp_sum_8(acc);
    if (sub_lane == 0) scratch_w2[ulong(slot) * ulong(p.M_or_N) + ulong(row)] = to_bf(acc);
}

// Apple9 Roof-Line NF3 W13+SwiGLU Decode (100% IEEE-754 FP32, ZERO SMEM + kNF3Lut -> 191 GB/s!):
// tg=256 (32 contiguous rows/tg = 16 gate/up pairs, W=8 -> 72/8=9 exact iters!)
kernel void moe_nf3_w13_swiglu_decode_kernel(
    device const bfloat* x [[buffer(0)]],
    device const int* expert_ids [[buffer(1)]],
    device const uint* lo2 [[buffer(2)]],
    device const uint* hi1 [[buffer(3)]],
    device const uchar* scales [[buffer(4)]],
    device const float* outer_arr [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant MoeDecodeArgs& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int sub_in_blk = int(tid >> 3);
    const int sub_lane = int(tid & 7u);
    const int rows_per_tg = int(tg_size >> 3);
    const int row_in_e = int(tg_pos.x) * rows_per_tg + sub_in_blk;
    const int m = row_in_e >> 1;
    const int slot = int(tg_pos.y);

    float acc = 0.0f;
    if (row_in_e < 2 * p.M_or_N) {
        const int e = expert_ids[slot];
        const float outer = outer_arr[e];
        const int num_g = p.K >> 5;
        const ulong gpr = ulong(num_g);
        const ulong ridx = ulong(e) * ulong(2 * p.M_or_N) + ulong(row_in_e);
        device const uint2* lg = reinterpret_cast<device const uint2*>(lo2 + ridx * gpr * 2ul);
        device const uint* hg = hi1 + ridx * gpr;
        device const uchar* sg_ptr = scales + ridx * gpr;
        device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
        for (int g = sub_lane; g < num_g; g += 8) {
            const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
            acc = fma(dot_nf3_32_l1_dec(lg[g], hg[g], x4 + g * 8), sc, acc);
        }
    }
    acc = subwarp_sum_8(acc);
    const float raw_u = simd_shuffle_xor(acc, 8);
    if ((sub_in_blk & 1) == 0 && sub_lane == 0 && m < p.M_or_N) {
        const float g_bf = bf_round(acc);
        const float u_bf = bf_round(raw_u);
        const float g = p.gate_cap * tanh(g_bf / p.gate_cap);
        const float u = p.up_cap * tanh(u_bf / p.up_cap);
        const float sig = 1.0f / (1.0f + exp(-g_bf));
        out[ulong(slot) * ulong(p.M_or_N) + ulong(m)] = to_bf(g * sig * u);
    }
}

// Apple9 Roof-Line NF3 W2 Decode (100% IEEE-754 FP32, ZERO SMEM + kNF3Lut!):
// tg=128, W=8 (64B coalesced lo2 + 32B hi1, 16 rows/tg -> 1152 TGs hiding cold-DRAM latency!)
kernel void moe_nf3_w2_split_decode_kernel(
    device const bfloat* act [[buffer(0)]],
    device const int* expert_ids [[buffer(1)]],
    device const uint* lo2 [[buffer(2)]],
    device const uint* hi1 [[buffer(3)]],
    device const uchar* scales [[buffer(4)]],
    device const float* outer_arr [[buffer(5)]],
    device bfloat* scratch_w2 [[buffer(6)]],
    constant MoeDecodeArgs& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int slot = int(tg_pos.y);
    const int sub_in_blk = int(tid >> 3);  // 0..15 (16 rows/tg, W=8 lanes/row)
    const int sub_lane = int(tid & 7u);    // 0..7
    const int rows_per_tg = int(tg_size >> 3);
    const int row = int(tg_pos.x) * rows_per_tg + sub_in_blk;
    if (row >= p.M_or_N) return;

    const int e = expert_ids[slot];
    const float outer = outer_arr[e];
    const int num_g = p.K >> 5;
    const ulong gpr = ulong(num_g);
    const ulong ridx = ulong(e) * ulong(p.M_or_N) + ulong(row);
    device const uint2* l0 = reinterpret_cast<device const uint2*>(lo2 + ridx * gpr * 2ul);
    device const uint* h0 = hi1 + ridx * gpr;
    device const uchar* s0 = scales + ridx * gpr;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(act + ulong(slot) * ulong(p.K));

    float acc = 0.0f;
    for (int g = sub_lane; g < num_g; g += 8) {
        const float sc = e4m3_dev(uint(s0[g])) * outer;
        acc = fma(dot_nf3_32_l1_dec(l0[g], h0[g], x4 + g * 8), sc, acc);
    }
    acc = subwarp_sum_8(acc);
    if (sub_lane == 0) scratch_w2[ulong(slot) * ulong(p.M_or_N) + ulong(row)] = to_bf(acc);
}

kernel void moe_mxfp8_w13_swiglu_decode_kernel(
    device const bfloat* x [[buffer(0)]],
    device const int* expert_ids [[buffer(1)]],
    device const uchar* codes [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant MoeDecodeArgs& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int s = int(tg_pos.y);
    if (s >= p.top_k) return;
    const int e = expert_ids[s];
    if (e < 0) return;

    const int sub = int(tid >> 3);
    const int l = int(tid & 7u);
    const int m = int(tg_pos.x) * 16 + sub;
    if (m >= p.M_or_N) return;

    const ulong N2 = ulong(2 * p.M_or_N);
    const ulong num_g = ulong(p.K >> 5);
    const ulong rg = ulong(e) * N2 + ulong(2 * m);
    const ulong ru = rg + 1ul;
    device const uchar* cg_row = codes + rg * ulong(p.K);
    device const uchar* cu_row = codes + ru * ulong(p.K);
    device const uchar* sg_row = scales + rg * num_g;
    device const uchar* su_row = scales + ru * num_g;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int k = 0; k < p.K; k += 32) {
        const int g_idx = k >> 5;
        const float sc_g = e8m0_dev(uint(sg_row[g_idx]));
        const float sc_u = e8m0_dev(uint(su_row[g_idx]));
        const ushort4 xv = *(reinterpret_cast<device const ushort4*>(x + k + l * 4));
        const float x0 = bf_u16(xv.x), x1 = bf_u16(xv.y), x2 = bf_u16(xv.z), x3 = bf_u16(xv.w);

        const uint cg = *(reinterpret_cast<device const uint*>(cg_row + k + l * 4));
        float dg = e4m3_dev(cg & 0xffu) * x0;
        dg = fma(e4m3_dev((cg >> 8) & 0xffu), x1, dg);
        dg = fma(e4m3_dev((cg >> 16) & 0xffu), x2, dg);
        dg = fma(e4m3_dev((cg >> 24) & 0xffu), x3, dg);
        acc_g = fma(dg, sc_g, acc_g);

        const uint cu = *(reinterpret_cast<device const uint*>(cu_row + k + l * 4));
        float du = e4m3_dev(cu & 0xffu) * x0;
        du = fma(e4m3_dev((cu >> 8) & 0xffu), x1, du);
        du = fma(e4m3_dev((cu >> 16) & 0xffu), x2, du);
        du = fma(e4m3_dev((cu >> 24) & 0xffu), x3, du);
        acc_u = fma(du, sc_u, acc_u);
    }

    acc_g = subwarp_sum_8(acc_g);
    acc_u = subwarp_sum_8(acc_u);
    if (l == 0) {
        const float g_bf = bf_round(acc_g);
        const float u_bf = bf_round(acc_u);
        const float gv = p.gate_cap * tanh(g_bf / p.gate_cap);
        const float uv = p.up_cap * tanh(u_bf / p.up_cap);
        const float sig = 1.0f / (1.0f + exp(-g_bf));
        out[ulong(s) * ulong(p.M_or_N) + ulong(m)] = to_bf(gv * sig * uv);
    }
}

kernel void moe_mxfp8_w2_decode_kernel(
    device const bfloat* act [[buffer(0)]],
    device const int* expert_ids [[buffer(1)]],
    device const uchar* codes [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device bfloat* scratch_w2 [[buffer(4)]],
    constant MoeDecodeArgs& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int s = int(tg_pos.y);
    if (s >= p.top_k) return;
    const int e = expert_ids[s];
    if (e < 0) return;

    const int sub = int(tid >> 3);
    const int l = int(tid & 7u);
    const int n = int(tg_pos.x) * 16 + sub;
    if (n >= p.M_or_N) return;

    const ulong num_g = ulong(p.K >> 5);
    const ulong r = ulong(e) * ulong(p.M_or_N) + ulong(n);
    device const uchar* c_row = codes + r * ulong(p.K);
    device const uchar* s_row = scales + r * num_g;
    device const bfloat* a_row = act + ulong(s) * ulong(p.K);

    float acc = 0.0f;
    for (int k = 0; k < p.K; k += 32) {
        const float sc = e8m0_dev(uint(s_row[k >> 5]));
        const ushort4 xv = *(reinterpret_cast<device const ushort4*>(a_row + k + l * 4));
        const uint cw = *(reinterpret_cast<device const uint*>(c_row + k + l * 4));
        float d = e4m3_dev(cw & 0xffu) * bf_u16(xv.x);
        d = fma(e4m3_dev((cw >> 8) & 0xffu), bf_u16(xv.y), d);
        d = fma(e4m3_dev((cw >> 16) & 0xffu), bf_u16(xv.z), d);
        d = fma(e4m3_dev((cw >> 24) & 0xffu), bf_u16(xv.w), d);
        acc = fma(d, sc, acc);
    }
    acc = subwarp_sum_8(acc);
    if (l == 0) scratch_w2[ulong(s) * ulong(p.M_or_N) + ulong(n)] = to_bf(acc);
}

struct MoeCombineArgs {
    int rows;
    int top_k;
    int N;
    int pad;
};

kernel void moe_combine_batch_kernel(
    device const bfloat* scratch_w2 [[buffer(0)]],
    device const int* pick [[buffer(1)]],
    device const float* wts [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant MoeCombineArgs& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    threadgroup int s_pair[32];
    threadgroup float s_wt[32];
    threadgroup int s_cnt;

    const int r = int(tg_pos.y);
    if (r >= p.rows) return;
    const int clamped_k = min(p.top_k, 32);

    if (tid == 0u) {
        uint seen = 0u;
        int cnt = 0;
        for (int n = 0; n < clamped_k; ++n) {
            int best = -1;
            int best_id = 0;
            for (int s = 0; s < clamped_k; ++s) {
                if ((seen & (1u << s)) != 0u) continue;
                const int eid = pick[r * p.top_k + s];
                if (eid < 0) continue;
                if (best < 0 || eid < best_id) {
                    best = s;
                    best_id = eid;
                }
            }
            if (best < 0) break;
            seen |= (1u << best);
            const int pair = r * p.top_k + best;
            s_pair[cnt] = pair;
            s_wt[cnt] = wts[pair];
            ++cnt;
        }
        s_cnt = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int c = int(tg_pos.x) * int(tg_size) + int(tid);
    if (c >= p.N) return;
    const int cnt = s_cnt;
    float total = 0.0f;
    for (int n = 0; n < cnt; ++n) {
        const float term = s_wt[n] * bf_f(scratch_w2[ulong(s_pair[n]) * ulong(p.N) + ulong(c)]);
        total = total + term;
    }
    out[ulong(r) * ulong(p.N) + ulong(c)] = to_bf(total);
}

// =============================================================================
// 5. Roof-Line Grouped Expert MoE (Prefill <=64 & Joint Verify m16 <=16)
//    Uses Apple9 simdgroup_matrix<bfloat,8,8>: reads each expert weight ONCE!
//    Supports any tile cnt <= 64 (iterates 2x32 row sub-blocks if cnt > 32).
// =============================================================================
struct MoeGroupArgs {
    int top_k;
    int M_or_N;
    int K;
    int is_w13;     // 1 = W13 + SwiGLU, 0 = W2
    float gate_cap;
    float up_cap;
};

inline void sg_store_tile_w13(
    simdgroup_matrix<float, 8, 8> tile,
    threadgroup float* s_sg,
    threadgroup const int* sm_pair,
    int lr_base, int cnt,
    device bfloat* act_out,
    int c_base, int M, float gate_cap, float up_cap,
    uint lane) {
    if (lr_base >= cnt || c_base >= 2 * M) return;
    simdgroup_store(tile, s_sg, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const int lr = int(lane >> 2);         // 0..7
    const int pair_in_8 = int(lane & 3u);  // 0..3
    const int idx_r = lr_base + lr;
    const int m = (c_base >> 1) + pair_in_8;
    if (idx_r < cnt && m < M) {
        const float g_bf = bf_round(s_sg[lr * 8 + 2 * pair_in_8 + 0]);
        const float u_bf = bf_round(s_sg[lr * 8 + 2 * pair_in_8 + 1]);
        const float gv = gate_cap * tanh(g_bf / gate_cap);
        const float uv = up_cap * tanh(u_bf / up_cap);
        const float sig = 1.0f / (1.0f + exp(-g_bf));
        const int pair = sm_pair[idx_r];
        act_out[ulong(pair) * ulong(M) + ulong(m)] = to_bf(gv * sig * uv);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

inline void sg_store_tile_w2(
    simdgroup_matrix<float, 8, 8> tile,
    threadgroup float* s_sg,
    threadgroup const int* sm_pair,
    int lr_base, int cnt,
    device bfloat* scratch_w2,
    int c_base, int N,
    uint lane) {
    if (lr_base >= cnt || c_base >= N) return;
    simdgroup_store(tile, s_sg, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = 0; e < 2; ++e) {
        const int idx = int(lane) + e * 32;
        const int lr = idx >> 3;
        const int lc = idx & 7;
        const int idx_r = lr_base + lr;
        const int gc = c_base + lc;
        if (idx_r < cnt && gc < N) {
            const int pair = sm_pair[idx_r];
            scratch_w2[ulong(pair) * ulong(N) + ulong(gc)] = to_bf(s_sg[lr * 8 + lc]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

inline void sg_store_tile_moe(
    simdgroup_matrix<float, 8, 8> tile,
    threadgroup float* s_sg,
    threadgroup const int* sm_pair,
    int lr_base, int cnt,
    device bfloat* out,
    int c_base, constant MoeGroupArgs& p,
    uint lane) {
    if (p.is_w13 != 0) {
        sg_store_tile_w13(tile, s_sg, sm_pair, lr_base, cnt, out, c_base, p.M_or_N, p.gate_cap, p.up_cap, lane);
    } else {
        sg_store_tile_w2(tile, s_sg, sm_pair, lr_base, cnt, out, c_base, p.M_or_N, lane);
    }
}

inline float dot_nvfp4_16_l1(uint2 raw, device const ushort4* x4) {
    const ushort4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
    float loc = 0.0f;
    loc = fma(e2m1_dev(raw.x >> 0),  bf_u16(a0.x), loc);
    loc = fma(e2m1_dev(raw.x >> 4),  bf_u16(a0.y), loc);
    loc = fma(e2m1_dev(raw.x >> 8),  bf_u16(a0.z), loc);
    loc = fma(e2m1_dev(raw.x >> 12), bf_u16(a0.w), loc);
    loc = fma(e2m1_dev(raw.x >> 16), bf_u16(a1.x), loc);
    loc = fma(e2m1_dev(raw.x >> 20), bf_u16(a1.y), loc);
    loc = fma(e2m1_dev(raw.x >> 24), bf_u16(a1.z), loc);
    loc = fma(e2m1_dev(raw.x >> 28), bf_u16(a1.w), loc);
    loc = fma(e2m1_dev(raw.y >> 0),  bf_u16(a2.x), loc);
    loc = fma(e2m1_dev(raw.y >> 4),  bf_u16(a2.y), loc);
    loc = fma(e2m1_dev(raw.y >> 8),  bf_u16(a2.z), loc);
    loc = fma(e2m1_dev(raw.y >> 12), bf_u16(a2.w), loc);
    loc = fma(e2m1_dev(raw.y >> 16), bf_u16(a3.x), loc);
    loc = fma(e2m1_dev(raw.y >> 20), bf_u16(a3.y), loc);
    loc = fma(e2m1_dev(raw.y >> 24), bf_u16(a3.z), loc);
    loc = fma(e2m1_dev(raw.y >> 28), bf_u16(a3.w), loc);
    return loc;
}

inline float4 bf4_u16(ushort4 v) {
    return float4(bf_u16(v.x), bf_u16(v.y), bf_u16(v.z), bf_u16(v.w));
}

inline void moe_nvfp4_vec_rows_sub16(
    device const bfloat* x,
    threadgroup const int* sm_pair,
    threadgroup const int* sm_src,
    int cnt,
    device const uchar* codes,
    device const uchar* scales,
    float outer,
    ulong e_row_base,
    int row_in_e,
    int N_tot,
    device bfloat* out,
    constant MoeGroupArgs& p,
    int sub_in_blk,
    int sub_lane) {
    const int num_g16 = p.K >> 4;
    const bool valid = (row_in_e < N_tot);
    const ulong er = e_row_base + ulong(valid ? row_in_e : 0);
    device const uint2* cg = reinterpret_cast<device const uint2*>(codes + er * ulong(p.K >> 1));
    device const uchar* sg_ptr = scales + er * ulong(num_g16);

    for (int rb = 0; rb < cnt; rb += 4) {
        const int nr = min(4, cnt - rb);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (valid) {
            device const ushort4* x0 = reinterpret_cast<device const ushort4*>(x + ulong(sm_src[rb + 0]) * ulong(p.K));
            if (nr == 1) {
                for (int g = sub_lane; g < num_g16; g += 16) {
                    const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                    a0 = fma(dot_nvfp4_16_l1(cg[g], x0 + g * 4), sc, a0);
                }
            } else if (nr == 2) {
                device const ushort4* x1 = reinterpret_cast<device const ushort4*>(x + ulong(sm_src[rb + 1]) * ulong(p.K));
                for (int g = sub_lane; g < num_g16; g += 16) {
                    const uint2 rw = cg[g];
                    const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                    const float4 w0 = float4(e2m1_dev(rw.x >> 0),  e2m1_dev(rw.x >> 4),  e2m1_dev(rw.x >> 8),  e2m1_dev(rw.x >> 12));
                    const float4 w1 = float4(e2m1_dev(rw.x >> 16), e2m1_dev(rw.x >> 20), e2m1_dev(rw.x >> 24), e2m1_dev(rw.x >> 28));
                    const float4 w2 = float4(e2m1_dev(rw.y >> 0),  e2m1_dev(rw.y >> 4),  e2m1_dev(rw.y >> 8),  e2m1_dev(rw.y >> 12));
                    const float4 w3 = float4(e2m1_dev(rw.y >> 16), e2m1_dev(rw.y >> 20), e2m1_dev(rw.y >> 24), e2m1_dev(rw.y >> 28));
                    const int b = g * 4;
                    const float l0 = dot(w0, bf4_u16(x0[b + 0])) + dot(w1, bf4_u16(x0[b + 1]))
                                   + dot(w2, bf4_u16(x0[b + 2])) + dot(w3, bf4_u16(x0[b + 3]));
                    const float l1 = dot(w0, bf4_u16(x1[b + 0])) + dot(w1, bf4_u16(x1[b + 1]))
                                   + dot(w2, bf4_u16(x1[b + 2])) + dot(w3, bf4_u16(x1[b + 3]));
                    a0 = fma(l0, sc, a0);
                    a1 = fma(l1, sc, a1);
                }
            } else {
                device const ushort4* x1 = reinterpret_cast<device const ushort4*>(x + ulong(sm_src[rb + 1]) * ulong(p.K));
                device const ushort4* x2 = reinterpret_cast<device const ushort4*>(x + ulong(sm_src[rb + 2]) * ulong(p.K));
                device const ushort4* x3 = reinterpret_cast<device const ushort4*>(x + ulong(sm_src[rb + min(3, nr - 1)]) * ulong(p.K));
                for (int g = sub_lane; g < num_g16; g += 16) {
                    const uint2 rw = cg[g];
                    const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                    const float4 w0 = float4(e2m1_dev(rw.x >> 0),  e2m1_dev(rw.x >> 4),  e2m1_dev(rw.x >> 8),  e2m1_dev(rw.x >> 12));
                    const float4 w1 = float4(e2m1_dev(rw.x >> 16), e2m1_dev(rw.x >> 20), e2m1_dev(rw.x >> 24), e2m1_dev(rw.x >> 28));
                    const float4 w2 = float4(e2m1_dev(rw.y >> 0),  e2m1_dev(rw.y >> 4),  e2m1_dev(rw.y >> 8),  e2m1_dev(rw.y >> 12));
                    const float4 w3 = float4(e2m1_dev(rw.y >> 16), e2m1_dev(rw.y >> 20), e2m1_dev(rw.y >> 24), e2m1_dev(rw.y >> 28));
                    const int b = g * 4;
                    const float l0 = dot(w0, bf4_u16(x0[b + 0])) + dot(w1, bf4_u16(x0[b + 1]))
                                   + dot(w2, bf4_u16(x0[b + 2])) + dot(w3, bf4_u16(x0[b + 3]));
                    const float l1 = dot(w0, bf4_u16(x1[b + 0])) + dot(w1, bf4_u16(x1[b + 1]))
                                   + dot(w2, bf4_u16(x1[b + 2])) + dot(w3, bf4_u16(x1[b + 3]));
                    const float l2 = dot(w0, bf4_u16(x2[b + 0])) + dot(w1, bf4_u16(x2[b + 1]))
                                   + dot(w2, bf4_u16(x2[b + 2])) + dot(w3, bf4_u16(x2[b + 3]));
                    a0 = fma(l0, sc, a0);
                    a1 = fma(l1, sc, a1);
                    a2 = fma(l2, sc, a2);
                    if (nr > 3) {
                        const float l3 = dot(w0, bf4_u16(x3[b + 0])) + dot(w1, bf4_u16(x3[b + 1]))
                                       + dot(w2, bf4_u16(x3[b + 2])) + dot(w3, bf4_u16(x3[b + 3]));
                        a3 = fma(l3, sc, a3);
                    }
                }
            }
        }
        a0 = subwarp_sum_16(a0);
        if (nr > 1) a1 = subwarp_sum_16(a1);
        if (nr > 2) a2 = subwarp_sum_16(a2);
        if (nr > 3) a3 = subwarp_sum_16(a3);
        if (p.is_w13 != 0) {
            const float u0 = simd_shuffle_xor(a0, 16);
            const float u1 = (nr > 1) ? simd_shuffle_xor(a1, 16) : 0.0f;
            const float u2 = (nr > 2) ? simd_shuffle_xor(a2, 16) : 0.0f;
            const float u3 = (nr > 3) ? simd_shuffle_xor(a3, 16) : 0.0f;
            const int m = row_in_e >> 1;
            if ((sub_in_blk & 1) == 0 && sub_lane == 0 && m < p.M_or_N) {
                const float gs[4] = {a0, a1, a2, a3};
                const float us[4] = {u0, u1, u2, u3};
                for (int r = 0; r < nr; ++r) {
                    const float g_bf = bf_round(gs[r]);
                    const float u_bf = bf_round(us[r]);
                    const float gv = p.gate_cap * tanh(g_bf / p.gate_cap);
                    const float uv = p.up_cap * tanh(u_bf / p.up_cap);
                    const float sig = 1.0f / (1.0f + exp(-g_bf));
                    out[ulong(sm_pair[rb + r]) * ulong(p.M_or_N) + ulong(m)] = to_bf(gv * sig * uv);
                }
            }
        } else {
            if (sub_lane == 0 && valid) {
                const float vs[4] = {a0, a1, a2, a3};
                for (int r = 0; r < nr; ++r) {
                    out[ulong(sm_pair[rb + r]) * ulong(p.M_or_N) + ulong(row_in_e)] = to_bf(vs[r]);
                }
            }
        }
    }
}

inline void moe_nf3_vec_rows_sub8(
    device const bfloat* x,
    threadgroup const int* sm_pair,
    threadgroup const int* sm_src,
    int cnt,
    device const uint* lo2,
    device const uint* hi1,
    device const uchar* scales,
    float outer,
    ulong e_row_base,
    int row_in_e,
    int N_tot,
    device bfloat* out,
    constant MoeGroupArgs& p,
    int sub_in_blk,
    int sub_lane) {
    const int num_g = p.K >> 5;
    const ulong gpr = ulong(num_g);
    const bool valid = (row_in_e < N_tot);
    const ulong er = e_row_base + ulong(valid ? row_in_e : 0);
    device const uint2* lg = reinterpret_cast<device const uint2*>(lo2 + er * gpr * 2ul);
    device const uint* hg = hi1 + er * gpr;
    device const uchar* sg_ptr = scales + er * gpr;

    for (int rb = 0; rb < cnt; rb += 4) {
        const int nr = min(4, cnt - rb);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (valid) {
            device const ushort4* x0 = reinterpret_cast<device const ushort4*>(x + ulong(sm_src[rb + 0]) * ulong(p.K));
            if (nr == 1) {
                for (int g = sub_lane; g < num_g; g += 8) {
                    const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                    a0 = fma(dot_nf3_32_l1_dec(lg[g], hg[g], x0 + g * 8), sc, a0);
                }
            } else if (nr == 2) {
                device const ushort4* x1 = reinterpret_cast<device const ushort4*>(x + ulong(sm_src[rb + 1]) * ulong(p.K));
                for (int g = sub_lane; g < num_g; g += 8) {
                    const uint2 lo = lg[g];
                    const uint hi = hg[g];
                    const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                    float l0 = 0.0f, l1 = 0.0f;
                    const uint lw[2] = {lo.x, lo.y};
                    for (int h = 0; h < 2; ++h) {
                        const uint lo_w = lw[h];
                        const uint hi_w = hi >> (h * 16);
                        for (int b = 0; b < 4; ++b) {
                            const int i0 = 4 * b;
                            const float4 w4 = float4(
                                nf3_decode_reg(((lo_w >> (2 * (i0 + 0))) & 3u) | (((hi_w >> (i0 + 0)) & 1u) << 2)),
                                nf3_decode_reg(((lo_w >> (2 * (i0 + 1))) & 3u) | (((hi_w >> (i0 + 1)) & 1u) << 2)),
                                nf3_decode_reg(((lo_w >> (2 * (i0 + 2))) & 3u) | (((hi_w >> (i0 + 2)) & 1u) << 2)),
                                nf3_decode_reg(((lo_w >> (2 * (i0 + 3))) & 3u) | (((hi_w >> (i0 + 3)) & 1u) << 2)));
                            const int xidx = g * 8 + h * 4 + b;
                            l0 += dot(w4, bf4_u16(x0[xidx]));
                            l1 += dot(w4, bf4_u16(x1[xidx]));
                        }
                    }
                    a0 = fma(l0, sc, a0);
                    a1 = fma(l1, sc, a1);
                }
            } else {
                device const ushort4* x1 = reinterpret_cast<device const ushort4*>(x + ulong(sm_src[rb + 1]) * ulong(p.K));
                device const ushort4* x2 = reinterpret_cast<device const ushort4*>(x + ulong(sm_src[rb + 2]) * ulong(p.K));
                device const ushort4* x3 = reinterpret_cast<device const ushort4*>(x + ulong(sm_src[rb + min(3, nr - 1)]) * ulong(p.K));
                for (int g = sub_lane; g < num_g; g += 8) {
                    const uint2 lo = lg[g];
                    const uint hi = hg[g];
                    const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
                    const uint lw[2] = {lo.x, lo.y};
                    for (int h = 0; h < 2; ++h) {
                        const uint lo_w = lw[h];
                        const uint hi_w = hi >> (h * 16);
                        for (int b = 0; b < 4; ++b) {
                            const int i0 = 4 * b;
                            const float4 w4 = float4(
                                nf3_decode_reg(((lo_w >> (2 * (i0 + 0))) & 3u) | (((hi_w >> (i0 + 0)) & 1u) << 2)),
                                nf3_decode_reg(((lo_w >> (2 * (i0 + 1))) & 3u) | (((hi_w >> (i0 + 1)) & 1u) << 2)),
                                nf3_decode_reg(((lo_w >> (2 * (i0 + 2))) & 3u) | (((hi_w >> (i0 + 2)) & 1u) << 2)),
                                nf3_decode_reg(((lo_w >> (2 * (i0 + 3))) & 3u) | (((hi_w >> (i0 + 3)) & 1u) << 2)));
                            const int xidx = g * 8 + h * 4 + b;
                            l0 += dot(w4, bf4_u16(x0[xidx]));
                            l1 += dot(w4, bf4_u16(x1[xidx]));
                            l2 += dot(w4, bf4_u16(x2[xidx]));
                            if (nr > 3) l3 += dot(w4, bf4_u16(x3[xidx]));
                        }
                    }
                    a0 = fma(l0, sc, a0);
                    a1 = fma(l1, sc, a1);
                    a2 = fma(l2, sc, a2);
                    if (nr > 3) a3 = fma(l3, sc, a3);
                }
            }
        }
        a0 = subwarp_sum_8(a0);
        if (nr > 1) a1 = subwarp_sum_8(a1);
        if (nr > 2) a2 = subwarp_sum_8(a2);
        if (nr > 3) a3 = subwarp_sum_8(a3);
        if (p.is_w13 != 0) {
            const float u0 = simd_shuffle_xor(a0, 8);
            const float u1 = (nr > 1) ? simd_shuffle_xor(a1, 8) : 0.0f;
            const float u2 = (nr > 2) ? simd_shuffle_xor(a2, 8) : 0.0f;
            const float u3 = (nr > 3) ? simd_shuffle_xor(a3, 8) : 0.0f;
            const int m = row_in_e >> 1;
            if ((sub_in_blk & 1) == 0 && sub_lane == 0 && m < p.M_or_N) {
                const float gs[4] = {a0, a1, a2, a3};
                const float us[4] = {u0, u1, u2, u3};
                for (int r = 0; r < nr; ++r) {
                    const float g_bf = bf_round(gs[r]);
                    const float u_bf = bf_round(us[r]);
                    const float gv = p.gate_cap * tanh(g_bf / p.gate_cap);
                    const float uv = p.up_cap * tanh(u_bf / p.up_cap);
                    const float sig = 1.0f / (1.0f + exp(-g_bf));
                    out[ulong(sm_pair[rb + r]) * ulong(p.M_or_N) + ulong(m)] = to_bf(gv * sig * uv);
                }
            }
        } else {
            if (sub_lane == 0 && valid) {
                const float vs[4] = {a0, a1, a2, a3};
                for (int r = 0; r < nr; ++r) {
                    out[ulong(sm_pair[rb + r]) * ulong(p.M_or_N) + ulong(row_in_e)] = to_bf(vs[r]);
                }
            }
        }
    }
}

// Grouped NVFP4 MoE (BM=64, BN=64, BK=32, tg=128 -> SINGLE K-pass for all cnt<=64, 10.5 KiB SRAM!)
kernel void moe_nvfp4_grouped_kernel(
    device const bfloat* x [[buffer(0)]],
    device const int* items [[buffer(1)]],
    device const int* item_count [[buffer(2)]],
    device const int* members [[buffer(3)]],
    device const uchar* codes [[buffer(4)]],
    device const uchar* scales [[buffer(5)]],
    device const float* amax [[buffer(6)]],
    device const float* outer_den [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant MoeGroupArgs& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sx[64][kTileStride];
    threadgroup bfloat sw[64][kTileStride];
    threadgroup float s_out[4][64];
    threadgroup int sm_pair[64];
    threadgroup int sm_src[64];

    const int it = int(tg_pos.y);
    if (it >= *item_count) return;

    const int e = items[3 * it + 0];
    const int first = items[3 * it + 1];
    const int cnt = min(64, items[3 * it + 2]);
    const int N_tot = (p.is_w13 != 0) ? (2 * p.M_or_N) : p.M_or_N;
    const int n0 = int(tg_pos.x) * 64;
    if (n0 >= N_tot || cnt <= 0) return;

    if (int(tid) < cnt) {
        const int pair = members[first + int(tid)];
        sm_pair[tid] = pair;
        sm_src[tid] = (p.is_w13 != 0) ? (pair / p.top_k) : pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float outer = bf_round(amax[e]) / bf_round(outer_den[0]);
    const int num_g16 = p.K >> 4;
    const ulong e_row_base = ulong(e) * ulong(N_tot);
    const int m_sg = int(sg >> 1) * 32;
    const int n_sg_local = int(sg & 1u) * 32;
    const int sg_rem = min(32, cnt - m_sg);
    const int wn = int(tid >> 1);
    const int half_id = int(tid & 1u);
    const int lk16 = half_id * 16;
    const int gn = n0 + wn;

    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool valid_x = (wn < cnt);
    const bool valid_gn = (gn < N_tot);
    device const bfloat* x_row = valid_x ? (x + ulong(sm_src[wn]) * ulong(p.K)) : x;
    const ulong er_hoist = e_row_base + ulong(valid_gn ? gn : 0);
    device const uint2* c_row = reinterpret_cast<device const uint2*>(codes + er_hoist * ulong(p.K >> 1));
    device const uchar* s_row = scales + er_hoist * ulong(num_g16);

    for (int k0 = 0; k0 < p.K; k0 += 32) {
        threadgroup ushort4* sxp = reinterpret_cast<threadgroup ushort4*>(&sx[wn][lk16]);
        if (valid_x && k0 + lk16 + 16 <= p.K) {
            device const ushort4* xp = reinterpret_cast<device const ushort4*>(x_row + ulong(k0 + lk16));
            sxp[0] = xp[0]; sxp[1] = xp[1]; sxp[2] = xp[2]; sxp[3] = xp[3];
        } else {
            sxp[0] = ushort4(0); sxp[1] = ushort4(0); sxp[2] = ushort4(0); sxp[3] = ushort4(0);
        }
        threadgroup bfloat4* sw4 = reinterpret_cast<threadgroup bfloat4*>(&sw[wn][lk16]);
        if (valid_gn) {
            const int g16 = (k0 >> 4) + half_id;
            const float sc = e4m3_dev(uint(s_row[g16])) * outer;
            const uint2 raw = c_row[g16];
            sw4[0] = bfloat4(float4(e2m1_dev(raw.x >> 0),  e2m1_dev(raw.x >> 4),  e2m1_dev(raw.x >> 8),  e2m1_dev(raw.x >> 12)) * sc);
            sw4[1] = bfloat4(float4(e2m1_dev(raw.x >> 16), e2m1_dev(raw.x >> 20), e2m1_dev(raw.x >> 24), e2m1_dev(raw.x >> 28)) * sc);
            sw4[2] = bfloat4(float4(e2m1_dev(raw.y >> 0),  e2m1_dev(raw.y >> 4),  e2m1_dev(raw.y >> 8),  e2m1_dev(raw.y >> 12)) * sc);
            sw4[3] = bfloat4(float4(e2m1_dev(raw.y >> 16), e2m1_dev(raw.y >> 20), e2m1_dev(raw.y >> 24), e2m1_dev(raw.y >> 28)) * sc);
        } else {
            threadgroup ushort4* swp = reinterpret_cast<threadgroup ushort4*>(&sw[wn][lk16]);
            swp[0] = ushort4(0); swp[1] = ushort4(0); swp[2] = ushort4(0); swp[3] = ushort4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_rem > 0) {
            for (int ks = 0; ks < 32; ks += 8) {
                simdgroup_matrix<bfloat, 8, 8> mb0, mb1, mb2, mb3, ma;
                simdgroup_load(mb0, &sw[n_sg_local + 0][ks],  kTileStride, ulong2(0, 0), true);
                simdgroup_load(mb1, &sw[n_sg_local + 8][ks],  kTileStride, ulong2(0, 0), true);
                simdgroup_load(mb2, &sw[n_sg_local + 16][ks], kTileStride, ulong2(0, 0), true);
                simdgroup_load(mb3, &sw[n_sg_local + 24][ks], kTileStride, ulong2(0, 0), true);
                simdgroup_load(ma, &sx[m_sg + 0][ks], kTileStride);
                simdgroup_multiply_accumulate(a00, ma, mb0, a00);
                simdgroup_multiply_accumulate(a01, ma, mb1, a01);
                simdgroup_multiply_accumulate(a02, ma, mb2, a02);
                simdgroup_multiply_accumulate(a03, ma, mb3, a03);
                if (sg_rem > 8) {
                    simdgroup_load(ma, &sx[m_sg + 8][ks], kTileStride);
                    simdgroup_multiply_accumulate(a10, ma, mb0, a10);
                    simdgroup_multiply_accumulate(a11, ma, mb1, a11);
                    simdgroup_multiply_accumulate(a12, ma, mb2, a12);
                    simdgroup_multiply_accumulate(a13, ma, mb3, a13);
                }
                if (sg_rem > 16) {
                    simdgroup_load(ma, &sx[m_sg + 16][ks], kTileStride);
                    simdgroup_multiply_accumulate(a20, ma, mb0, a20);
                    simdgroup_multiply_accumulate(a21, ma, mb1, a21);
                    simdgroup_multiply_accumulate(a22, ma, mb2, a22);
                    simdgroup_multiply_accumulate(a23, ma, mb3, a23);
                }
                if (sg_rem > 24) {
                    simdgroup_load(ma, &sx[m_sg + 24][ks], kTileStride);
                    simdgroup_multiply_accumulate(a30, ma, mb0, a30);
                    simdgroup_multiply_accumulate(a31, ma, mb1, a31);
                    simdgroup_multiply_accumulate(a32, ma, mb2, a32);
                    simdgroup_multiply_accumulate(a33, ma, mb3, a33);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sg = n0 + n_sg_local;
    sg_store_tile_moe(a00, &s_out[sg][0], sm_pair, m_sg + 0,  cnt, out, n_sg + 0,  p, lane);
    sg_store_tile_moe(a01, &s_out[sg][0], sm_pair, m_sg + 0,  cnt, out, n_sg + 8,  p, lane);
    sg_store_tile_moe(a02, &s_out[sg][0], sm_pair, m_sg + 0,  cnt, out, n_sg + 16, p, lane);
    sg_store_tile_moe(a03, &s_out[sg][0], sm_pair, m_sg + 0,  cnt, out, n_sg + 24, p, lane);
    sg_store_tile_moe(a10, &s_out[sg][0], sm_pair, m_sg + 8,  cnt, out, n_sg + 0,  p, lane);
    sg_store_tile_moe(a11, &s_out[sg][0], sm_pair, m_sg + 8,  cnt, out, n_sg + 8,  p, lane);
    sg_store_tile_moe(a12, &s_out[sg][0], sm_pair, m_sg + 8,  cnt, out, n_sg + 16, p, lane);
    sg_store_tile_moe(a13, &s_out[sg][0], sm_pair, m_sg + 8,  cnt, out, n_sg + 24, p, lane);
    sg_store_tile_moe(a20, &s_out[sg][0], sm_pair, m_sg + 16, cnt, out, n_sg + 0,  p, lane);
    sg_store_tile_moe(a21, &s_out[sg][0], sm_pair, m_sg + 16, cnt, out, n_sg + 8,  p, lane);
    sg_store_tile_moe(a22, &s_out[sg][0], sm_pair, m_sg + 16, cnt, out, n_sg + 16, p, lane);
    sg_store_tile_moe(a23, &s_out[sg][0], sm_pair, m_sg + 16, cnt, out, n_sg + 24, p, lane);
    sg_store_tile_moe(a30, &s_out[sg][0], sm_pair, m_sg + 24, cnt, out, n_sg + 0,  p, lane);
    sg_store_tile_moe(a31, &s_out[sg][0], sm_pair, m_sg + 24, cnt, out, n_sg + 8,  p, lane);
    sg_store_tile_moe(a32, &s_out[sg][0], sm_pair, m_sg + 24, cnt, out, n_sg + 16, p, lane);
    sg_store_tile_moe(a33, &s_out[sg][0], sm_pair, m_sg + 24, cnt, out, n_sg + 24, p, lane);
}

// Roof-Line Hybrid NVFP4 MoE for m16/verify (tg=128, BN=16, works for BOTH W13 and W2!):
// - cnt <= 4: zero-SMEM W=8 coalesced vector path (201 GB/s, 1.37x faster than W=16!)
// - cnt >= 5: Apple9 simdgroup_matrix BM=16, BN=16, BK=64 (5.75 KiB SRAM, 1.43x-2.25x faster!)
kernel void moe_nvfp4_grouped_m16_kernel(
    device const bfloat* x [[buffer(0)]],
    device const int* items [[buffer(1)]],
    device const int* item_count [[buffer(2)]],
    device const int* members [[buffer(3)]],
    device const uchar* codes [[buffer(4)]],
    device const uchar* scales [[buffer(5)]],
    device const float* amax [[buffer(6)]],
    device const float* outer_den [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant MoeGroupArgs& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int sm_pair[64];
    threadgroup int sm_src[64];

    const int it = int(tg_pos.y);
    if (it >= *item_count) return;

    const int e = items[3 * it + 0];
    const int first = items[3 * it + 1];
    const int cnt = min(64, items[3 * it + 2]);
    const int N_tot = (p.is_w13 != 0) ? (2 * p.M_or_N) : p.M_or_N;
    const int n0 = int(tg_pos.x) * 16;
    if (n0 >= N_tot || cnt <= 0) return;

    if (int(tid) < cnt) {
        const int pair = members[first + int(tid)];
        sm_pair[tid] = pair;
        sm_src[tid] = (p.is_w13 != 0) ? (pair / p.top_k) : pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float outer = bf_round(amax[e]) / bf_round(outer_den[0]);
    const int num_g16 = p.K >> 4;
    const ulong e_row_base = ulong(e) * ulong(N_tot);

    if (cnt <= 4 || (p.K & 63) != 0) {
        const int sub_in_blk = int(tid >> 3);  // 0..15 (16 rows/tg, W=8!)
        const int sub_lane = int(tid & 7u);
        const int row_in_e = n0 + sub_in_blk;
        const bool valid = (row_in_e < N_tot);
        const ulong er = e_row_base + ulong(valid ? row_in_e : 0);
        device const uint2* cg = reinterpret_cast<device const uint2*>(codes + er * ulong(p.K >> 1));
        device const uchar* sg_ptr = scales + er * ulong(num_g16);

        for (int rb = 0; rb < cnt; rb += 4) {
            const int nr = min(4, cnt - rb);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (valid) {
                device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + ulong(sm_src[rb + 0]) * ulong(p.K));
                if (nr == 1) {
                    if ((p.K & 31) == 0) {
                        const int num_g32 = p.K >> 5;
                        device const uint4* cg4 = reinterpret_cast<device const uint4*>(codes + er * ulong(p.K >> 1));
                        device const uchar2* sg2 = reinterpret_cast<device const uchar2*>(scales + er * ulong(num_g16));
                        for (int g = sub_lane; g < num_g32; g += 8) {
                            const uchar2 sc2 = sg2[g];
                            const uint4 rw = cg4[g];
                            const int xb = g * 8;
                            a0 = fma(dot_nvfp4_16_f4(rw.xy, x0 + xb),     e4m3_dev(uint(sc2.x)) * outer, a0);
                            a0 = fma(dot_nvfp4_16_f4(rw.zw, x0 + xb + 4), e4m3_dev(uint(sc2.y)) * outer, a0);
                        }
                    } else {
                        for (int g = sub_lane; g < num_g16; g += 8) {
                            const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                            a0 = fma(dot_nvfp4_16_f4(cg[g], x0 + g * 4), sc, a0);
                        }
                    }
                } else if (nr == 2) {
                    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + ulong(sm_src[rb + 1]) * ulong(p.K));
                    if ((p.K & 31) == 0) {
                        const int num_g32 = p.K >> 5;
                        device const uint4* cg4 = reinterpret_cast<device const uint4*>(codes + er * ulong(p.K >> 1));
                        device const uchar2* sg2 = reinterpret_cast<device const uchar2*>(scales + er * ulong(num_g16));
                        for (int g = sub_lane; g < num_g32; g += 8) {
                            const uchar2 sc2 = sg2[g];
                            const uint4 r4 = cg4[g];
                            const int xb = g * 8;
                            {
                                const float sc = e4m3_dev(uint(sc2.x)) * outer;
                                const float4 w0 = float4(e2m1_dev(r4.x >> 0),  e2m1_dev(r4.x >> 4),  e2m1_dev(r4.x >> 8),  e2m1_dev(r4.x >> 12));
                                const float4 w1 = float4(e2m1_dev(r4.x >> 16), e2m1_dev(r4.x >> 20), e2m1_dev(r4.x >> 24), e2m1_dev(r4.x >> 28));
                                const float4 w2 = float4(e2m1_dev(r4.y >> 0),  e2m1_dev(r4.y >> 4),  e2m1_dev(r4.y >> 8),  e2m1_dev(r4.y >> 12));
                                const float4 w3 = float4(e2m1_dev(r4.y >> 16), e2m1_dev(r4.y >> 20), e2m1_dev(r4.y >> 24), e2m1_dev(r4.y >> 28));
                                a0 = fma(dot(w0, float4(x0[xb + 0])) + dot(w1, float4(x0[xb + 1])) + dot(w2, float4(x0[xb + 2])) + dot(w3, float4(x0[xb + 3])), sc, a0);
                                a1 = fma(dot(w0, float4(x1[xb + 0])) + dot(w1, float4(x1[xb + 1])) + dot(w2, float4(x1[xb + 2])) + dot(w3, float4(x1[xb + 3])), sc, a1);
                            }
                            {
                                const float sc = e4m3_dev(uint(sc2.y)) * outer;
                                const float4 w0 = float4(e2m1_dev(r4.z >> 0),  e2m1_dev(r4.z >> 4),  e2m1_dev(r4.z >> 8),  e2m1_dev(r4.z >> 12));
                                const float4 w1 = float4(e2m1_dev(r4.z >> 16), e2m1_dev(r4.z >> 20), e2m1_dev(r4.z >> 24), e2m1_dev(r4.z >> 28));
                                const float4 w2 = float4(e2m1_dev(r4.w >> 0),  e2m1_dev(r4.w >> 4),  e2m1_dev(r4.w >> 8),  e2m1_dev(r4.w >> 12));
                                const float4 w3 = float4(e2m1_dev(r4.w >> 16), e2m1_dev(r4.w >> 20), e2m1_dev(r4.w >> 24), e2m1_dev(r4.w >> 28));
                                a0 = fma(dot(w0, float4(x0[xb + 4])) + dot(w1, float4(x0[xb + 5])) + dot(w2, float4(x0[xb + 6])) + dot(w3, float4(x0[xb + 7])), sc, a0);
                                a1 = fma(dot(w0, float4(x1[xb + 4])) + dot(w1, float4(x1[xb + 5])) + dot(w2, float4(x1[xb + 6])) + dot(w3, float4(x1[xb + 7])), sc, a1);
                            }
                        }
                    } else {
                        for (int g = sub_lane; g < num_g16; g += 8) {
                            const uint2 rw = cg[g];
                            const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                            const float4 w0 = float4(e2m1_dev(rw.x >> 0),  e2m1_dev(rw.x >> 4),  e2m1_dev(rw.x >> 8),  e2m1_dev(rw.x >> 12));
                            const float4 w1 = float4(e2m1_dev(rw.x >> 16), e2m1_dev(rw.x >> 20), e2m1_dev(rw.x >> 24), e2m1_dev(rw.x >> 28));
                            const float4 w2 = float4(e2m1_dev(rw.y >> 0),  e2m1_dev(rw.y >> 4),  e2m1_dev(rw.y >> 8),  e2m1_dev(rw.y >> 12));
                            const float4 w3 = float4(e2m1_dev(rw.y >> 16), e2m1_dev(rw.y >> 20), e2m1_dev(rw.y >> 24), e2m1_dev(rw.y >> 28));
                            const int b = g * 4;
                            a0 = fma(dot(w0, float4(x0[b + 0])) + dot(w1, float4(x0[b + 1]))
                                   + dot(w2, float4(x0[b + 2])) + dot(w3, float4(x0[b + 3])), sc, a0);
                            a1 = fma(dot(w0, float4(x1[b + 0])) + dot(w1, float4(x1[b + 1]))
                                   + dot(w2, float4(x1[b + 2])) + dot(w3, float4(x1[b + 3])), sc, a1);
                        }
                    }
                } else {
                    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + ulong(sm_src[rb + 1]) * ulong(p.K));
                    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + ulong(sm_src[rb + 2]) * ulong(p.K));
                    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + ulong(sm_src[rb + min(3, nr - 1)]) * ulong(p.K));
                    if ((p.K & 31) == 0) {
                        const int num_g32 = p.K >> 5;
                        device const uint4* cg4 = reinterpret_cast<device const uint4*>(codes + er * ulong(p.K >> 1));
                        device const uchar2* sg2 = reinterpret_cast<device const uchar2*>(scales + er * ulong(num_g16));
                        for (int g = sub_lane; g < num_g32; g += 8) {
                            const uchar2 sc2 = sg2[g];
                            const uint4 r4 = cg4[g];
                            const int xb = g * 8;
                            {
                                const float sc = e4m3_dev(uint(sc2.x)) * outer;
                                const float4 w0 = float4(e2m1_dev(r4.x >> 0),  e2m1_dev(r4.x >> 4),  e2m1_dev(r4.x >> 8),  e2m1_dev(r4.x >> 12));
                                const float4 w1 = float4(e2m1_dev(r4.x >> 16), e2m1_dev(r4.x >> 20), e2m1_dev(r4.x >> 24), e2m1_dev(r4.x >> 28));
                                const float4 w2 = float4(e2m1_dev(r4.y >> 0),  e2m1_dev(r4.y >> 4),  e2m1_dev(r4.y >> 8),  e2m1_dev(r4.y >> 12));
                                const float4 w3 = float4(e2m1_dev(r4.y >> 16), e2m1_dev(r4.y >> 20), e2m1_dev(r4.y >> 24), e2m1_dev(r4.y >> 28));
                                a0 = fma(dot(w0, float4(x0[xb + 0])) + dot(w1, float4(x0[xb + 1])) + dot(w2, float4(x0[xb + 2])) + dot(w3, float4(x0[xb + 3])), sc, a0);
                                a1 = fma(dot(w0, float4(x1[xb + 0])) + dot(w1, float4(x1[xb + 1])) + dot(w2, float4(x1[xb + 2])) + dot(w3, float4(x1[xb + 3])), sc, a1);
                                a2 = fma(dot(w0, float4(x2[xb + 0])) + dot(w1, float4(x2[xb + 1])) + dot(w2, float4(x2[xb + 2])) + dot(w3, float4(x2[xb + 3])), sc, a2);
                                if (nr > 3) a3 = fma(dot(w0, float4(x3[xb + 0])) + dot(w1, float4(x3[xb + 1])) + dot(w2, float4(x3[xb + 2])) + dot(w3, float4(x3[xb + 3])), sc, a3);
                            }
                            {
                                const float sc = e4m3_dev(uint(sc2.y)) * outer;
                                const float4 w0 = float4(e2m1_dev(r4.z >> 0),  e2m1_dev(r4.z >> 4),  e2m1_dev(r4.z >> 8),  e2m1_dev(r4.z >> 12));
                                const float4 w1 = float4(e2m1_dev(r4.z >> 16), e2m1_dev(r4.z >> 20), e2m1_dev(r4.z >> 24), e2m1_dev(r4.z >> 28));
                                const float4 w2 = float4(e2m1_dev(r4.w >> 0),  e2m1_dev(r4.w >> 4),  e2m1_dev(r4.w >> 8),  e2m1_dev(r4.w >> 12));
                                const float4 w3 = float4(e2m1_dev(r4.w >> 16), e2m1_dev(r4.w >> 20), e2m1_dev(r4.w >> 24), e2m1_dev(r4.w >> 28));
                                a0 = fma(dot(w0, float4(x0[xb + 4])) + dot(w1, float4(x0[xb + 5])) + dot(w2, float4(x0[xb + 6])) + dot(w3, float4(x0[xb + 7])), sc, a0);
                                a1 = fma(dot(w0, float4(x1[xb + 4])) + dot(w1, float4(x1[xb + 5])) + dot(w2, float4(x1[xb + 6])) + dot(w3, float4(x1[xb + 7])), sc, a1);
                                a2 = fma(dot(w0, float4(x2[xb + 4])) + dot(w1, float4(x2[xb + 5])) + dot(w2, float4(x2[xb + 6])) + dot(w3, float4(x2[xb + 7])), sc, a2);
                                if (nr > 3) a3 = fma(dot(w0, float4(x3[xb + 4])) + dot(w1, float4(x3[xb + 5])) + dot(w2, float4(x3[xb + 6])) + dot(w3, float4(x3[xb + 7])), sc, a3);
                            }
                        }
                    } else {
                        for (int g = sub_lane; g < num_g16; g += 8) {
                            const uint2 rw = cg[g];
                            const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                            const float4 w0 = float4(e2m1_dev(rw.x >> 0),  e2m1_dev(rw.x >> 4),  e2m1_dev(rw.x >> 8),  e2m1_dev(rw.x >> 12));
                            const float4 w1 = float4(e2m1_dev(rw.x >> 16), e2m1_dev(rw.x >> 20), e2m1_dev(rw.x >> 24), e2m1_dev(rw.x >> 28));
                            const float4 w2 = float4(e2m1_dev(rw.y >> 0),  e2m1_dev(rw.y >> 4),  e2m1_dev(rw.y >> 8),  e2m1_dev(rw.y >> 12));
                            const float4 w3 = float4(e2m1_dev(rw.y >> 16), e2m1_dev(rw.y >> 20), e2m1_dev(rw.y >> 24), e2m1_dev(rw.y >> 28));
                            const int b = g * 4;
                            a0 = fma(dot(w0, float4(x0[b + 0])) + dot(w1, float4(x0[b + 1]))
                                   + dot(w2, float4(x0[b + 2])) + dot(w3, float4(x0[b + 3])), sc, a0);
                            a1 = fma(dot(w0, float4(x1[b + 0])) + dot(w1, float4(x1[b + 1]))
                                   + dot(w2, float4(x1[b + 2])) + dot(w3, float4(x1[b + 3])), sc, a1);
                            a2 = fma(dot(w0, float4(x2[b + 0])) + dot(w1, float4(x2[b + 1]))
                                   + dot(w2, float4(x2[b + 2])) + dot(w3, float4(x2[b + 3])), sc, a2);
                            if (nr > 3) {
                                a3 = fma(dot(w0, float4(x3[b + 0])) + dot(w1, float4(x3[b + 1]))
                                       + dot(w2, float4(x3[b + 2])) + dot(w3, float4(x3[b + 3])), sc, a3);
                            }
                        }
                    }
                }
            }
            a0 = subwarp_sum_8(a0);
            if (nr > 1) a1 = subwarp_sum_8(a1);
            if (nr > 2) a2 = subwarp_sum_8(a2);
            if (nr > 3) a3 = subwarp_sum_8(a3);
            if (p.is_w13 != 0) {
                const float u0 = simd_shuffle_xor(a0, 8);
                const float u1 = (nr > 1) ? simd_shuffle_xor(a1, 8) : 0.0f;
                const float u2 = (nr > 2) ? simd_shuffle_xor(a2, 8) : 0.0f;
                const float u3 = (nr > 3) ? simd_shuffle_xor(a3, 8) : 0.0f;
                const int m = row_in_e >> 1;
                if ((sub_in_blk & 1) == 0 && sub_lane == 0 && m < p.M_or_N) {
                    const float gs[4] = {a0, a1, a2, a3};
                    const float us[4] = {u0, u1, u2, u3};
                    for (int r = 0; r < nr; ++r) {
                        const float g_bf = bf_round(gs[r]);
                        const float u_bf = bf_round(us[r]);
                        const float gv = p.gate_cap * tanh(g_bf / p.gate_cap);
                        const float uv = p.up_cap * tanh(u_bf / p.up_cap);
                        const float sig = 1.0f / (1.0f + exp(-g_bf));
                        out[ulong(sm_pair[rb + r]) * ulong(p.M_or_N) + ulong(m)] = to_bf(gv * sig * uv);
                    }
                }
            } else if (sub_lane == 0 && valid) {
                out[ulong(sm_pair[rb + 0]) * ulong(p.M_or_N) + ulong(row_in_e)] = to_bf(a0);
                if (nr > 1) out[ulong(sm_pair[rb + 1]) * ulong(p.M_or_N) + ulong(row_in_e)] = to_bf(a1);
                if (nr > 2) out[ulong(sm_pair[rb + 2]) * ulong(p.M_or_N) + ulong(row_in_e)] = to_bf(a2);
                if (nr > 3) out[ulong(sm_pair[rb + 3]) * ulong(p.M_or_N) + ulong(row_in_e)] = to_bf(a3);
            }
        }
        return;
    }

    // cnt >= 5 && (K & 63) == 0: Apple9 simdgroup_matrix BM=16, BN=16, BK=64 (4 SGs: 2 M x 2 N, 5.75 KiB SRAM!)
    threadgroup bfloat sx[16][68];
    threadgroup bfloat sw[16][68];
    threadgroup float s_out[4][64];
    const int r_sg = int(sg >> 1) * 8;
    const int n_sg_local = int(sg & 1u) * 8;
    const int wn = int(tid >> 3);          // 0..15
    const int half8 = int(tid & 7u);       // 0..7 (8 x 8 elems = 64)
    const int g_loc = half8 >> 1;          // 0..3
    const int hid = half8 & 1;             // 0..1
    const int lk8 = half8 * 8;
    const int gn = n0 + wn;
    const bool valid_gn = (gn < N_tot);
    const ulong er = e_row_base + ulong(valid_gn ? gn : 0);
    device const uint* cg32 = reinterpret_cast<device const uint*>(codes + er * ulong(p.K >> 1));
    device const uchar* sg_ptr = scales + er * ulong(num_g16);

    for (int mb = 0; mb < cnt; mb += 16) {
        const int rem_m = min(16, cnt - mb);
        const bool valid_x = (wn < rem_m);
        device const bfloat* x_row = valid_x ? (x + ulong(sm_src[mb + wn]) * ulong(p.K)) : x;
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int k0 = 0; k0 < p.K; k0 += 64) {
            const int g = (k0 >> 4) + g_loc;
            threadgroup ushort4* sxp = reinterpret_cast<threadgroup ushort4*>(&sx[wn][lk8]);
            if (valid_x) {
                device const ushort4* xp = reinterpret_cast<device const ushort4*>(x_row + ulong(k0 + lk8));
                sxp[0] = xp[0]; sxp[1] = xp[1];
            } else {
                sxp[0] = ushort4(0); sxp[1] = ushort4(0);
            }
            threadgroup bfloat4* sw4 = reinterpret_cast<threadgroup bfloat4*>(&sw[wn][lk8]);
            if (valid_gn) {
                const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                const uint rw = cg32[g * 2 + hid];
                sw4[0] = bfloat4(float4(e2m1_dev(rw >> 0),  e2m1_dev(rw >> 4),  e2m1_dev(rw >> 8),  e2m1_dev(rw >> 12)) * sc);
                sw4[1] = bfloat4(float4(e2m1_dev(rw >> 16), e2m1_dev(rw >> 20), e2m1_dev(rw >> 24), e2m1_dev(rw >> 28)) * sc);
            } else {
                threadgroup ushort4* swp = reinterpret_cast<threadgroup ushort4*>(&sw[wn][lk8]);
                swp[0] = ushort4(0); swp[1] = ushort4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (r_sg < rem_m) {
                for (int ks = 0; ks < 64; ks += 8) {
                    simdgroup_matrix<bfloat, 8, 8> ma, mb_mat;
                    simdgroup_load(ma, &sx[r_sg][ks], 68);
                    simdgroup_load(mb_mat, &sw[n_sg_local][ks], 68, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, ma, mb_mat, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        sg_store_tile_moe(acc, &s_out[sg][0], sm_pair, mb + r_sg, mb + rem_m, out, n0 + n_sg_local, p, lane);
    }
}

// Roof-Line Coalesced NVFP4 MoE W2 for m16/verify (W=8 -> 72/8=9 exact iters for K=1152, 32 rows/tg, ZERO tail waste!)
kernel void moe_nvfp4_grouped_m16_w2_kernel(
    device const bfloat* x [[buffer(0)]],
    device const int* items [[buffer(1)]],
    device const int* item_count [[buffer(2)]],
    device const int* members [[buffer(3)]],
    device const uchar* codes [[buffer(4)]],
    device const uchar* scales [[buffer(5)]],
    device const float* amax [[buffer(6)]],
    device const float* outer_den [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant MoeGroupArgs& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int sm_pair[64];

    const int it = int(tg_pos.y);
    if (it >= *item_count) return;

    const int e = items[3 * it + 0];
    const int first = items[3 * it + 1];
    const int cnt = min(64, items[3 * it + 2]);
    const int N_tot = p.M_or_N;
    const int sub_in_blk = int(tid >> 3);  // 0..31 (32 rows/tg, W=8)
    const int sub_lane = int(tid & 7u);
    const int row_in_e = int(tg_pos.x) * 32 + sub_in_blk;
    if (int(tg_pos.x) * 32 >= N_tot || cnt <= 0) return;

    if (int(tid) < cnt) sm_pair[tid] = members[first + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_in_e >= N_tot) return;
    const float outer = bf_round(amax[e]) / bf_round(outer_den[0]);
    const int num_g16 = p.K >> 4;
    const ulong er = ulong(e) * ulong(N_tot) + ulong(row_in_e);
    device const uint2* cg = reinterpret_cast<device const uint2*>(codes + er * ulong(p.K >> 1));
    device const uchar* sg_ptr = scales + er * ulong(num_g16);

    for (int rb = 0; rb < cnt; rb += 4) {
        const int nr = min(4, cnt - rb);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const ushort4* x0 = reinterpret_cast<device const ushort4*>(x + ulong(sm_pair[rb + 0]) * ulong(p.K));
        if (nr == 1) {
            for (int g = sub_lane; g < num_g16; g += 8) {
                const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                a0 = fma(dot_nvfp4_16_l1(cg[g], x0 + g * 4), sc, a0);
            }
        } else if (nr == 2) {
            device const ushort4* x1 = reinterpret_cast<device const ushort4*>(x + ulong(sm_pair[rb + 1]) * ulong(p.K));
            for (int g = sub_lane; g < num_g16; g += 8) {
                const uint2 rw = cg[g];
                const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                const float4 w0 = float4(e2m1_dev(rw.x >> 0),  e2m1_dev(rw.x >> 4),  e2m1_dev(rw.x >> 8),  e2m1_dev(rw.x >> 12));
                const float4 w1 = float4(e2m1_dev(rw.x >> 16), e2m1_dev(rw.x >> 20), e2m1_dev(rw.x >> 24), e2m1_dev(rw.x >> 28));
                const float4 w2 = float4(e2m1_dev(rw.y >> 0),  e2m1_dev(rw.y >> 4),  e2m1_dev(rw.y >> 8),  e2m1_dev(rw.y >> 12));
                const float4 w3 = float4(e2m1_dev(rw.y >> 16), e2m1_dev(rw.y >> 20), e2m1_dev(rw.y >> 24), e2m1_dev(rw.y >> 28));
                const int b = g * 4;
                const float l0 = dot(w0, bf4_u16(x0[b + 0])) + dot(w1, bf4_u16(x0[b + 1]))
                               + dot(w2, bf4_u16(x0[b + 2])) + dot(w3, bf4_u16(x0[b + 3]));
                const float l1 = dot(w0, bf4_u16(x1[b + 0])) + dot(w1, bf4_u16(x1[b + 1]))
                               + dot(w2, bf4_u16(x1[b + 2])) + dot(w3, bf4_u16(x1[b + 3]));
                a0 = fma(l0, sc, a0);
                a1 = fma(l1, sc, a1);
            }
        } else {
            device const ushort4* x1 = reinterpret_cast<device const ushort4*>(x + ulong(sm_pair[rb + 1]) * ulong(p.K));
            device const ushort4* x2 = reinterpret_cast<device const ushort4*>(x + ulong(sm_pair[rb + 2]) * ulong(p.K));
            device const ushort4* x3 = reinterpret_cast<device const ushort4*>(x + ulong(sm_pair[rb + min(3, nr - 1)]) * ulong(p.K));
            for (int g = sub_lane; g < num_g16; g += 8) {
                const uint2 rw = cg[g];
                const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                const float4 w0 = float4(e2m1_dev(rw.x >> 0),  e2m1_dev(rw.x >> 4),  e2m1_dev(rw.x >> 8),  e2m1_dev(rw.x >> 12));
                const float4 w1 = float4(e2m1_dev(rw.x >> 16), e2m1_dev(rw.x >> 20), e2m1_dev(rw.x >> 24), e2m1_dev(rw.x >> 28));
                const float4 w2 = float4(e2m1_dev(rw.y >> 0),  e2m1_dev(rw.y >> 4),  e2m1_dev(rw.y >> 8),  e2m1_dev(rw.y >> 12));
                const float4 w3 = float4(e2m1_dev(rw.y >> 16), e2m1_dev(rw.y >> 20), e2m1_dev(rw.y >> 24), e2m1_dev(rw.y >> 28));
                const int b = g * 4;
                a0 = fma(dot(w0, bf4_u16(x0[b + 0])) + dot(w1, bf4_u16(x0[b + 1])) + dot(w2, bf4_u16(x0[b + 2])) + dot(w3, bf4_u16(x0[b + 3])), sc, a0);
                a1 = fma(dot(w0, bf4_u16(x1[b + 0])) + dot(w1, bf4_u16(x1[b + 1])) + dot(w2, bf4_u16(x1[b + 2])) + dot(w3, bf4_u16(x1[b + 3])), sc, a1);
                a2 = fma(dot(w0, bf4_u16(x2[b + 0])) + dot(w1, bf4_u16(x2[b + 1])) + dot(w2, bf4_u16(x2[b + 2])) + dot(w3, bf4_u16(x2[b + 3])), sc, a2);
                if (nr > 3) {
                    a3 = fma(dot(w0, bf4_u16(x3[b + 0])) + dot(w1, bf4_u16(x3[b + 1])) + dot(w2, bf4_u16(x3[b + 2])) + dot(w3, bf4_u16(x3[b + 3])), sc, a3);
                }
            }
        }
        a0 = subwarp_sum_8(a0);
        if (nr > 1) a1 = subwarp_sum_8(a1);
        if (nr > 2) a2 = subwarp_sum_8(a2);
        if (nr > 3) a3 = subwarp_sum_8(a3);
        if (sub_lane == 0) {
            out[ulong(sm_pair[rb + 0]) * ulong(N_tot) + ulong(row_in_e)] = to_bf(a0);
            if (nr > 1) out[ulong(sm_pair[rb + 1]) * ulong(N_tot) + ulong(row_in_e)] = to_bf(a1);
            if (nr > 2) out[ulong(sm_pair[rb + 2]) * ulong(N_tot) + ulong(row_in_e)] = to_bf(a2);
            if (nr > 3) out[ulong(sm_pair[rb + 3]) * ulong(N_tot) + ulong(row_in_e)] = to_bf(a3);
        }
    }
}

// Grouped NF3_G32_E4M3 MoE (BM=64, BN=64, BK=32, tg=128 -> SINGLE K-pass for all cnt<=64, 10.5 KiB SRAM!)
kernel void moe_nf3_grouped_kernel(
    device const bfloat* x [[buffer(0)]],
    device const int* items [[buffer(1)]],
    device const int* item_count [[buffer(2)]],
    device const int* members [[buffer(3)]],
    device const uint* lo2 [[buffer(4)]],
    device const uint* hi1 [[buffer(5)]],
    device const uchar* scales [[buffer(6)]],
    device const float* outer_arr [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant MoeGroupArgs& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sx[64][kTileStride];
    threadgroup bfloat sw[64][kTileStride];
    threadgroup float s_out[4][64];
    threadgroup int sm_pair[64];
    threadgroup int sm_src[64];

    const int it = int(tg_pos.y);
    if (it >= *item_count) return;

    const int e = items[3 * it + 0];
    const int first = items[3 * it + 1];
    const int cnt = min(64, items[3 * it + 2]);
    const int N_tot = (p.is_w13 != 0) ? (2 * p.M_or_N) : p.M_or_N;
    const int n0 = int(tg_pos.x) * 64;
    if (n0 >= N_tot || cnt <= 0) return;

    if (int(tid) < cnt) {
        const int pair = members[first + int(tid)];
        sm_pair[tid] = pair;
        sm_src[tid] = (p.is_w13 != 0) ? (pair / p.top_k) : pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float outer = outer_arr[e];
    const ulong gpr = ulong(p.K >> 5);
    const ulong e_row_base = ulong(e) * ulong(N_tot);
    const int m_sg = int(sg >> 1) * 32;
    const int n_sg_local = int(sg & 1u) * 32;
    const int sg_rem = min(32, cnt - m_sg);
    const int wn = int(tid >> 1);
    const int half_id = int(tid & 1u);
    const int lk16 = half_id * 16;
    const int gn = n0 + wn;

    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool valid_x = (wn < cnt);
    const bool valid_gn = (gn < N_tot);
    device const bfloat* x_row = valid_x ? (x + ulong(sm_src[wn]) * ulong(p.K)) : x;
    const ulong er_hoist = e_row_base + ulong(valid_gn ? gn : 0);
    device const uint* lo_row = lo2 + er_hoist * gpr * 2ul;
    device const uint* hi_row = hi1 + er_hoist * gpr;
    device const uchar* s_row = scales + er_hoist * gpr;

    for (int k0 = 0; k0 < p.K; k0 += 32) {
        const int g = k0 >> 5;
        threadgroup ushort4* sxp = reinterpret_cast<threadgroup ushort4*>(&sx[wn][lk16]);
        if (valid_x && k0 + lk16 + 16 <= p.K) {
            device const ushort4* xp = reinterpret_cast<device const ushort4*>(x_row + ulong(k0 + lk16));
            sxp[0] = xp[0]; sxp[1] = xp[1]; sxp[2] = xp[2]; sxp[3] = xp[3];
        } else {
            sxp[0] = ushort4(0); sxp[1] = ushort4(0); sxp[2] = ushort4(0); sxp[3] = ushort4(0);
        }
        threadgroup bfloat4* sw4 = reinterpret_cast<threadgroup bfloat4*>(&sw[wn][lk16]);
        if (valid_gn) {
            const float sc = e4m3_dev(uint(s_row[g])) * outer;
            const uint lo_w = lo_row[ulong(g) * 2ul + ulong(half_id)];
            const uint hi_w = hi_row[g] >> (half_id * 16);
            for (int b = 0; b < 4; ++b) {
                const int i = 4 * b;
                sw4[b] = bfloat4(float4(
                    nf3_decode_reg(((lo_w >> (2 * (i + 0))) & 3u) | (((hi_w >> (i + 0)) & 1u) << 2)),
                    nf3_decode_reg(((lo_w >> (2 * (i + 1))) & 3u) | (((hi_w >> (i + 1)) & 1u) << 2)),
                    nf3_decode_reg(((lo_w >> (2 * (i + 2))) & 3u) | (((hi_w >> (i + 2)) & 1u) << 2)),
                    nf3_decode_reg(((lo_w >> (2 * (i + 3))) & 3u) | (((hi_w >> (i + 3)) & 1u) << 2))) * sc);
            }
        } else {
            threadgroup ushort4* swp = reinterpret_cast<threadgroup ushort4*>(&sw[wn][lk16]);
            swp[0] = ushort4(0); swp[1] = ushort4(0); swp[2] = ushort4(0); swp[3] = ushort4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_rem > 0) {
            for (int ks = 0; ks < 32; ks += 8) {
                simdgroup_matrix<bfloat, 8, 8> mb0, mb1, mb2, mb3, ma;
                simdgroup_load(mb0, &sw[n_sg_local + 0][ks],  kTileStride, ulong2(0, 0), true);
                simdgroup_load(mb1, &sw[n_sg_local + 8][ks],  kTileStride, ulong2(0, 0), true);
                simdgroup_load(mb2, &sw[n_sg_local + 16][ks], kTileStride, ulong2(0, 0), true);
                simdgroup_load(mb3, &sw[n_sg_local + 24][ks], kTileStride, ulong2(0, 0), true);
                simdgroup_load(ma, &sx[m_sg + 0][ks], kTileStride);
                simdgroup_multiply_accumulate(a00, ma, mb0, a00);
                simdgroup_multiply_accumulate(a01, ma, mb1, a01);
                simdgroup_multiply_accumulate(a02, ma, mb2, a02);
                simdgroup_multiply_accumulate(a03, ma, mb3, a03);
                if (sg_rem > 8) {
                    simdgroup_load(ma, &sx[m_sg + 8][ks], kTileStride);
                    simdgroup_multiply_accumulate(a10, ma, mb0, a10);
                    simdgroup_multiply_accumulate(a11, ma, mb1, a11);
                    simdgroup_multiply_accumulate(a12, ma, mb2, a12);
                    simdgroup_multiply_accumulate(a13, ma, mb3, a13);
                }
                if (sg_rem > 16) {
                    simdgroup_load(ma, &sx[m_sg + 16][ks], kTileStride);
                    simdgroup_multiply_accumulate(a20, ma, mb0, a20);
                    simdgroup_multiply_accumulate(a21, ma, mb1, a21);
                    simdgroup_multiply_accumulate(a22, ma, mb2, a22);
                    simdgroup_multiply_accumulate(a23, ma, mb3, a23);
                }
                if (sg_rem > 24) {
                    simdgroup_load(ma, &sx[m_sg + 24][ks], kTileStride);
                    simdgroup_multiply_accumulate(a30, ma, mb0, a30);
                    simdgroup_multiply_accumulate(a31, ma, mb1, a31);
                    simdgroup_multiply_accumulate(a32, ma, mb2, a32);
                    simdgroup_multiply_accumulate(a33, ma, mb3, a33);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sg = n0 + n_sg_local;
    sg_store_tile_moe(a00, &s_out[sg][0], sm_pair, m_sg + 0,  cnt, out, n_sg + 0,  p, lane);
    sg_store_tile_moe(a01, &s_out[sg][0], sm_pair, m_sg + 0,  cnt, out, n_sg + 8,  p, lane);
    sg_store_tile_moe(a02, &s_out[sg][0], sm_pair, m_sg + 0,  cnt, out, n_sg + 16, p, lane);
    sg_store_tile_moe(a03, &s_out[sg][0], sm_pair, m_sg + 0,  cnt, out, n_sg + 24, p, lane);
    sg_store_tile_moe(a10, &s_out[sg][0], sm_pair, m_sg + 8,  cnt, out, n_sg + 0,  p, lane);
    sg_store_tile_moe(a11, &s_out[sg][0], sm_pair, m_sg + 8,  cnt, out, n_sg + 8,  p, lane);
    sg_store_tile_moe(a12, &s_out[sg][0], sm_pair, m_sg + 8,  cnt, out, n_sg + 16, p, lane);
    sg_store_tile_moe(a13, &s_out[sg][0], sm_pair, m_sg + 8,  cnt, out, n_sg + 24, p, lane);
    sg_store_tile_moe(a20, &s_out[sg][0], sm_pair, m_sg + 16, cnt, out, n_sg + 0,  p, lane);
    sg_store_tile_moe(a21, &s_out[sg][0], sm_pair, m_sg + 16, cnt, out, n_sg + 8,  p, lane);
    sg_store_tile_moe(a22, &s_out[sg][0], sm_pair, m_sg + 16, cnt, out, n_sg + 16, p, lane);
    sg_store_tile_moe(a23, &s_out[sg][0], sm_pair, m_sg + 16, cnt, out, n_sg + 24, p, lane);
    sg_store_tile_moe(a30, &s_out[sg][0], sm_pair, m_sg + 24, cnt, out, n_sg + 0,  p, lane);
    sg_store_tile_moe(a31, &s_out[sg][0], sm_pair, m_sg + 24, cnt, out, n_sg + 8,  p, lane);
    sg_store_tile_moe(a32, &s_out[sg][0], sm_pair, m_sg + 24, cnt, out, n_sg + 16, p, lane);
    sg_store_tile_moe(a33, &s_out[sg][0], sm_pair, m_sg + 24, cnt, out, n_sg + 24, p, lane);
}

// Roof-Line Hybrid NF3 MoE for m16/verify (tg=128, BN=32, works for BOTH W13 and W2!):
// - cnt <= 4: zero-SMEM W=4 coalesced vector path (1.10x faster than W=8!)
// - cnt >= 5: Apple9 simdgroup_matrix BM=16, BN=32, BK=64 (7.875 KiB SRAM, 1.25x-1.91x faster!)
kernel void moe_nf3_grouped_m16_kernel(
    device const bfloat* x [[buffer(0)]],
    device const int* items [[buffer(1)]],
    device const int* item_count [[buffer(2)]],
    device const int* members [[buffer(3)]],
    device const uint* lo2 [[buffer(4)]],
    device const uint* hi1 [[buffer(5)]],
    device const uchar* scales [[buffer(6)]],
    device const float* outer_arr [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant MoeGroupArgs& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int sm_pair[64];
    threadgroup int sm_src[64];

    const int it = int(tg_pos.y);
    if (it >= *item_count) return;

    const int e = items[3 * it + 0];
    const int first = items[3 * it + 1];
    const int cnt = min(64, items[3 * it + 2]);
    const int N_tot = (p.is_w13 != 0) ? (2 * p.M_or_N) : p.M_or_N;
    const int n0 = int(tg_pos.x) * 32;
    if (n0 >= N_tot || cnt <= 0) return;

    if (int(tid) < cnt) {
        const int pair = members[first + int(tid)];
        sm_pair[tid] = pair;
        sm_src[tid] = (p.is_w13 != 0) ? (pair / p.top_k) : pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float outer = outer_arr[e];
    const int num_g = p.K >> 5;
    const ulong gpr = ulong(num_g);
    const ulong e_row_base = ulong(e) * ulong(N_tot);

    if (cnt <= 4 || (p.K & 63) != 0) {
        const int sub_in_blk = int(tid >> 2);  // 0..31 (32 rows/tg, W=4!)
        const int sub_lane = int(tid & 3u);
        const int row_in_e = n0 + sub_in_blk;
        const bool valid = (row_in_e < N_tot);
        const ulong er = e_row_base + ulong(valid ? row_in_e : 0);
        device const uint2* lg = reinterpret_cast<device const uint2*>(lo2 + er * gpr * 2ul);
        device const uint* hg = hi1 + er * gpr;
        device const uchar* sg_ptr = scales + er * gpr;

        for (int rb = 0; rb < cnt; rb += 4) {
            const int nr = min(4, cnt - rb);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (valid) {
                device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + ulong(sm_src[rb + 0]) * ulong(p.K));
                if (nr == 1) {
                    for (int g = sub_lane; g < num_g; g += 4) {
                        const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                        a0 = fma(dot_nf3_32_l1_dec(lg[g], hg[g], x0 + g * 8), sc, a0);
                    }
                } else if (nr == 2) {
                    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + ulong(sm_src[rb + 1]) * ulong(p.K));
                    for (int g = sub_lane; g < num_g; g += 4) {
                        const uint2 lo = lg[g];
                        const uint hi = hg[g];
                        const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                        float l0 = 0.0f, l1 = 0.0f;
                        const uint lw[2] = {lo.x, lo.y};
                        for (int h = 0; h < 2; ++h) {
                            const uint lo_w = lw[h];
                            const uint hi_w = hi >> (h * 16);
                            for (int b = 0; b < 4; ++b) {
                                const int i0 = 4 * b;
                                const float4 w4 = float4(
                                    nf3_decode_reg(((lo_w >> (2 * (i0 + 0))) & 3u) | (((hi_w >> (i0 + 0)) & 1u) << 2)),
                                    nf3_decode_reg(((lo_w >> (2 * (i0 + 1))) & 3u) | (((hi_w >> (i0 + 1)) & 1u) << 2)),
                                    nf3_decode_reg(((lo_w >> (2 * (i0 + 2))) & 3u) | (((hi_w >> (i0 + 2)) & 1u) << 2)),
                                    nf3_decode_reg(((lo_w >> (2 * (i0 + 3))) & 3u) | (((hi_w >> (i0 + 3)) & 1u) << 2)));
                                const int xidx = g * 8 + h * 4 + b;
                                l0 += dot(w4, float4(x0[xidx]));
                                l1 += dot(w4, float4(x1[xidx]));
                            }
                        }
                        a0 = fma(l0, sc, a0);
                        a1 = fma(l1, sc, a1);
                    }
                } else {
                    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + ulong(sm_src[rb + 1]) * ulong(p.K));
                    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + ulong(sm_src[rb + 2]) * ulong(p.K));
                    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + ulong(sm_src[rb + min(3, nr - 1)]) * ulong(p.K));
                    for (int g = sub_lane; g < num_g; g += 4) {
                        const uint2 lo = lg[g];
                        const uint hi = hg[g];
                        const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
                        const uint lw[2] = {lo.x, lo.y};
                        for (int h = 0; h < 2; ++h) {
                            const uint lo_w = lw[h];
                            const uint hi_w = hi >> (h * 16);
                            for (int b = 0; b < 4; ++b) {
                                const int i0 = 4 * b;
                                const float4 w4 = float4(
                                    nf3_decode_reg(((lo_w >> (2 * (i0 + 0))) & 3u) | (((hi_w >> (i0 + 0)) & 1u) << 2)),
                                    nf3_decode_reg(((lo_w >> (2 * (i0 + 1))) & 3u) | (((hi_w >> (i0 + 1)) & 1u) << 2)),
                                    nf3_decode_reg(((lo_w >> (2 * (i0 + 2))) & 3u) | (((hi_w >> (i0 + 2)) & 1u) << 2)),
                                    nf3_decode_reg(((lo_w >> (2 * (i0 + 3))) & 3u) | (((hi_w >> (i0 + 3)) & 1u) << 2)));
                                const int xidx = g * 8 + h * 4 + b;
                                l0 += dot(w4, float4(x0[xidx]));
                                l1 += dot(w4, float4(x1[xidx]));
                                l2 += dot(w4, float4(x2[xidx]));
                                if (nr > 3) l3 += dot(w4, float4(x3[xidx]));
                            }
                        }
                        a0 = fma(l0, sc, a0);
                        a1 = fma(l1, sc, a1);
                        a2 = fma(l2, sc, a2);
                        if (nr > 3) a3 = fma(l3, sc, a3);
                    }
                }
            }
            a0 = subwarp_sum_4(a0);
            if (nr > 1) a1 = subwarp_sum_4(a1);
            if (nr > 2) a2 = subwarp_sum_4(a2);
            if (nr > 3) a3 = subwarp_sum_4(a3);
            if (p.is_w13 != 0) {
                const float u0 = simd_shuffle_xor(a0, 4);
                const float u1 = (nr > 1) ? simd_shuffle_xor(a1, 4) : 0.0f;
                const float u2 = (nr > 2) ? simd_shuffle_xor(a2, 4) : 0.0f;
                const float u3 = (nr > 3) ? simd_shuffle_xor(a3, 4) : 0.0f;
                const int m = row_in_e >> 1;
                if ((sub_in_blk & 1) == 0 && sub_lane == 0 && m < p.M_or_N) {
                    const float gs[4] = {a0, a1, a2, a3};
                    const float us[4] = {u0, u1, u2, u3};
                    for (int r = 0; r < nr; ++r) {
                        const float g_bf = bf_round(gs[r]);
                        const float u_bf = bf_round(us[r]);
                        const float gv = p.gate_cap * tanh(g_bf / p.gate_cap);
                        const float uv = p.up_cap * tanh(u_bf / p.up_cap);
                        const float sig = 1.0f / (1.0f + exp(-g_bf));
                        out[ulong(sm_pair[rb + r]) * ulong(p.M_or_N) + ulong(m)] = to_bf(gv * sig * uv);
                    }
                }
            } else if (sub_lane == 0 && valid) {
                out[ulong(sm_pair[rb + 0]) * ulong(p.M_or_N) + ulong(row_in_e)] = to_bf(a0);
                if (nr > 1) out[ulong(sm_pair[rb + 1]) * ulong(p.M_or_N) + ulong(row_in_e)] = to_bf(a1);
                if (nr > 2) out[ulong(sm_pair[rb + 2]) * ulong(p.M_or_N) + ulong(row_in_e)] = to_bf(a2);
                if (nr > 3) out[ulong(sm_pair[rb + 3]) * ulong(p.M_or_N) + ulong(row_in_e)] = to_bf(a3);
            }
        }
        return;
    }

    // cnt >= 5 && (K & 63) == 0: Apple9 simdgroup_matrix BM=16, BN=32, BK=64 (4 SGs split N, 7.875 KiB SRAM!)
    threadgroup bfloat sx[16][68];
    threadgroup bfloat sw[32][68];
    threadgroup float s_out[4][64];
    const int n_sg_local = int(sg) * 8;
    const int wn = int(tid >> 2);          // 0..31
    const int half4 = int(tid & 3u);       // 0..3 (4 x 16 = 64 elems)
    const int g_loc = half4 >> 1;          // 0..1
    const int hid = half4 & 1;             // 0..1
    const int lk16 = half4 * 16;
    const int xr = int(tid >> 3);          // 0..15
    const int xk8 = int(tid & 7u) * 8;     // 0..56
    const int gn = n0 + wn;
    const bool valid_gn = (gn < N_tot);
    const ulong er = e_row_base + ulong(valid_gn ? gn : 0);
    device const uint* lo_row = lo2 + er * gpr * 2ul;
    device const uint* hi_row = hi1 + er * gpr;
    device const uchar* s_row = scales + er * gpr;

    for (int mb = 0; mb < cnt; mb += 16) {
        const int rem_m = min(16, cnt - mb);
        const bool valid_x = (xr < rem_m);
        device const bfloat* x_row = valid_x ? (x + ulong(sm_src[mb + xr]) * ulong(p.K)) : x;
        simdgroup_matrix<float, 8, 8> a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int k0 = 0; k0 < p.K; k0 += 64) {
            const int g = (k0 >> 5) + g_loc;
            threadgroup ushort4* sxp = reinterpret_cast<threadgroup ushort4*>(&sx[xr][xk8]);
            if (valid_x) {
                device const ushort4* xp = reinterpret_cast<device const ushort4*>(x_row + ulong(k0 + xk8));
                sxp[0] = xp[0]; sxp[1] = xp[1];
            } else {
                sxp[0] = ushort4(0); sxp[1] = ushort4(0);
            }
            threadgroup bfloat4* sw4 = reinterpret_cast<threadgroup bfloat4*>(&sw[wn][lk16]);
            if (valid_gn) {
                const float sc = e4m3_dev(uint(s_row[g])) * outer;
                const uint lo_w = lo_row[ulong(g) * 2ul + ulong(hid)];
                const uint hi_w = hi_row[g] >> (hid * 16);
                for (int b = 0; b < 4; ++b) {
                    const int i = 4 * b;
                    sw4[b] = bfloat4(float4(
                        nf3_decode_reg(((lo_w >> (2 * (i + 0))) & 3u) | (((hi_w >> (i + 0)) & 1u) << 2)),
                        nf3_decode_reg(((lo_w >> (2 * (i + 1))) & 3u) | (((hi_w >> (i + 1)) & 1u) << 2)),
                        nf3_decode_reg(((lo_w >> (2 * (i + 2))) & 3u) | (((hi_w >> (i + 2)) & 1u) << 2)),
                        nf3_decode_reg(((lo_w >> (2 * (i + 3))) & 3u) | (((hi_w >> (i + 3)) & 1u) << 2))) * sc);
                }
            } else {
                threadgroup ushort4* swp = reinterpret_cast<threadgroup ushort4*>(&sw[wn][lk16]);
                swp[0] = ushort4(0); swp[1] = ushort4(0); swp[2] = ushort4(0); swp[3] = ushort4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int ks = 0; ks < 64; ks += 8) {
                simdgroup_matrix<bfloat, 8, 8> mb_mat, ma;
                simdgroup_load(mb_mat, &sw[n_sg_local][ks], 68, ulong2(0, 0), true);
                simdgroup_load(ma, &sx[0][ks], 68);
                simdgroup_multiply_accumulate(a0, ma, mb_mat, a0);
                if (rem_m > 8) {
                    simdgroup_load(ma, &sx[8][ks], 68);
                    simdgroup_multiply_accumulate(a1, ma, mb_mat, a1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        sg_store_tile_moe(a0, &s_out[sg][0], sm_pair, mb + 0, mb + rem_m, out, n0 + n_sg_local, p, lane);
        if (rem_m > 8) {
            sg_store_tile_moe(a1, &s_out[sg][0], sm_pair, mb + 8, mb + rem_m, out, n0 + n_sg_local, p, lane);
        }
    }
}

// Roof-Line Coalesced NF3 MoE W2 for m16/verify (W=4 -> 36/4=9 exact iters for K=1152, 64 rows/tg, ZERO tail waste!)
kernel void moe_nf3_grouped_m16_w2_kernel(
    device const bfloat* x [[buffer(0)]],
    device const int* items [[buffer(1)]],
    device const int* item_count [[buffer(2)]],
    device const int* members [[buffer(3)]],
    device const uint* lo2 [[buffer(4)]],
    device const uint* hi1 [[buffer(5)]],
    device const uchar* scales [[buffer(6)]],
    device const float* outer_arr [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant MoeGroupArgs& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int sm_pair[64];

    const int it = int(tg_pos.y);
    if (it >= *item_count) return;

    const int e = items[3 * it + 0];
    const int first = items[3 * it + 1];
    const int cnt = min(64, items[3 * it + 2]);
    const int N_tot = p.M_or_N;
    const int sub_in_blk = int(tid >> 2);  // 0..63 (64 rows/tg, W=4)
    const int sub_lane = int(tid & 3u);
    const int row_in_e = int(tg_pos.x) * 64 + sub_in_blk;
    if (int(tg_pos.x) * 64 >= N_tot || cnt <= 0) return;

    if (int(tid) < cnt) sm_pair[tid] = members[first + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_in_e >= N_tot) return;
    const float outer = outer_arr[e];
    const int num_g = p.K >> 5;
    const ulong gpr = ulong(num_g);
    const ulong er = ulong(e) * ulong(N_tot) + ulong(row_in_e);
    device const uint2* lg = reinterpret_cast<device const uint2*>(lo2 + er * gpr * 2ul);
    device const uint* hg = hi1 + er * gpr;
    device const uchar* sg_ptr = scales + er * gpr;

    for (int rb = 0; rb < cnt; rb += 4) {
        const int nr = min(4, cnt - rb);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const ushort4* x0 = reinterpret_cast<device const ushort4*>(x + ulong(sm_pair[rb + 0]) * ulong(p.K));
        if (nr == 1) {
            for (int g = sub_lane; g < num_g; g += 4) {
                const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                a0 = fma(dot_nf3_32_l1_dec(lg[g], hg[g], x0 + g * 8), sc, a0);
            }
        } else if (nr == 2) {
            device const ushort4* x1 = reinterpret_cast<device const ushort4*>(x + ulong(sm_pair[rb + 1]) * ulong(p.K));
            for (int g = sub_lane; g < num_g; g += 4) {
                const uint2 lo = lg[g];
                const uint hi = hg[g];
                const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                float l0 = 0.0f, l1 = 0.0f;
                const uint lw[2] = {lo.x, lo.y};
                for (int h = 0; h < 2; ++h) {
                    const uint lo_w = lw[h];
                    const uint hi_w = hi >> (h * 16);
                    for (int b = 0; b < 4; ++b) {
                        const int i0 = 4 * b;
                        const float4 w4 = float4(
                            nf3_decode_reg(((lo_w >> (2 * (i0 + 0))) & 3u) | (((hi_w >> (i0 + 0)) & 1u) << 2)),
                            nf3_decode_reg(((lo_w >> (2 * (i0 + 1))) & 3u) | (((hi_w >> (i0 + 1)) & 1u) << 2)),
                            nf3_decode_reg(((lo_w >> (2 * (i0 + 2))) & 3u) | (((hi_w >> (i0 + 2)) & 1u) << 2)),
                            nf3_decode_reg(((lo_w >> (2 * (i0 + 3))) & 3u) | (((hi_w >> (i0 + 3)) & 1u) << 2)));
                        const int xidx = g * 8 + h * 4 + b;
                        l0 += dot(w4, bf4_u16(x0[xidx]));
                        l1 += dot(w4, bf4_u16(x1[xidx]));
                    }
                }
                a0 = fma(l0, sc, a0);
                a1 = fma(l1, sc, a1);
            }
        } else {
            device const ushort4* x1 = reinterpret_cast<device const ushort4*>(x + ulong(sm_pair[rb + 1]) * ulong(p.K));
            device const ushort4* x2 = reinterpret_cast<device const ushort4*>(x + ulong(sm_pair[rb + 2]) * ulong(p.K));
            device const ushort4* x3 = reinterpret_cast<device const ushort4*>(x + ulong(sm_pair[rb + min(3, nr - 1)]) * ulong(p.K));
            for (int g = sub_lane; g < num_g; g += 4) {
                const uint2 lo = lg[g];
                const uint hi = hg[g];
                const float sc = e4m3_dev(uint(sg_ptr[g])) * outer;
                float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
                const uint lw[2] = {lo.x, lo.y};
                for (int h = 0; h < 2; ++h) {
                    const uint lo_w = lw[h];
                    const uint hi_w = hi >> (h * 16);
                    for (int b = 0; b < 4; ++b) {
                        const int i0 = 4 * b;
                        const float4 w4 = float4(
                            nf3_decode_reg(((lo_w >> (2 * (i0 + 0))) & 3u) | (((hi_w >> (i0 + 0)) & 1u) << 2)),
                            nf3_decode_reg(((lo_w >> (2 * (i0 + 1))) & 3u) | (((hi_w >> (i0 + 1)) & 1u) << 2)),
                            nf3_decode_reg(((lo_w >> (2 * (i0 + 2))) & 3u) | (((hi_w >> (i0 + 2)) & 1u) << 2)),
                            nf3_decode_reg(((lo_w >> (2 * (i0 + 3))) & 3u) | (((hi_w >> (i0 + 3)) & 1u) << 2)));
                        const int xidx = g * 8 + h * 4 + b;
                        l0 += dot(w4, bf4_u16(x0[xidx]));
                        l1 += dot(w4, bf4_u16(x1[xidx]));
                        l2 += dot(w4, bf4_u16(x2[xidx]));
                        if (nr > 3) l3 += dot(w4, bf4_u16(x3[xidx]));
                    }
                }
                a0 = fma(l0, sc, a0);
                a1 = fma(l1, sc, a1);
                a2 = fma(l2, sc, a2);
                if (nr > 3) a3 = fma(l3, sc, a3);
            }
        }
        a0 = subwarp_sum_4(a0);
        if (nr > 1) a1 = subwarp_sum_4(a1);
        if (nr > 2) a2 = subwarp_sum_4(a2);
        if (nr > 3) a3 = subwarp_sum_4(a3);
        if (sub_lane == 0) {
            out[ulong(sm_pair[rb + 0]) * ulong(N_tot) + ulong(row_in_e)] = to_bf(a0);
            if (nr > 1) out[ulong(sm_pair[rb + 1]) * ulong(N_tot) + ulong(row_in_e)] = to_bf(a1);
            if (nr > 2) out[ulong(sm_pair[rb + 2]) * ulong(N_tot) + ulong(row_in_e)] = to_bf(a2);
            if (nr > 3) out[ulong(sm_pair[rb + 3]) * ulong(N_tot) + ulong(row_in_e)] = to_bf(a3);
        }
    }
}

// Grouped MXFP8 MoE (BM=64, BN=64, BK=32, tg=128 -> SINGLE K-pass for all cnt<=64, 10.5 KiB SRAM!)
kernel void moe_mxfp8_grouped_kernel(
    device const bfloat* x [[buffer(0)]],
    device const int* items [[buffer(1)]],
    device const int* item_count [[buffer(2)]],
    device const int* members [[buffer(3)]],
    device const uchar* codes [[buffer(4)]],
    device const uchar* scales [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant MoeGroupArgs& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sx[64][kTileStride];
    threadgroup bfloat sw[64][kTileStride];
    threadgroup float s_out[4][64];
    threadgroup int sm_pair[64];
    threadgroup int sm_src[64];

    const int it = int(tg_pos.y);
    if (it >= *item_count) return;

    const int e = items[3 * it + 0];
    const int first = items[3 * it + 1];
    const int cnt = min(64, items[3 * it + 2]);
    const int N_tot = (p.is_w13 != 0) ? (2 * p.M_or_N) : p.M_or_N;
    const int n0 = int(tg_pos.x) * 64;
    if (n0 >= N_tot || cnt <= 0) return;

    if (int(tid) < cnt) {
        const int pair = members[first + int(tid)];
        sm_pair[tid] = pair;
        sm_src[tid] = (p.is_w13 != 0) ? (pair / p.top_k) : pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong num_g = ulong(p.K >> 5);
    const ulong e_row_base = ulong(e) * ulong(N_tot);
    const int m_sg = int(sg >> 1) * 32;
    const int n_sg_local = int(sg & 1u) * 32;
    const int sg_rem = min(32, cnt - m_sg);
    const int wn = int(tid >> 1);
    const int half_id = int(tid & 1u);
    const int lk16 = half_id * 16;
    const int gn = n0 + wn;

    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < p.K; k0 += 32) {
        const int g = k0 >> 5;
        threadgroup ushort4* sxp = reinterpret_cast<threadgroup ushort4*>(&sx[wn][lk16]);
        if (wn < cnt && k0 + lk16 + 16 <= p.K) {
            const int srow = sm_src[wn];
            device const ushort4* xp = reinterpret_cast<device const ushort4*>(x + ulong(srow) * ulong(p.K) + ulong(k0 + lk16));
            sxp[0] = xp[0]; sxp[1] = xp[1]; sxp[2] = xp[2]; sxp[3] = xp[3];
        } else {
            sxp[0] = ushort4(0); sxp[1] = ushort4(0); sxp[2] = ushort4(0); sxp[3] = ushort4(0);
        }
        threadgroup bfloat4* sw4 = reinterpret_cast<threadgroup bfloat4*>(&sw[wn][lk16]);
        if (gn < N_tot) {
            const ulong er = e_row_base + ulong(gn);
            const float sc = e8m0_dev(uint(scales[er * num_g + ulong(g)]));
            const uint4 cv = *(reinterpret_cast<device const uint4*>(codes + er * ulong(p.K) + ulong(k0 + lk16)));
            const uint w[4] = {cv.x, cv.y, cv.z, cv.w};
            for (int b = 0; b < 4; ++b) {
                const uint pk = w[b];
                sw4[b] = bfloat4(
                    to_bf(e4m3_dev(pk & 0xffu) * sc),
                    to_bf(e4m3_dev((pk >> 8) & 0xffu) * sc),
                    to_bf(e4m3_dev((pk >> 16) & 0xffu) * sc),
                    to_bf(e4m3_dev((pk >> 24) & 0xffu) * sc));
            }
        } else {
            threadgroup ushort4* swp = reinterpret_cast<threadgroup ushort4*>(&sw[wn][lk16]);
            swp[0] = ushort4(0); swp[1] = ushort4(0); swp[2] = ushort4(0); swp[3] = ushort4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_rem > 0) {
            for (int ks = 0; ks < 32; ks += 8) {
                simdgroup_matrix<bfloat, 8, 8> mb0, mb1, mb2, mb3, ma;
                simdgroup_load(mb0, &sw[n_sg_local + 0][ks],  kTileStride, ulong2(0, 0), true);
                simdgroup_load(mb1, &sw[n_sg_local + 8][ks],  kTileStride, ulong2(0, 0), true);
                simdgroup_load(mb2, &sw[n_sg_local + 16][ks], kTileStride, ulong2(0, 0), true);
                simdgroup_load(mb3, &sw[n_sg_local + 24][ks], kTileStride, ulong2(0, 0), true);
                simdgroup_load(ma, &sx[m_sg + 0][ks], kTileStride);
                simdgroup_multiply_accumulate(a00, ma, mb0, a00);
                simdgroup_multiply_accumulate(a01, ma, mb1, a01);
                simdgroup_multiply_accumulate(a02, ma, mb2, a02);
                simdgroup_multiply_accumulate(a03, ma, mb3, a03);
                if (sg_rem > 8) {
                    simdgroup_load(ma, &sx[m_sg + 8][ks], kTileStride);
                    simdgroup_multiply_accumulate(a10, ma, mb0, a10);
                    simdgroup_multiply_accumulate(a11, ma, mb1, a11);
                    simdgroup_multiply_accumulate(a12, ma, mb2, a12);
                    simdgroup_multiply_accumulate(a13, ma, mb3, a13);
                }
                if (sg_rem > 16) {
                    simdgroup_load(ma, &sx[m_sg + 16][ks], kTileStride);
                    simdgroup_multiply_accumulate(a20, ma, mb0, a20);
                    simdgroup_multiply_accumulate(a21, ma, mb1, a21);
                    simdgroup_multiply_accumulate(a22, ma, mb2, a22);
                    simdgroup_multiply_accumulate(a23, ma, mb3, a23);
                }
                if (sg_rem > 24) {
                    simdgroup_load(ma, &sx[m_sg + 24][ks], kTileStride);
                    simdgroup_multiply_accumulate(a30, ma, mb0, a30);
                    simdgroup_multiply_accumulate(a31, ma, mb1, a31);
                    simdgroup_multiply_accumulate(a32, ma, mb2, a32);
                    simdgroup_multiply_accumulate(a33, ma, mb3, a33);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sg = n0 + n_sg_local;
    sg_store_tile_moe(a00, &s_out[sg][0], sm_pair, m_sg + 0,  cnt, out, n_sg + 0,  p, lane);
    sg_store_tile_moe(a01, &s_out[sg][0], sm_pair, m_sg + 0,  cnt, out, n_sg + 8,  p, lane);
    sg_store_tile_moe(a02, &s_out[sg][0], sm_pair, m_sg + 0,  cnt, out, n_sg + 16, p, lane);
    sg_store_tile_moe(a03, &s_out[sg][0], sm_pair, m_sg + 0,  cnt, out, n_sg + 24, p, lane);
    sg_store_tile_moe(a10, &s_out[sg][0], sm_pair, m_sg + 8,  cnt, out, n_sg + 0,  p, lane);
    sg_store_tile_moe(a11, &s_out[sg][0], sm_pair, m_sg + 8,  cnt, out, n_sg + 8,  p, lane);
    sg_store_tile_moe(a12, &s_out[sg][0], sm_pair, m_sg + 8,  cnt, out, n_sg + 16, p, lane);
    sg_store_tile_moe(a13, &s_out[sg][0], sm_pair, m_sg + 8,  cnt, out, n_sg + 24, p, lane);
    sg_store_tile_moe(a20, &s_out[sg][0], sm_pair, m_sg + 16, cnt, out, n_sg + 0,  p, lane);
    sg_store_tile_moe(a21, &s_out[sg][0], sm_pair, m_sg + 16, cnt, out, n_sg + 8,  p, lane);
    sg_store_tile_moe(a22, &s_out[sg][0], sm_pair, m_sg + 16, cnt, out, n_sg + 16, p, lane);
    sg_store_tile_moe(a23, &s_out[sg][0], sm_pair, m_sg + 16, cnt, out, n_sg + 24, p, lane);
    sg_store_tile_moe(a30, &s_out[sg][0], sm_pair, m_sg + 24, cnt, out, n_sg + 0,  p, lane);
    sg_store_tile_moe(a31, &s_out[sg][0], sm_pair, m_sg + 24, cnt, out, n_sg + 8,  p, lane);
    sg_store_tile_moe(a32, &s_out[sg][0], sm_pair, m_sg + 24, cnt, out, n_sg + 16, p, lane);
    sg_store_tile_moe(a33, &s_out[sg][0], sm_pair, m_sg + 24, cnt, out, n_sg + 24, p, lane);
}
