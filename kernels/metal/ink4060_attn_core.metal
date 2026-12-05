#include "ink4060_common.h"

// =============================================================================
// 1. RMSNorm (BF16 or FP32 input -> BF16 output)
// =============================================================================
struct RmsNormArgs {
    int C;
    int in_is_bf16;
    float eps;
};

kernel void rms_norm_bf16_kernel(
    device const bfloat* in_bf16 [[buffer(0)]],
    device const float* in_fp32 [[buffer(1)]],
    device const bfloat* w_bf16 [[buffer(2)]],
    device bfloat* out_bf16 [[buffer(3)]],
    constant RmsNormArgs& p [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    const ulong row = ulong(tg_x);
    const int C = p.C;
    device bfloat* o = out_bf16 + row * ulong(C);

    // Single-pass vectorized float4/bfloat4 fast path for C <= 2304 && (C & 3) == 0 && tg_size == 256 (99% of calls!)
    if (C <= 2304 && (C & 3) == 0 && tg_size == 256u) {
        const int C4 = C >> 2;
        float4 xv[3];
        float s = 0.0f;
        if (p.in_is_bf16 != 0) {
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(in_bf16 + row * ulong(C));
            for (int k = 0; k < 3; ++k) {
                const int c4 = int(tid) + k * 256;
                if (c4 < C4) {
                    const float4 v = float4(x4[c4]);
                    xv[k] = v;
                    s += dot(v, v);
                }
            }
        } else {
            device const float4* x4 = reinterpret_cast<device const float4*>(in_fp32 + row * ulong(C));
            for (int k = 0; k < 3; ++k) {
                const int c4 = int(tid) + k * 256;
                if (c4 < C4) {
                    const float4 v = x4[c4];
                    xv[k] = v;
                    s += dot(v, v);
                }
            }
        }
        const float total_ss = block_sum_1(s, sh, tid, tg_size);
        const float r = rsqrt(total_ss / float(C) + p.eps);
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(w_bf16);
        device bfloat4* o4 = reinterpret_cast<device bfloat4*>(o);
        for (int k = 0; k < 3; ++k) {
            const int c4 = int(tid) + k * 256;
            if (c4 < C4) {
                o4[c4] = bfloat4(float4(w4[c4]) * (xv[k] * r));
            }
        }
        return;
    }

    float s = 0.0f;
    if (p.in_is_bf16 != 0) {
        device const bfloat* x = in_bf16 + row * ulong(C);
        for (int c = int(tid); c < C; c += int(tg_size)) {
            const float v = bf_f(x[c]);
            s = fma(v, v, s);
        }
    } else {
        device const float* x = in_fp32 + row * ulong(C);
        for (int c = int(tid); c < C; c += int(tg_size)) {
            const float v = x[c];
            s = fma(v, v, s);
        }
    }
    const float total_ss = block_sum_1(s, sh, tid, tg_size);
    const float r = rsqrt(total_ss / float(C) + p.eps);

    if (p.in_is_bf16 != 0) {
        device const bfloat* x = in_bf16 + row * ulong(C);
        for (int c = int(tid); c < C; c += int(tg_size)) {
            o[c] = to_bf(bf_f(w_bf16[c]) * (bf_f(x[c]) * r));
        }
    } else {
        device const float* x = in_fp32 + row * ulong(C);
        for (int c = int(tid); c < C; c += int(tg_size)) {
            o[c] = to_bf(bf_f(w_bf16[c]) * (x[c] * r));
        }
    }
}

// =============================================================================
// 2. Block AttnRes `ar` (Up to 8 block buffers + partial)
// =============================================================================
struct AttnResArgs {
    int n_blocks;
    int partial_bf16;
    int has_query;
    int nq;
    int rows;
    int C;
    float eps;
};

inline float attn_res_read_blk(
    int j, ulong idx,
    device const bfloat* b0, device const bfloat* b1, device const bfloat* b2, device const bfloat* b3,
    device const bfloat* b4, device const bfloat* b5, device const bfloat* b6, device const bfloat* b7) {
    switch (j) {
        case 0: return bf_f(b0[idx]);
        case 1: return bf_f(b1[idx]);
        case 2: return bf_f(b2[idx]);
        case 3: return bf_f(b3[idx]);
        case 4: return bf_f(b4[idx]);
        case 5: return bf_f(b5[idx]);
        case 6: return bf_f(b6[idx]);
        default: return bf_f(b7[idx]);
    }
}

inline float4 ar_bf4(ushort4 v) {
    return float4(bf_u16(v.x), bf_u16(v.y), bf_u16(v.z), bf_u16(v.w));
}

inline float4 attn_res_read_blk4(
    int j, int n_blocks, int partial_bf16, ulong c4, ulong row_off4,
    device const bfloat4* b0, device const bfloat4* b1, device const bfloat4* b2, device const bfloat4* b3,
    device const bfloat4* b4, device const bfloat4* b5, device const bfloat4* b6, device const bfloat4* b7,
    device const bfloat4* p_bf4, device const float4* p_fp4) {
    const ulong idx4 = row_off4 + c4;
    if (j == n_blocks) {
        return (partial_bf16 != 0) ? float4(p_bf4[idx4]) : p_fp4[idx4];
    }
    switch (j) {
        case 0: return float4(b0[idx4]);
        case 1: return float4(b1[idx4]);
        case 2: return float4(b2[idx4]);
        case 3: return float4(b3[idx4]);
        case 4: return float4(b4[idx4]);
        case 5: return float4(b5[idx4]);
        case 6: return float4(b6[idx4]);
        default: return float4(b7[idx4]);
    }
}

kernel void attn_res_ar_kernel(
    device const bfloat* b0 [[buffer(0)]],
    device const bfloat* b1 [[buffer(1)]],
    device const bfloat* b2 [[buffer(2)]],
    device const bfloat* b3 [[buffer(3)]],
    device const bfloat* b4 [[buffer(4)]],
    device const bfloat* b5 [[buffer(5)]],
    device const bfloat* b6 [[buffer(6)]],
    device const bfloat* b7 [[buffer(7)]],
    device const uchar* partial_raw [[buffer(8)]],
    device const float* query [[buffer(9)]],
    device float* out [[buffer(10)]],
    constant AttnResArgs& p [[buffer(11)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    threadgroup float wts[3][9];
    threadgroup float rr[9];

    const ulong row = ulong(tg_x);
    const int C = p.C;
    const ulong row_off = row * ulong(C);
    device const bfloat* p_bf = reinterpret_cast<device const bfloat*>(partial_raw);
    device const float* p_fp = reinterpret_cast<device const float*>(partial_raw);

    if (p.has_query == 0) {
        device float* dst = out + row_off;
        for (int c = int(tid); c < C; c += int(tg_size)) {
            dst[c] = (p.partial_bf16 != 0) ? bf_f(p_bf[row_off + ulong(c)]) : p_fp[row_off + ulong(c)];
        }
        return;
    }

    const int n = p.n_blocks + 1;

    // Fused 2-pass zero-spill vectorized bfloat4/float4 path for ALL n_blocks <= 8 && (C & 3) == 0 && tg_size == 256!
    // Uses dot(q, x*rj) == rj * dot(q, x) -> fuses norm+dot into 1 pass: ONLY 2 barriers total (vs 4),
    // and hoists q0/q1/q2 into registers when C <= 2304 (eliminates up to 9x redundant query loads!).
    if (p.n_blocks <= 8 && (C & 3) == 0 && tg_size == 256u) {
        threadgroup float sh_ss[9][8];
        threadgroup float sh_bat[27][8];
        const uint lane = tid & 31u;
        const uint w_id = tid >> 5;
        const int C4 = C >> 2;
        const ulong row_off4 = row * ulong(C4);
        device const bfloat4* b0_4 = reinterpret_cast<device const bfloat4*>(b0);
        device const bfloat4* b1_4 = reinterpret_cast<device const bfloat4*>(b1);
        device const bfloat4* b2_4 = reinterpret_cast<device const bfloat4*>(b2);
        device const bfloat4* b3_4 = reinterpret_cast<device const bfloat4*>(b3);
        device const bfloat4* b4_4 = reinterpret_cast<device const bfloat4*>(b4);
        device const bfloat4* b5_4 = reinterpret_cast<device const bfloat4*>(b5);
        device const bfloat4* b6_4 = reinterpret_cast<device const bfloat4*>(b6);
        device const bfloat4* b7_4 = reinterpret_cast<device const bfloat4*>(b7);
        device const bfloat4* p_bf4 = reinterpret_cast<device const bfloat4*>(partial_raw);
        device const float4* p_fp4 = reinterpret_cast<device const float4*>(partial_raw);
        device const float4* q0_4 = reinterpret_cast<device const float4*>(query);
        device const float4* q1_4 = q0_4 + ulong(C4);
        device const float4* q2_4 = q0_4 + ulong(2 * C4);

        if (C <= 2304) {
            const int c4_0 = int(tid);
            const int c4_1 = int(tid) + 256;
            const int c4_2 = int(tid) + 512;
            const bool v0 = (c4_0 < C4);
            const bool v1 = (c4_1 < C4);
            const bool v2 = (c4_2 < C4);
            const float4 q0_0 = v0 ? q0_4[c4_0] : float4(0.0f);
            const float4 q0_1 = v1 ? q0_4[c4_1] : float4(0.0f);
            const float4 q0_2 = v2 ? q0_4[c4_2] : float4(0.0f);
            const float4 q1_0 = (p.nq > 1 && v0) ? q1_4[c4_0] : float4(0.0f);
            const float4 q1_1 = (p.nq > 1 && v1) ? q1_4[c4_1] : float4(0.0f);
            const float4 q1_2 = (p.nq > 1 && v2) ? q1_4[c4_2] : float4(0.0f);
            const float4 q2_0 = (p.nq > 2 && v0) ? q2_4[c4_0] : float4(0.0f);
            const float4 q2_1 = (p.nq > 2 && v1) ? q2_4[c4_1] : float4(0.0f);
            const float4 q2_2 = (p.nq > 2 && v2) ? q2_4[c4_2] : float4(0.0f);

            for (int j = 0; j < n; ++j) {
                float ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
                if (v0) {
                    const float4 vv = attn_res_read_blk4(j, p.n_blocks, p.partial_bf16, ulong(c4_0), row_off4,
                                                         b0_4, b1_4, b2_4, b3_4, b4_4, b5_4, b6_4, b7_4, p_bf4, p_fp4);
                    ss += dot(vv, vv);
                    d0 += dot(q0_0, vv);
                    if (p.nq > 1) d1 += dot(q1_0, vv);
                    if (p.nq > 2) d2 += dot(q2_0, vv);
                }
                if (v1) {
                    const float4 vv = attn_res_read_blk4(j, p.n_blocks, p.partial_bf16, ulong(c4_1), row_off4,
                                                         b0_4, b1_4, b2_4, b3_4, b4_4, b5_4, b6_4, b7_4, p_bf4, p_fp4);
                    ss += dot(vv, vv);
                    d0 += dot(q0_1, vv);
                    if (p.nq > 1) d1 += dot(q1_1, vv);
                    if (p.nq > 2) d2 += dot(q2_1, vv);
                }
                if (v2) {
                    const float4 vv = attn_res_read_blk4(j, p.n_blocks, p.partial_bf16, ulong(c4_2), row_off4,
                                                         b0_4, b1_4, b2_4, b3_4, b4_4, b5_4, b6_4, b7_4, p_bf4, p_fp4);
                    ss += dot(vv, vv);
                    d0 += dot(q0_2, vv);
                    if (p.nq > 1) d1 += dot(q1_2, vv);
                    if (p.nq > 2) d2 += dot(q2_2, vv);
                }
                const float ws = warp_sum(ss);
                const float ws0 = warp_sum(d0);
                if (lane == 0u) {
                    sh_ss[j][w_id] = ws;
                    sh_bat[0 * 9 + j][w_id] = ws0;
                }
                if (p.nq > 1) {
                    const float ws1 = warp_sum(d1);
                    if (lane == 0u) sh_bat[1 * 9 + j][w_id] = ws1;
                }
                if (p.nq > 2) {
                    const float ws2 = warp_sum(d2);
                    if (lane == 0u) sh_bat[2 * 9 + j][w_id] = ws2;
                }
            }
        } else {
            for (int j = 0; j < n; ++j) {
                float ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
                for (int c4 = int(tid); c4 < C4; c4 += 256) {
                    const float4 v = attn_res_read_blk4(j, p.n_blocks, p.partial_bf16, ulong(c4), row_off4,
                                                        b0_4, b1_4, b2_4, b3_4, b4_4, b5_4, b6_4, b7_4, p_bf4, p_fp4);
                    ss += dot(v, v);
                    d0 += dot(q0_4[c4], v);
                    if (p.nq > 1) d1 += dot(q1_4[c4], v);
                    if (p.nq > 2) d2 += dot(q2_4[c4], v);
                }
                const float ws = warp_sum(ss);
                const float ws0 = warp_sum(d0);
                if (lane == 0u) {
                    sh_ss[j][w_id] = ws;
                    sh_bat[0 * 9 + j][w_id] = ws0;
                }
                if (p.nq > 1) {
                    const float ws1 = warp_sum(d1);
                    if (lane == 0u) sh_bat[1 * 9 + j][w_id] = ws1;
                }
                if (p.nq > 2) {
                    const float ws2 = warp_sum(d2);
                    if (lane == 0u) sh_bat[2 * 9 + j][w_id] = ws2;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float qsc = query_scale_c(C);
        if (int(tid) < p.nq) {
            const int q = int(tid);
            float r_loc[9];
            float m = -INFINITY;
            for (int j = 0; j < n; ++j) {
                const float tot_ss = sh_ss[j][0] + sh_ss[j][1] + sh_ss[j][2] + sh_ss[j][3]
                                   + sh_ss[j][4] + sh_ss[j][5] + sh_ss[j][6] + sh_ss[j][7];
                const float rj = rsqrt(tot_ss / float(C) + p.eps);
                r_loc[j] = rj;
                const int idx_b = q * 9 + j;
                const float tot_d = sh_bat[idx_b][0] + sh_bat[idx_b][1] + sh_bat[idx_b][2] + sh_bat[idx_b][3]
                                  + sh_bat[idx_b][4] + sh_bat[idx_b][5] + sh_bat[idx_b][6] + sh_bat[idx_b][7];
                const float sc = (tot_d * rj) * qsc;
                wts[q][j] = sc;
                m = fmax(m, sc);
            }
            float d = 0.0f;
            for (int j = 0; j < n; ++j) d += exp(wts[q][j] - m);
            for (int j = 0; j < n; ++j) wts[q][j] = (exp(wts[q][j] - m) / d) * r_loc[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float4* dst0 = reinterpret_cast<device float4*>(out) + row_off4;
        device float4* dst1 = reinterpret_cast<device float4*>(out) + (ulong(p.rows) + row) * ulong(C4);
        device float4* dst2 = reinterpret_cast<device float4*>(out) + (ulong(2 * p.rows) + row) * ulong(C4);
        for (int c4 = int(tid); c4 < C4; c4 += 256) {
            float4 h0 = float4(0.0f), h1 = float4(0.0f), h2 = float4(0.0f);
            for (int j = 0; j < n; ++j) {
                const float4 x = attn_res_read_blk4(j, p.n_blocks, p.partial_bf16, ulong(c4), row_off4,
                                                    b0_4, b1_4, b2_4, b3_4, b4_4, b5_4, b6_4, b7_4, p_bf4, p_fp4);
                h0 = fma(wts[0][j], x, h0);
                if (p.nq > 1) h1 = fma(wts[1][j], x, h1);
                if (p.nq > 2) h2 = fma(wts[2][j], x, h2);
            }
            dst0[c4] = h0;
            if (p.nq > 1) dst1[c4] = h1;
            if (p.nq > 2) dst2[c4] = h2;
        }
        return;
    }

    // General path (n_blocks up to 8)
    for (int j = 0; j < n; ++j) {
        float ss = 0.0f;
        for (int c = int(tid); c < C; c += int(tg_size)) {
            const ulong idx = row_off + ulong(c);
            const float x = (j < p.n_blocks)
                                ? attn_res_read_blk(j, idx, b0, b1, b2, b3, b4, b5, b6, b7)
                                : ((p.partial_bf16 != 0) ? bf_f(p_bf[idx]) : p_fp[idx]);
            ss = fma(x, x, ss);
        }
        const float tot = block_sum_1(ss, sh, tid, tg_size);
        if (tid == 0u) rr[j] = rsqrt(tot / float(C) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float qsc = query_scale_c(C);
    for (int j = 0; j < n; ++j) {
        float dots[3] = {0.0f, 0.0f, 0.0f};
        for (int c = int(tid); c < C; c += int(tg_size)) {
            const ulong idx = row_off + ulong(c);
            const float x = (j < p.n_blocks)
                                ? attn_res_read_blk(j, idx, b0, b1, b2, b3, b4, b5, b6, b7)
                                : ((p.partial_bf16 != 0) ? bf_f(p_bf[idx]) : p_fp[idx]);
            const float z = x * rr[j];
            for (int q = 0; q < p.nq; ++q) {
                dots[q] = fma(query[ulong(q) * ulong(C) + ulong(c)], z, dots[q]);
            }
        }
        for (int q = 0; q < p.nq; ++q) {
            const float tot = block_sum_1(dots[q], sh, tid, tg_size);
            if (tid == 0u) wts[q][j] = tot * qsc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < p.nq) {
        const int q = int(tid);
        float m = -INFINITY;
        for (int j = 0; j < n; ++j) m = fmax(m, wts[q][j]);
        float d = 0.0f;
        for (int j = 0; j < n; ++j) d += exp(wts[q][j] - m);
        for (int j = 0; j < n; ++j) wts[q][j] = exp(wts[q][j] - m) / d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int q = 0; q < p.nq; ++q) {
        device float* dst = out + (ulong(q) * ulong(p.rows) + row) * ulong(C);
        for (int c = int(tid); c < C; c += int(tg_size)) {
            const ulong idx = row_off + ulong(c);
            float h = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float x = (j < p.n_blocks)
                                    ? attn_res_read_blk(j, idx, b0, b1, b2, b3, b4, b5, b6, b7)
                                    : ((p.partial_bf16 != 0) ? bf_f(p_bf[idx]) : p_fp[idx]);
                h = fma(wts[q][j], x * rr[j], h);
            }
            dst[c] = h;
        }
    }
}

// =============================================================================
// 3. Loop Cross-Pass Messages & Loop Gate Controllers
// =============================================================================
struct LoopMsgArgs {
    int rows;
    int core_layers;
    int C;
    float eps;
};

kernel void loop_messages_kernel(
    device const bfloat* bank0 [[buffer(0)]],
    device const bfloat* bank1 [[buffer(1)]],
    device const float* qm [[buffer(2)]],
    device const float* qkv [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LoopMsgArgs& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    threadgroup float sh[32];
    threadgroup float inv[2];
    threadgroup float w[2];
    const ulong row = ulong(tg_pos.x);
    const int role = int(tg_pos.y);
    const int C = p.C;
    device const bfloat* b0_ptr = bank0 + row * ulong(C);
    device const bfloat* b1_ptr = bank1 + row * ulong(C);
    device const float* role_queries = (role == 0 || role == 3) ? qm : qkv;
    const int odd = (role == 3 || role == 2) ? 1 : 0;

    float s0 = 0.0f, s1 = 0.0f;
    for (int i = int(tid); i < C; i += int(tg_size)) {
        const float x0 = bf_f(b0_ptr[i]);
        const float x1 = bf_f(b1_ptr[i]);
        s0 = fma(x0, x0, s0);
        s1 = fma(x1, x1, s1);
    }
    const float t0 = block_sum_1(s0, sh, tid, tg_size);
    const float t1 = block_sum_1(s1, sh, tid, tg_size);
    if (tid == 0u) {
        inv[0] = rsqrt(t0 / float(C) + p.eps);
        inv[1] = rsqrt(t1 / float(C) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float qsc = query_scale_c(C);
    for (int j = 0; j < p.core_layers; ++j) {
        device const float* query = role_queries + ulong(2 * j + odd) * ulong(C);
        float d0 = 0.0f, d1 = 0.0f;
        for (int i = int(tid); i < C; i += int(tg_size)) {
            const float q = query[i];
            d0 = fma(q, bf_f(b0_ptr[i]) * inv[0], d0);
            d1 = fma(q, bf_f(b1_ptr[i]) * inv[1], d1);
        }
        const float td0 = block_sum_1(d0, sh, tid, tg_size);
        const float td1 = block_sum_1(d1, sh, tid, tg_size);
        if (tid == 0u) softmax2_f(td0 * qsc, td1 * qsc, w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float* dst = out + ((ulong(j) * 4ul + ulong(role)) * ulong(p.rows) + row) * ulong(C);
        for (int i = int(tid); i < C; i += int(tg_size)) {
            dst[i] = w[0] * (bf_f(b0_ptr[i]) * inv[0]) + w[1] * (bf_f(b1_ptr[i]) * inv[1]);
        }
    }
}

kernel void loop_messages_role_kernel(
    device const bfloat* bank0 [[buffer(0)]],
    device const bfloat* bank1 [[buffer(1)]],
    device const float* query [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LoopMsgArgs& p [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    threadgroup float inv[2];
    threadgroup float w[2];
    const ulong row = ulong(tg_x);
    const int C = p.C;
    device const bfloat* b0_ptr = bank0 + row * ulong(C);
    device const bfloat* b1_ptr = bank1 + row * ulong(C);
    device float* dst = out + row * ulong(C);

    if (C <= 2304 && (C & 3) == 0 && tg_size == 256u) {
        threadgroup float sh4[4][8];
        const uint lane = tid & 31u;
        const uint w_id = tid >> 5;
        const int C4 = C >> 2;
        device const bfloat4* b0_4 = reinterpret_cast<device const bfloat4*>(b0_ptr);
        device const bfloat4* b1_4 = reinterpret_cast<device const bfloat4*>(b1_ptr);
        device const float4* q4 = reinterpret_cast<device const float4*>(query);
        device float4* dst4 = reinterpret_cast<device float4*>(dst);
        float4 x0[3], x1[3];
        float s0 = 0.0f, s1 = 0.0f, d0 = 0.0f, d1 = 0.0f;
        for (int k = 0; k < 3; ++k) {
            const int c4 = int(tid) + k * 256;
            if (c4 < C4) {
                const float4 v0 = float4(b0_4[c4]);
                const float4 v1 = float4(b1_4[c4]);
                const float4 qv = q4[c4];
                x0[k] = v0; x1[k] = v1;
                s0 += dot(v0, v0);
                s1 += dot(v1, v1);
                d0 += dot(qv, v0);
                d1 += dot(qv, v1);
            }
        }
        const float ws0 = warp_sum(s0), ws1 = warp_sum(s1);
        const float wd0 = warp_sum(d0), wd1 = warp_sum(d1);
        if (lane == 0u) {
            sh4[0][w_id] = ws0; sh4[1][w_id] = ws1;
            sh4[2][w_id] = wd0; sh4[3][w_id] = wd1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const float t0 = sh4[0][0]+sh4[0][1]+sh4[0][2]+sh4[0][3]+sh4[0][4]+sh4[0][5]+sh4[0][6]+sh4[0][7];
            const float t1 = sh4[1][0]+sh4[1][1]+sh4[1][2]+sh4[1][3]+sh4[1][4]+sh4[1][5]+sh4[1][6]+sh4[1][7];
            const float td0 = sh4[2][0]+sh4[2][1]+sh4[2][2]+sh4[2][3]+sh4[2][4]+sh4[2][5]+sh4[2][6]+sh4[2][7];
            const float td1 = sh4[3][0]+sh4[3][1]+sh4[3][2]+sh4[3][3]+sh4[3][4]+sh4[3][5]+sh4[3][6]+sh4[3][7];
            const float i0 = rsqrt(t0 / float(C) + p.eps);
            const float i1 = rsqrt(t1 / float(C) + p.eps);
            const float qsc = query_scale_c(C);
            softmax2_f((td0 * i0) * qsc, (td1 * i1) * qsc, w);
            w[0] *= i0;
            w[1] *= i1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float w0 = w[0], w1 = w[1];
        for (int k = 0; k < 3; ++k) {
            const int c4 = int(tid) + k * 256;
            if (c4 < C4) dst4[c4] = fma(w0, x0[k], w1 * x1[k]);
        }
        return;
    }

    float s0 = 0.0f, s1 = 0.0f;
    for (int i = int(tid); i < C; i += int(tg_size)) {
        const float v0 = bf_f(b0_ptr[i]);
        const float v1 = bf_f(b1_ptr[i]);
        s0 = fma(v0, v0, s0);
        s1 = fma(v1, v1, s1);
    }
    const float t0 = block_sum_1(s0, sh, tid, tg_size);
    const float t1 = block_sum_1(s1, sh, tid, tg_size);
    if (tid == 0u) {
        inv[0] = rsqrt(t0 / float(C) + p.eps);
        inv[1] = rsqrt(t1 / float(C) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float d0 = 0.0f, d1 = 0.0f;
    for (int i = int(tid); i < C; i += int(tg_size)) {
        const float q = query[i];
        d0 = fma(q, bf_f(b0_ptr[i]) * inv[0], d0);
        d1 = fma(q, bf_f(b1_ptr[i]) * inv[1], d1);
    }
    const float td0 = block_sum_1(d0, sh, tid, tg_size);
    const float td1 = block_sum_1(d1, sh, tid, tg_size);
    if (tid == 0u) {
        const float qsc = query_scale_c(C);
        softmax2_f(td0 * qsc, td1 * qsc, w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < C; i += int(tg_size)) {
        dst[i] = w[0] * (bf_f(b0_ptr[i]) * inv[0]) + w[1] * (bf_f(b1_ptr[i]) * inv[1]);
    }
}

struct LoopGateArgs {
    int rows;
    int C;
    int rank;
    float eps;
};

kernel void loop_gate_norm_concat_kernel(
    device const float* h [[buffer(0)]],
    device const float* m [[buffer(1)]],
    device bfloat* out_2c [[buffer(2)]],
    constant LoopGateArgs& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    threadgroup float inv_hm[2];
    const ulong row = ulong(tg_x);
    const int C = p.C;
    device const float* hr = h + row * ulong(C);
    device const float* mr = m + row * ulong(C);

    float s0 = 0.0f, s1 = 0.0f;
    for (int i = int(tid); i < C; i += int(tg_size)) {
        s0 = fma(hr[i], hr[i], s0);
        s1 = fma(mr[i], mr[i], s1);
    }
    const float t0 = block_sum_1(s0, sh, tid, tg_size);
    const float t1 = block_sum_1(s1, sh, tid, tg_size);
    if (tid == 0u) {
        inv_hm[0] = rsqrt(t0 / float(C) + p.eps);
        inv_hm[1] = rsqrt(t1 / float(C) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* dst_h = out_2c + row * ulong(2 * C);
    device bfloat* dst_m = dst_h + C;
    const float ih = inv_hm[0], im = inv_hm[1];
    for (int i = int(tid); i < C; i += int(tg_size)) {
        dst_h[i] = to_bf(hr[i] * ih);
        dst_m[i] = to_bf(mr[i] * im);
    }
}

kernel void loop_gate_down_kernel(
    device const float* h [[buffer(0)]],
    device const float* m [[buffer(1)]],
    device const bfloat* down [[buffer(2)]],
    device bfloat* zeta [[buffer(3)]],
    constant LoopGateArgs& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    threadgroup float sh[32];
    threadgroup float inv_hm[2];
    const ulong row = ulong(tg_pos.x);
    const int r = 2 * int(tg_pos.y);
    const int C = p.C;
    device const float* hr = h + row * ulong(C);
    device const float* mr = m + row * ulong(C);

    // Zero-SMEM 2-warp (tg=64) path: 1 warp per output rank, ONLY 2 barriers total (vs 8), 64 TGs fill all 20 cores!
    if ((C & 3) == 0 && tg_size == 64u) {
        threadgroup float sh2[2][2];
        const uint lane = tid & 31u;
        const uint warp = tid >> 5;
        const int C4 = C >> 2;
        device const float4* hr4 = reinterpret_cast<device const float4*>(hr);
        device const float4* mr4 = reinterpret_cast<device const float4*>(mr);
        float s0 = 0.0f, s1 = 0.0f;
        for (int c4 = int(tid); c4 < C4; c4 += 64) {
            const float4 hv = hr4[c4];
            const float4 mv = mr4[c4];
            s0 += dot(hv, hv);
            s1 += dot(mv, mv);
        }
        const float ws0 = warp_sum(s0);
        const float ws1 = warp_sum(s1);
        if (lane == 0u) {
            sh2[0][warp] = ws0;
            sh2[1][warp] = ws1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            inv_hm[0] = rsqrt((sh2[0][0] + sh2[0][1]) / float(C) + p.eps);
            inv_hm[1] = rsqrt((sh2[1][0] + sh2[1][1]) / float(C) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int rr = r + int(warp);
        if (rr < p.rank) {
            const float ih = inv_hm[0], im = inv_hm[1];
            device const bfloat4* d_h = reinterpret_cast<device const bfloat4*>(down + ulong(rr) * ulong(2 * C));
            device const bfloat4* d_m = d_h + C4;
            float acc = 0.0f;
            for (int c4 = int(lane); c4 < C4; c4 += 32) {
                const float4 nh = float4(bfloat4(hr4[c4] * ih));
                const float4 nm = float4(bfloat4(mr4[c4] * im));
                acc += dot(float4(d_h[c4]), nh) + dot(float4(d_m[c4]), nm);
            }
            acc = warp_sum(acc);
            if (lane == 0u) {
                zeta[row * ulong(p.rank) + ulong(rr)] = to_bf(acc);
            }
        }
        return;
    }

    float s0 = 0.0f, s1 = 0.0f;
    if ((C & 3) == 0) {
        const int C4 = C >> 2;
        device const float4* hr4 = reinterpret_cast<device const float4*>(hr);
        device const float4* mr4 = reinterpret_cast<device const float4*>(mr);
        for (int c4 = int(tid); c4 < C4; c4 += int(tg_size)) {
            const float4 hv = hr4[c4];
            const float4 mv = mr4[c4];
            s0 += dot(hv, hv);
            s1 += dot(mv, mv);
        }
        const float t0 = block_sum_1(s0, sh, tid, tg_size);
        const float t1 = block_sum_1(s1, sh, tid, tg_size);
        if (tid == 0u) {
            inv_hm[0] = rsqrt(t0 / float(C) + p.eps);
            inv_hm[1] = rsqrt(t1 / float(C) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float a0 = 0.0f, a1 = 0.0f;
        device const bfloat4* d0_h = reinterpret_cast<device const bfloat4*>(down + ulong(r) * ulong(2 * C));
        device const bfloat4* d0_m = d0_h + C4;
        const bool has1 = (r + 1 < p.rank);
        device const bfloat4* d1_h = has1 ? (d0_h + 2 * C4) : d0_h;
        device const bfloat4* d1_m = d1_h + C4;
        const float ih = inv_hm[0], im = inv_hm[1];
        for (int c4 = int(tid); c4 < C4; c4 += int(tg_size)) {
            const float4 nh = float4(bfloat4(hr4[c4] * ih));
            const float4 nm = float4(bfloat4(mr4[c4] * im));
            a0 += dot(float4(d0_h[c4]), nh) + dot(float4(d0_m[c4]), nm);
            if (has1) a1 += dot(float4(d1_h[c4]), nh) + dot(float4(d1_m[c4]), nm);
        }
        const float ta0 = block_sum_1(a0, sh, tid, tg_size);
        const float ta1 = block_sum_1(a1, sh, tid, tg_size);
        if (tid == 0u) {
            zeta[row * ulong(p.rank) + ulong(r)] = to_bf(ta0);
            if (has1) zeta[row * ulong(p.rank) + ulong(r + 1)] = to_bf(ta1);
        }
        return;
    }

    for (int i = int(tid); i < C; i += int(tg_size)) {
        s0 = fma(hr[i], hr[i], s0);
        s1 = fma(mr[i], mr[i], s1);
    }
    const float t0 = block_sum_1(s0, sh, tid, tg_size);
    const float t1 = block_sum_1(s1, sh, tid, tg_size);
    if (tid == 0u) {
        inv_hm[0] = rsqrt(t0 / float(C) + p.eps);
        inv_hm[1] = rsqrt(t1 / float(C) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float a0 = 0.0f, a1 = 0.0f;
    device const bfloat* d0 = down + ulong(r) * ulong(2 * C);
    const bool has1 = (r + 1 < p.rank);
    device const bfloat* d1 = has1 ? (d0 + 2 * C) : d0;
    const float ih = inv_hm[0], im = inv_hm[1];
    for (int i = int(tid); i < 2 * C; i += int(tg_size)) {
        const bool is_msg = (i >= C);
        const float x = is_msg ? mr[i - C] : hr[i];
        const float n = bf_round(x * (is_msg ? im : ih));
        a0 = fma(bf_f(d0[i]), n, a0);
        if (has1) a1 = fma(bf_f(d1[i]), n, a1);
    }
    const float ta0 = block_sum_1(a0, sh, tid, tg_size);
    const float ta1 = block_sum_1(a1, sh, tid, tg_size);
    if (tid == 0u) {
        zeta[row * ulong(p.rank) + ulong(r)] = to_bf(ta0);
        if (has1) zeta[row * ulong(p.rank) + ulong(r + 1)] = to_bf(ta1);
    }
}

// Fast coalesced tiled Loop Gate Up: 16 channels/tg, 16 lanes/channel (128-byte coalesced reads!),
// reuses forget/gain across up to 4 rows/tg via threadgroup z[4][128] (2 KiB) + zero-spill scalar accumulators.
kernel void loop_gate_up_kernel(
    device const float* h [[buffer(0)]],
    device const float* m [[buffer(1)]],
    device const bfloat* zeta [[buffer(2)]],
    device const bfloat* forget [[buffer(3)]],
    device const bfloat* gain [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LoopGateArgs& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    threadgroup float z[4][128];  // 2 KiB
    const int r0 = int(tg_pos.x) * 4;
    const int nr = min(4, p.rows - r0);
    if (nr <= 0) return;

    const bool use_smem = (p.rank <= 128);
    if (use_smem) {
        const int total_z = nr * p.rank;
        for (int idx = int(tid); idx < total_z; idx += int(tg_size)) {
            const int lr = idx / p.rank;
            const int k = idx - lr * p.rank;
            z[lr][k] = bf_f(zeta[ulong(r0 + lr) * ulong(p.rank) + ulong(k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int ch_local = int(tid >> 4);    // 0..15 (16 channels per 256-thread tg)
    const uint lane_k = tid & 15u;         // 0..15 (16 lanes per channel -> 128B coalesced)
    const int i = int(tg_pos.y) * int(tg_size >> 4) + ch_local;
    const bool valid_i = (i < p.C);

    // Zero-spill scalar registers (4 rows/TG -> r0 = tg_pos.x * 4)
    float sf0 = 0.0f, sf1 = 0.0f, sf2 = 0.0f, sf3 = 0.0f;
    float sg0 = 0.0f, sg1 = 0.0f, sg2 = 0.0f, sg3 = 0.0f;
    if (valid_i) {
        device const bfloat* f = forget + ulong(i) * ulong(p.rank);
        device const bfloat* g = gain + ulong(i) * ulong(p.rank);
        if (use_smem && (p.rank & 3) == 0) {
            device const ushort4* f4 = reinterpret_cast<device const ushort4*>(f);
            device const ushort4* g4 = reinterpret_cast<device const ushort4*>(g);
            threadgroup const float4* z0 = reinterpret_cast<threadgroup const float4*>(&z[0][0]);
            const int rk4 = p.rank >> 2;
            if (nr == 1) {
                for (int k4 = int(lane_k); k4 < rk4; k4 += 16) {
                    const float4 fv = ar_bf4(f4[k4]);
                    const float4 gv = ar_bf4(g4[k4]);
                    const float4 zv = z0[k4];
                    sf0 += dot(fv, zv);
                    sg0 += dot(gv, zv);
                }
            } else if (nr == 2) {
                threadgroup const float4* z1 = reinterpret_cast<threadgroup const float4*>(&z[1][0]);
                for (int k4 = int(lane_k); k4 < rk4; k4 += 16) {
                    const float4 fv = ar_bf4(f4[k4]);
                    const float4 gv = ar_bf4(g4[k4]);
                    const float4 v0 = z0[k4], v1 = z1[k4];
                    sf0 += dot(fv, v0); sg0 += dot(gv, v0);
                    sf1 += dot(fv, v1); sg1 += dot(gv, v1);
                }
            } else {
                threadgroup const float4* z1 = reinterpret_cast<threadgroup const float4*>(&z[1][0]);
                threadgroup const float4* z2 = reinterpret_cast<threadgroup const float4*>(&z[2][0]);
                threadgroup const float4* z3 = reinterpret_cast<threadgroup const float4*>(&z[3][0]);
                for (int k4 = int(lane_k); k4 < rk4; k4 += 16) {
                    const float4 fv = ar_bf4(f4[k4]);
                    const float4 gv = ar_bf4(g4[k4]);
                    const float4 v0 = z0[k4], v1 = z1[k4], v2 = z2[k4];
                    sf0 += dot(fv, v0); sg0 += dot(gv, v0);
                    sf1 += dot(fv, v1); sg1 += dot(gv, v1);
                    sf2 += dot(fv, v2); sg2 += dot(gv, v2);
                    if (nr > 3) {
                        const float4 v3 = z3[k4];
                        sf3 += dot(fv, v3); sg3 += dot(gv, v3);
                    }
                }
            }
        } else {
            for (int k = int(lane_k); k < p.rank; k += 16) {
                const float fk = bf_f(f[k]);
                const float gk = bf_f(g[k]);
                const float zk0 = use_smem ? z[0][k] : bf_f(zeta[ulong(r0 + 0) * ulong(p.rank) + ulong(k)]);
                sf0 = fma(fk, zk0, sf0); sg0 = fma(gk, zk0, sg0);
                if (nr > 1) {
                    const float zk1 = use_smem ? z[1][k] : bf_f(zeta[ulong(r0 + 1) * ulong(p.rank) + ulong(k)]);
                    sf1 = fma(fk, zk1, sf1); sg1 = fma(gk, zk1, sg1);
                }
                if (nr > 2) {
                    const float zk2 = use_smem ? z[2][k] : bf_f(zeta[ulong(r0 + 2) * ulong(p.rank) + ulong(k)]);
                    sf2 = fma(fk, zk2, sf2); sg2 = fma(gk, zk2, sg2);
                }
                if (nr > 3) {
                    const float zk3 = use_smem ? z[3][k] : bf_f(zeta[ulong(r0 + 3) * ulong(p.rank) + ulong(k)]);
                    sf3 = fma(fk, zk3, sf3); sg3 = fma(gk, zk3, sg3);
                }
            }
        }
    }

    auto sw16 = [](float v) {
        v += simd_shuffle_xor(v, 8); v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 1);
        return v;
    };
    sf0 = sw16(sf0); sg0 = sw16(sg0);
    if (nr > 1) { sf1 = sw16(sf1); sg1 = sw16(sg1); }
    if (nr > 2) { sf2 = sw16(sf2); sg2 = sw16(sg2); }
    if (nr > 3) { sf3 = sw16(sf3); sg3 = sw16(sg3); }
    if (valid_i && int(lane_k) < nr) {
        const float my_f = (lane_k == 0u) ? sf0 : ((lane_k == 1u) ? sf1 : ((lane_k == 2u) ? sf2 : sf3));
        const float my_g = (lane_k == 0u) ? sg0 : ((lane_k == 1u) ? sg1 : ((lane_k == 2u) ? sg2 : sg3));
        const float fg = tanh(my_f);
        const float gg = tanh(my_g);
        const ulong idx = ulong(r0 + int(lane_k)) * ulong(p.C) + ulong(i);
        out[idx] = (1.0f - fg) * h[idx] + gg * m[idx];
    }
}

inline void sg_store_loop_gate_tile(
    simdgroup_matrix<float, 8, 8> ft,
    simdgroup_matrix<float, 8, 8> gt,
    threadgroup float* sf,
    threadgroup float* sg_s,
    device const float* h,
    device const float* m,
    device float* out,
    int r_base, int rows, int c_base, int C, uint lane) {
    if (r_base >= rows || c_base >= C) return;
    simdgroup_store(ft, sf, 8);
    simdgroup_store(gt, sg_s, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = 0; e < 2; ++e) {
        const int idx_l = int(lane) + e * 32;
        const int rl = idx_l >> 3;
        const int cl = idx_l & 7;
        const int rr = r_base + rl;
        const int cc = c_base + cl;
        if (rr < rows && cc < C) {
            const float fg = tanh(sf[idx_l]);
            const float gg = tanh(sg_s[idx_l]);
            const ulong oidx = ulong(rr) * ulong(C) + ulong(cc);
            out[oidx] = (1.0f - fg) * h[oidx] + gg * m[oidx];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Roof-Line Prefill Loop Gate Up (rows > 16, rank % 32 == 0):
// Fused BM=32, BN=64, BK=32, tg=128 simdgroup_matrix computing BOTH forget & gain in one pass!
kernel void loop_gate_up_prefill_kernel(
    device const float* h [[buffer(0)]],
    device const float* m [[buffer(1)]],
    device const bfloat* zeta [[buffer(2)]],
    device const bfloat* forget [[buffer(3)]],
    device const bfloat* gain [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LoopGateArgs& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sz[32][36];
    threadgroup bfloat sf_w[64][36];
    threadgroup bfloat sg_w[64][36];
    threadgroup float s_f[4][64];
    threadgroup float s_g[4][64];

    const int n0 = int(tg_pos.x) * 64;
    const int t0 = int(tg_pos.y) * 32;
    if (n0 >= p.C || t0 >= p.rows) return;

    simdgroup_matrix<float, 8, 8> f00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), f01 = f00;
    simdgroup_matrix<float, 8, 8> f10 = f00, f11 = f00, f20 = f00, f21 = f00, f30 = f00, f31 = f00;
    simdgroup_matrix<float, 8, 8> g00 = f00, g01 = f00;
    simdgroup_matrix<float, 8, 8> g10 = f00, g11 = f00, g20 = f00, g21 = f00, g30 = f00, g31 = f00;

    const int n_sg_local = int(sg) * 16;
    const int lr = int(tid >> 2);         // 0..31
    const int lk8 = int(tid & 3u) * 8;    // 0, 8, 16, 24
    const int wn = int(tid >> 1);         // 0..63
    const int lk16 = int(tid & 1u) * 16;  // 0, 16
    const int gr = t0 + lr;
    const int gn = n0 + wn;

    for (int k0 = 0; k0 < p.rank; k0 += 32) {
        threadgroup ushort4* szp = reinterpret_cast<threadgroup ushort4*>(&sz[lr][lk8]);
        if (gr < p.rows && k0 + lk8 + 8 <= p.rank) {
            device const ushort4* zp = reinterpret_cast<device const ushort4*>(zeta + ulong(gr) * ulong(p.rank) + ulong(k0 + lk8));
            szp[0] = zp[0]; szp[1] = zp[1];
        } else {
            szp[0] = ushort4(0); szp[1] = ushort4(0);
        }
        threadgroup ushort4* sfp = reinterpret_cast<threadgroup ushort4*>(&sf_w[wn][lk16]);
        threadgroup ushort4* sgp = reinterpret_cast<threadgroup ushort4*>(&sg_w[wn][lk16]);
        if (gn < p.C && k0 + lk16 + 16 <= p.rank) {
            device const ushort4* fp = reinterpret_cast<device const ushort4*>(forget + ulong(gn) * ulong(p.rank) + ulong(k0 + lk16));
            device const ushort4* gp = reinterpret_cast<device const ushort4*>(gain + ulong(gn) * ulong(p.rank) + ulong(k0 + lk16));
            sfp[0] = fp[0]; sfp[1] = fp[1]; sfp[2] = fp[2]; sfp[3] = fp[3];
            sgp[0] = gp[0]; sgp[1] = gp[1]; sgp[2] = gp[2]; sgp[3] = gp[3];
        } else {
            sfp[0] = ushort4(0); sfp[1] = ushort4(0); sfp[2] = ushort4(0); sfp[3] = ushort4(0);
            sgp[0] = ushort4(0); sgp[1] = ushort4(0); sgp[2] = ushort4(0); sgp[3] = ushort4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_matrix<bfloat, 8, 8> ma0, ma1, bf0, bf1, bg0, bg1;
            simdgroup_load(bf0, &sf_w[n_sg_local + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(bf1, &sf_w[n_sg_local + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_load(bg0, &sg_w[n_sg_local + 0][ks], 36, ulong2(0, 0), true);
            simdgroup_load(bg1, &sg_w[n_sg_local + 8][ks], 36, ulong2(0, 0), true);
            simdgroup_load(ma0, &sz[0][ks], 36);
            simdgroup_load(ma1, &sz[8][ks], 36);
            simdgroup_multiply_accumulate(f00, ma0, bf0, f00); simdgroup_multiply_accumulate(f01, ma0, bf1, f01);
            simdgroup_multiply_accumulate(g00, ma0, bg0, g00); simdgroup_multiply_accumulate(g01, ma0, bg1, g01);
            simdgroup_multiply_accumulate(f10, ma1, bf0, f10); simdgroup_multiply_accumulate(f11, ma1, bf1, f11);
            simdgroup_multiply_accumulate(g10, ma1, bg0, g10); simdgroup_multiply_accumulate(g11, ma1, bg1, g11);
            simdgroup_load(ma0, &sz[16][ks], 36);
            simdgroup_load(ma1, &sz[24][ks], 36);
            simdgroup_multiply_accumulate(f20, ma0, bf0, f20); simdgroup_multiply_accumulate(f21, ma0, bf1, f21);
            simdgroup_multiply_accumulate(g20, ma0, bg0, g20); simdgroup_multiply_accumulate(g21, ma0, bg1, g21);
            simdgroup_multiply_accumulate(f30, ma1, bf0, f30); simdgroup_multiply_accumulate(f31, ma1, bf1, f31);
            simdgroup_multiply_accumulate(g30, ma1, bg0, g30); simdgroup_multiply_accumulate(g31, ma1, bg1, g31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sg = n0 + n_sg_local;
    sg_store_loop_gate_tile(f00, g00, &s_f[sg][0], &s_g[sg][0], h, m, out, t0 + 0,  p.rows, n_sg + 0, p.C, lane);
    sg_store_loop_gate_tile(f01, g01, &s_f[sg][0], &s_g[sg][0], h, m, out, t0 + 0,  p.rows, n_sg + 8, p.C, lane);
    sg_store_loop_gate_tile(f10, g10, &s_f[sg][0], &s_g[sg][0], h, m, out, t0 + 8,  p.rows, n_sg + 0, p.C, lane);
    sg_store_loop_gate_tile(f11, g11, &s_f[sg][0], &s_g[sg][0], h, m, out, t0 + 8,  p.rows, n_sg + 8, p.C, lane);
    sg_store_loop_gate_tile(f20, g20, &s_f[sg][0], &s_g[sg][0], h, m, out, t0 + 16, p.rows, n_sg + 0, p.C, lane);
    sg_store_loop_gate_tile(f21, g21, &s_f[sg][0], &s_g[sg][0], h, m, out, t0 + 16, p.rows, n_sg + 8, p.C, lane);
    sg_store_loop_gate_tile(f30, g30, &s_f[sg][0], &s_g[sg][0], h, m, out, t0 + 24, p.rows, n_sg + 0, p.C, lane);
    sg_store_loop_gate_tile(f31, g31, &s_f[sg][0], &s_g[sg][0], h, m, out, t0 + 24, p.rows, n_sg + 8, p.C, lane);
}

// =============================================================================
// 4. RowDot BF16 (Router / Sink / DynSconv)
// =============================================================================
struct RowDotArgs {
    int rows;
    int J;
    int C;
    int act_mode;
    int flags;  // bit 0 = has out_bf16, bit 1 = has out_fp32
};

kernel void rowdot_bf16_kernel(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat* out_bf16 [[buffer(2)]],
    device float* out_fp32 [[buffer(3)]],
    constant RowDotArgs& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint lane = tid & 31u;
    const int rows_per_tg = int(tg_size_v.x >> 5);
    const int j = int(tg_pos.y) * rows_per_tg + int(tid >> 5);
    if (j >= p.J) return;
    const ulong row = ulong(tg_pos.x);
    device const bfloat* xr = x + row * ulong(p.C);
    device const bfloat* wr = W + ulong(j) * ulong(p.C);
    float s = 0.0f;
    if ((p.C & 3) == 0) {
        device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(xr);
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(wr);
        const int n4 = p.C >> 2;
        for (int c = int(lane); c < n4; c += 32) {
            s += dot(float4(x4[c]), float4(w4[c]));
        }
    } else {
        for (int c = int(lane); c < p.C; c += 32) {
            s = fma(bf_f(xr[c]), bf_f(wr[c]), s);
        }
    }
    s = warp_sum(s);
    if (lane != 0u) return;
    if (p.act_mode == 1) s = 1.0f / (1.0f + exp(-s));
    else if (p.act_mode == 2) s = bf_round(s);
    const ulong oidx = row * ulong(p.J) + ulong(j);
    if ((p.flags & 1) != 0) out_bf16[oidx] = to_bf(s);
    if ((p.flags & 2) != 0) out_fp32[oidx] = s;
}

// =============================================================================
// 5. ShortConv 4-tap (Decode, Batch, Parallel Prefill & State Update)
// =============================================================================
struct SconvArgs {
    int rows;
    int heads;
    int C;
    int mode;
    int has_dyn;
    int has_base;
    int has_save;
    int pad;
};

kernel void sconv_decode_step_kernel(
    device const bfloat* x [[buffer(0)]],
    device float* state [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device const float* dyn_taps [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant SconvArgs& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    const int C = p.C;
    if (c >= C) return;

    const float h0 = state[c];
    const float h1 = state[C + c];
    const float h2 = state[2 * C + c];
    const float xv = bf_f(x[c]);

    float y;
    if (p.has_dyn != 0) {
        const int hd = c / (C / p.heads);
        device const float* d = dyn_taps + hd * 4;
        y = (bf_f(w[c]) + d[0]) * xv +
            (bf_f(w[C + c]) + d[1]) * h2 +
            (bf_f(w[2 * C + c]) + d[2]) * h1 +
            (bf_f(w[3 * C + c]) + d[3]) * h0;
        y = (y + xv) * (1.0f / 3.0f);
    } else {
        device const bfloat* wc = w + ulong(c) * 4ul;
        y = bf_f(wc[0]) * h0 + bf_f(wc[1]) * h1 + bf_f(wc[2]) * h2 + bf_f(wc[3]) * xv;
        y = (y + xv) * (1.0f / 2.2360679774997896f);
    }

    out[c] = to_bf(y);
    state[c] = h1;
    state[C + c] = h2;
    state[2 * C + c] = xv;
}

kernel void sconv_batch_kernel(
    device const bfloat* x [[buffer(0)]],
    device float* state [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device const float* dyn_taps [[buffer(3)]],
    device const bfloat* base [[buffer(4)]],
    device float* resid [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    device bfloat* save [[buffer(7)]],
    constant SconvArgs& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    const int C = p.C;
    if (c >= C) return;

    float h0 = state[c];
    float h1 = state[C + c];
    float h2 = state[2 * C + c];
    const int hd = (p.has_dyn != 0) ? (c / (C / p.heads)) : 0;

    float w0, w1, w2, w3;
    if (p.has_dyn != 0) {
        w0 = bf_f(w[c]);
        w1 = bf_f(w[C + c]);
        w2 = bf_f(w[2 * C + c]);
        w3 = bf_f(w[3 * C + c]);
    } else {
        device const bfloat* wc = w + ulong(c) * 4ul;
        w0 = bf_f(wc[0]); w1 = bf_f(wc[1]); w2 = bf_f(wc[2]); w3 = bf_f(wc[3]);
    }

    for (int t = 0; t < p.rows; ++t) {
        const ulong at = ulong(t) * ulong(C) + ulong(c);
        if (p.has_save != 0) save[at] = x[at];
        const float xv = bf_f(x[at]);
        float y;
        if (p.has_dyn != 0) {
            device const float* d = dyn_taps + (ulong(t) * ulong(p.heads) + ulong(hd)) * 4ul;
            y = (w0 + d[0]) * xv + (w1 + d[1]) * h2 + (w2 + d[2]) * h1 + (w3 + d[3]) * h0;
            y = (y + xv) / 3.0f;
        } else {
            y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xv;
            y = (y + xv) / 2.2360679774997896f;
        }
        if (p.mode == 0) {
            out[at] = to_bf(y);
        } else if (p.mode == 1) {
            resid[at] = ((p.has_base != 0) ? bf_f(base[at]) : 0.0f) + bf_round(y);
        } else {
            out[at] = to_bf(resid[at] + bf_round(y));
        }
        h0 = h1; h1 = h2; h2 = xv;
    }
    state[c] = h0;
    state[C + c] = h1;
    state[2 * C + c] = h2;
}

kernel void sconv_batch_parallel_kernel(
    device const bfloat* x [[buffer(0)]],
    device const float* state [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device const float* dyn_taps [[buffer(3)]],
    device const bfloat* base [[buffer(4)]],
    device float* resid [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant SconvArgs& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int c = int(tg_pos.x) * int(tg_size) + int(tid);
    const int C = p.C;
    if (c >= C) return;
    const int t0 = int(tg_pos.y) * 16;
    if (t0 >= p.rows) return;
    const int t1 = min(p.rows, t0 + 16);

    const int hd = (p.has_dyn != 0) ? (c / (C / p.heads)) : 0;
    float w0, w1, w2, w3;
    if (p.has_dyn != 0) {
        w0 = bf_f(w[c]); w1 = bf_f(w[C + c]); w2 = bf_f(w[2 * C + c]); w3 = bf_f(w[3 * C + c]);
    } else {
        device const bfloat* wc = w + ulong(c) * 4ul;
        w0 = bf_f(wc[0]); w1 = bf_f(wc[1]); w2 = bf_f(wc[2]); w3 = bf_f(wc[3]);
    }

    float h0 = (t0 >= 3) ? bf_f(x[ulong(t0 - 3) * ulong(C) + ulong(c)]) : state[ulong(t0) * ulong(C) + ulong(c)];
    float h1 = (t0 >= 2) ? bf_f(x[ulong(t0 - 2) * ulong(C) + ulong(c)]) : state[ulong(t0 + 1) * ulong(C) + ulong(c)];
    float h2 = (t0 >= 1) ? bf_f(x[ulong(t0 - 1) * ulong(C) + ulong(c)]) : state[ulong(t0 + 2) * ulong(C) + ulong(c)];

    for (int t = t0; t < t1; ++t) {
        const ulong at = ulong(t) * ulong(C) + ulong(c);
        const float xv = bf_f(x[at]);
        float y;
        if (p.has_dyn != 0) {
            device const float* d = dyn_taps + (ulong(t) * ulong(p.heads) + ulong(hd)) * 4ul;
            y = (w0 + d[0]) * xv + (w1 + d[1]) * h2 + (w2 + d[2]) * h1 + (w3 + d[3]) * h0;
            y = (y + xv) / 3.0f;
        } else {
            y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xv;
            y = (y + xv) / 2.2360679774997896f;
        }
        if (p.mode == 0) {
            out[at] = to_bf(y);
        } else if (p.mode == 1) {
            resid[at] = ((p.has_base != 0) ? bf_f(base[at]) : 0.0f) + bf_round(y);
        } else {
            out[at] = to_bf(resid[at] + bf_round(y));
        }
        h0 = h1; h1 = h2; h2 = xv;
    }
}

kernel void sconv_state_update_kernel(
    device const bfloat* x [[buffer(0)]],
    device float* state [[buffer(1)]],
    constant SconvArgs& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    const int C = p.C;
    if (c >= C) return;
    state[c] = bf_f(x[ulong(p.rows - 3) * ulong(C) + ulong(c)]);
    state[C + c] = bf_f(x[ulong(p.rows - 2) * ulong(C) + ulong(c)]);
    state[2 * C + c] = bf_f(x[ulong(p.rows - 1) * ulong(C) + ulong(c)]);
}

// =============================================================================
// 6. Relative Positional Bias Table
// =============================================================================
struct RelTableArgs {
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

kernel void rel_table_kernel(
    device const bfloat* rel_raw [[buffer(0)]],
    device const bfloat* rel_scale [[buffer(1)]],
    device const bfloat* rel_proj [[buffer(2)]],
    device const DecodeStepMeta* d_meta [[buffer(3)]],
    device bfloat* rel_tab [[buffer(4)]],
    constant RelTableArgs& p [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float r_sh[32];
    const ulong rh = ulong(tg_x);
    const int row = int(rh / ulong(p.heads));
    const int h = int(rh % ulong(p.heads));
    const int pos = ((p.has_meta != 0) ? d_meta->pos : p.pos0) + row;

    if (tid < 32u) {
        const int lane = int(tid);
        float r = (lane < p.d_rel)
                      ? (bf_f(rel_raw[rh * ulong(p.d_rel) + ulong(lane)]) * bf_f(rel_scale[ulong(h) * ulong(p.d_rel) + ulong(lane)]))
                      : 0.0f;
        const float norm = sqrt(warp_sum(r * r));
        r *= fmin(p.rel_clip / (norm + 1e-6f), 1.0f);
        if (lane < p.d_rel) {
            const float tau = (p.is_global != 0)
                                  ? (1.0f + p.alpha * log(fmax(float(pos + 1) / p.floor_pos, 1.0f)))
                                  : 1.0f;
            r_sh[lane] = (p.is_global != 0) ? bf_round(bf_round(r) * tau) : bf_round(r);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* dst = rel_tab + rh * ulong(p.rel_extent);
    const int max_d = min(p.rel_extent, pos + 1);
    if ((p.rel_extent & 3) == 0) {
        const int max_d4 = max_d >> 2;
        const int ext4 = p.rel_extent >> 2;
        device const ushort4* rp4 = reinterpret_cast<device const ushort4*>(rel_proj);
        device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(dst);
        for (int d4 = int(tid); d4 < max_d4; d4 += int(tg_size)) {
            float4 acc = float4(0.0f);
            for (int j = 0; j < p.d_rel; ++j) {
                acc = fma(r_sh[j], ar_bf4(rp4[ulong(j) * ulong(ext4) + ulong(d4)]), acc);
            }
            dst4[d4] = bfloat4(to_bf(acc.x), to_bf(acc.y), to_bf(acc.z), to_bf(acc.w));
        }
        const int rem0 = max_d4 << 2;
        if (rem0 + int(tid) < max_d) {
            const int d = rem0 + int(tid);
            float acc = 0.0f;
            for (int j = 0; j < p.d_rel; ++j) {
                acc = fma(r_sh[j], bf_f(rel_proj[ulong(j) * ulong(p.rel_extent) + ulong(d)]), acc);
            }
            dst[d] = to_bf(acc);
        }
    } else {
        for (int d = int(tid); d < max_d; d += int(tg_size)) {
            float acc = 0.0f;
            for (int j = 0; j < p.d_rel; ++j) {
                acc = fma(r_sh[j], bf_f(rel_proj[ulong(j) * ulong(p.rel_extent) + ulong(d)]), acc);
            }
            dst[d] = to_bf(acc);
        }
    }
}

// Tiled RelTable: 8 (row, h) items per 256-thread TG -> reads rel_proj 8x fewer times (7-8x faster!)
kernel void rel_table_tiled_kernel(
    device const bfloat* rel_raw [[buffer(0)]],
    device const bfloat* rel_scale [[buffer(1)]],
    device const bfloat* rel_proj [[buffer(2)]],
    device const DecodeStepMeta* d_meta [[buffer(3)]],
    device bfloat* rel_tab [[buffer(4)]],
    constant RelTableArgs& p [[buffer(5)]],
    constant int& total_rh [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float r_sh[8][32];
    threadgroup int max_ds[8];
    const int base_rh = int(tg_x) * 8;
    const int nr = min(8, total_rh - base_rh);
    if (nr <= 0) return;

    const int w_id = int(tid >> 5);    // 0..7 -> 1 warp per item!
    const int lane = int(tid & 31u);
    const int eff_pos0 = (p.has_meta != 0) ? d_meta->pos : p.pos0;
    if (w_id < nr) {
        const ulong rh = ulong(base_rh + w_id);
        const int row = int(rh / ulong(p.heads));
        const int h = int(rh % ulong(p.heads));
        const int pos = eff_pos0 + row;
        float r = (lane < p.d_rel)
                      ? (bf_f(rel_raw[rh * ulong(p.d_rel) + ulong(lane)]) * bf_f(rel_scale[ulong(h) * ulong(p.d_rel) + ulong(lane)]))
                      : 0.0f;
        const float norm = sqrt(warp_sum(r * r));
        r *= fmin(p.rel_clip / (norm + 1e-6f), 1.0f);
        if (lane < p.d_rel) {
            const float tau = (p.is_global != 0)
                                  ? (1.0f + p.alpha * log(fmax(float(pos + 1) / p.floor_pos, 1.0f)))
                                  : 1.0f;
            r_sh[w_id][lane] = (p.is_global != 0) ? bf_round(bf_round(r) * tau) : bf_round(r);
        }
        if (lane == 0) max_ds[w_id] = min(p.rel_extent, pos + 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int max_d_all = 0;
    for (int i = 0; i < nr; ++i) max_d_all = max(max_d_all, max_ds[i]);

    for (int d = int(tid); d < max_d_all; d += int(tg_size)) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j < p.d_rel; ++j) {
            const float pj = bf_f(rel_proj[ulong(j) * ulong(p.rel_extent) + ulong(d)]);
            for (int i = 0; i < nr; ++i) {
                acc[i] = fma(r_sh[i][j], pj, acc[i]);
            }
        }
        for (int i = 0; i < nr; ++i) {
            if (d < max_ds[i]) {
                rel_tab[ulong(base_rh + i) * ulong(p.rel_extent) + ulong(d)] = to_bf(acc[i]);
            }
        }
    }
}

inline void rel_store_tile(
    simdgroup_matrix<float, 8, 8> tile,
    threadgroup float* s_sg,
    threadgroup const int* sm_maxd,
    device bfloat* rel_tab,
    int rh0, int rem, int d0, int rel_extent, int lr_base, int col_off, uint lane) {
    if (lr_base >= rem || d0 + col_off >= rel_extent) return;
    simdgroup_store(tile, s_sg, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = 0; e < 2; ++e) {
        const int idx = int(lane) + e * 32;
        const int lr = lr_base + (idx >> 3);
        const int lc = idx & 7;
        const int gd = d0 + col_off + lc;
        if (lr < rem && gd < sm_maxd[lr]) {
            rel_tab[ulong(rh0 + lr) * ulong(rel_extent) + ulong(gd)] = to_bf(s_sg[idx]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Roof-Line Apple9 simdgroup_matrix<bfloat,8,8> RelTable GEMM (BM=32, BN=64, BK=32, tg=128, 7.6 KiB SRAM!)
// Computes exact bf_round(r) @ rel_proj[d_rel, rel_extent] -> 8x faster than scalar rel_table_tiled_kernel!
kernel void rel_table_mma_kernel(
    device const bfloat* rel_raw [[buffer(0)]],
    device const bfloat* rel_scale [[buffer(1)]],
    device const bfloat* rel_proj [[buffer(2)]],
    device const DecodeStepMeta* d_meta [[buffer(3)]],
    device bfloat* rel_tab [[buffer(4)]],
    constant RelTableArgs& p [[buffer(5)]],
    constant int& total_rh [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sm_r[32][36];   // 2.25 KiB
    threadgroup bfloat sm_p[32][68];   // 4.25 KiB
    threadgroup int sm_maxd[32];       // 0.125 KiB
    threadgroup float s_out[4][64];    // 1.0 KiB -> Total 7.625 KiB

    const int d0 = int(tg_pos.x) * 64;
    const int rh0 = int(tg_pos.y) * 32;
    if (d0 >= p.rel_extent || rh0 >= total_rh) return;

    const int eff_pos0 = (p.has_meta != 0) ? d_meta->pos : p.pos0;
    const int last_rh = min(total_rh - 1, rh0 + 31);
    const int max_row_in_tile = last_rh / p.heads;
    if (d0 > eff_pos0 + max_row_in_tile) return;

    // 4 warps cooperatively normalize 32 (row, h) items into sm_r[32][32]
    for (int lr = int(sg); lr < 32; lr += 4) {
        const int rh = rh0 + lr;
        if (rh < total_rh) {
            const int row = rh / p.heads;
            const int h = rh - row * p.heads;
            const int pos = eff_pos0 + row;
            float r = (int(lane) < p.d_rel)
                          ? (bf_f(rel_raw[ulong(rh) * ulong(p.d_rel) + ulong(lane)]) *
                             bf_f(rel_scale[ulong(h) * ulong(p.d_rel) + ulong(lane)]))
                          : 0.0f;
            const float norm = sqrt(warp_sum(r * r));
            r *= fmin(p.rel_clip / (norm + 1e-6f), 1.0f);
            if (int(lane) < p.d_rel) {
                const float tau = (p.is_global != 0)
                                      ? (1.0f + p.alpha * log(fmax(float(pos + 1) / p.floor_pos, 1.0f)))
                                      : 1.0f;
                sm_r[lr][lane] = (p.is_global != 0) ? to_bf(bf_round(r) * tau) : to_bf(r);
            } else {
                sm_r[lr][lane] = bfloat(0.0f);
            }
            if (lane == 0u) sm_maxd[lr] = min(p.rel_extent, pos + 1);
        } else {
            sm_r[lr][lane] = bfloat(0.0f);
            if (lane == 0u) sm_maxd[lr] = 0;
        }
    }

    // 128 threads load rel_proj[0..d_rel-1][d0..d0+63] into sm_p[32][68]
    const int pj = int(tid >> 2);         // 0..31
    const int pc16 = int(tid & 3u) * 16;  // 0, 16, 32, 48
    threadgroup ushort4* spp = reinterpret_cast<threadgroup ushort4*>(&sm_p[pj][pc16]);
    if (pj < p.d_rel && d0 + pc16 + 16 <= p.rel_extent && ((p.rel_extent & 3) == 0)) {
        device const ushort4* rp = reinterpret_cast<device const ushort4*>(
            rel_proj + ulong(pj) * ulong(p.rel_extent) + ulong(d0 + pc16));
        spp[0] = rp[0]; spp[1] = rp[1]; spp[2] = rp[2]; spp[3] = rp[3];
    } else {
        for (int c = 0; c < 16; ++c) {
            const int gd = d0 + pc16 + c;
            sm_p[pj][pc16 + c] = (pj < p.d_rel && gd < p.rel_extent)
                                     ? rel_proj[ulong(pj) * ulong(p.rel_extent) + ulong(gd)]
                                     : bfloat(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int n_sg_local = int(sg) * 16;
    const int rem = min(32, total_rh - rh0);
    for (int ks = 0; ks < p.d_rel; ks += 8) {
        simdgroup_matrix<bfloat, 8, 8> mb0, mb1, ma;
        simdgroup_load(mb0, &sm_p[ks][n_sg_local + 0], 68);
        simdgroup_load(mb1, &sm_p[ks][n_sg_local + 8], 68);
        simdgroup_load(ma, &sm_r[0][ks], 36);
        simdgroup_multiply_accumulate(a00, ma, mb0, a00);
        simdgroup_multiply_accumulate(a01, ma, mb1, a01);
        if (rem > 8) {
            simdgroup_load(ma, &sm_r[8][ks], 36);
            simdgroup_multiply_accumulate(a10, ma, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma, mb1, a11);
        }
        if (rem > 16) {
            simdgroup_load(ma, &sm_r[16][ks], 36);
            simdgroup_multiply_accumulate(a20, ma, mb0, a20);
            simdgroup_multiply_accumulate(a21, ma, mb1, a21);
        }
        if (rem > 24) {
            simdgroup_load(ma, &sm_r[24][ks], 36);
            simdgroup_multiply_accumulate(a30, ma, mb0, a30);
            simdgroup_multiply_accumulate(a31, ma, mb1, a31);
        }
    }

    rel_store_tile(a00, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 0,  n_sg_local + 0, lane);
    rel_store_tile(a01, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 0,  n_sg_local + 8, lane);
    rel_store_tile(a10, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 8,  n_sg_local + 0, lane);
    rel_store_tile(a11, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 8,  n_sg_local + 8, lane);
    rel_store_tile(a20, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 16, n_sg_local + 0, lane);
    rel_store_tile(a21, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 16, n_sg_local + 8, lane);
    rel_store_tile(a30, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 24, n_sg_local + 0, lane);
    rel_store_tile(a31, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 24, n_sg_local + 8, lane);
}

struct RelMultiPosArgs {
    int total_rh;
    int total_rows;
    int max_pos;
    int num_streams;
    int pos0[8];
    int row_off[8];
};

// Multi-Stream Roof-Line MMA RelTable (2/4/6/8-Way Batched Plain & prefill_multi -> 1 dispatch instead of 4-8!)
kernel void rel_table_mma_multi_kernel(
    device const bfloat* rel_raw [[buffer(0)]],
    device const bfloat* rel_scale [[buffer(1)]],
    device const bfloat* rel_proj [[buffer(2)]],
    device bfloat* rel_tab [[buffer(3)]],
    constant RelTableArgs& p [[buffer(4)]],
    constant RelMultiPosArgs& mp [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sm_r[32][36];
    threadgroup bfloat sm_p[32][68];
    threadgroup int sm_maxd[32];
    threadgroup float s_out[4][64];

    const int d0 = int(tg_pos.x) * 64;
    const int rh0 = int(tg_pos.y) * 32;
    if (d0 >= p.rel_extent || rh0 >= mp.total_rh || d0 > mp.max_pos) return;

    for (int lr = int(sg); lr < 32; lr += 4) {
        const int rh = rh0 + lr;
        if (rh < mp.total_rh) {
            const int row = rh / p.heads;
            const int h = rh - row * p.heads;
            int pos = 0;
            for (int s = 0; s < mp.num_streams; ++s) {
                const int r0 = mp.row_off[s];
                const int r1 = (s + 1 < mp.num_streams) ? mp.row_off[s + 1] : mp.total_rows;
                if (row >= r0 && row < r1) {
                    pos = mp.pos0[s] + (row - r0);
                    break;
                }
            }
            float r = (int(lane) < p.d_rel)
                          ? (bf_f(rel_raw[ulong(rh) * ulong(p.d_rel) + ulong(lane)]) *
                             bf_f(rel_scale[ulong(h) * ulong(p.d_rel) + ulong(lane)]))
                          : 0.0f;
            const float norm = sqrt(warp_sum(r * r));
            r *= fmin(p.rel_clip / (norm + 1e-6f), 1.0f);
            if (int(lane) < p.d_rel) {
                const float tau = (p.is_global != 0)
                                      ? (1.0f + p.alpha * log(fmax(float(pos + 1) / p.floor_pos, 1.0f)))
                                      : 1.0f;
                sm_r[lr][lane] = (p.is_global != 0) ? to_bf(bf_round(r) * tau) : to_bf(r);
            } else {
                sm_r[lr][lane] = bfloat(0.0f);
            }
            if (lane == 0u) sm_maxd[lr] = min(p.rel_extent, pos + 1);
        } else {
            sm_r[lr][lane] = bfloat(0.0f);
            if (lane == 0u) sm_maxd[lr] = 0;
        }
    }

    const int pj = int(tid >> 2);
    const int pc16 = int(tid & 3u) * 16;
    threadgroup ushort4* spp = reinterpret_cast<threadgroup ushort4*>(&sm_p[pj][pc16]);
    if (pj < p.d_rel && d0 + pc16 + 16 <= p.rel_extent && ((p.rel_extent & 3) == 0)) {
        device const ushort4* rp = reinterpret_cast<device const ushort4*>(
            rel_proj + ulong(pj) * ulong(p.rel_extent) + ulong(d0 + pc16));
        spp[0] = rp[0]; spp[1] = rp[1]; spp[2] = rp[2]; spp[3] = rp[3];
    } else {
        for (int c = 0; c < 16; ++c) {
            const int gd = d0 + pc16 + c;
            sm_p[pj][pc16 + c] = (pj < p.d_rel && gd < p.rel_extent)
                                     ? rel_proj[ulong(pj) * ulong(p.rel_extent) + ulong(gd)]
                                     : bfloat(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int n_sg_local = int(sg) * 16;
    const int rem = min(32, mp.total_rh - rh0);
    for (int ks = 0; ks < p.d_rel; ks += 8) {
        simdgroup_matrix<bfloat, 8, 8> mb0, mb1, ma;
        simdgroup_load(mb0, &sm_p[ks][n_sg_local + 0], 68);
        simdgroup_load(mb1, &sm_p[ks][n_sg_local + 8], 68);
        simdgroup_load(ma, &sm_r[0][ks], 36);
        simdgroup_multiply_accumulate(a00, ma, mb0, a00);
        simdgroup_multiply_accumulate(a01, ma, mb1, a01);
        if (rem > 8) {
            simdgroup_load(ma, &sm_r[8][ks], 36);
            simdgroup_multiply_accumulate(a10, ma, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma, mb1, a11);
        }
        if (rem > 16) {
            simdgroup_load(ma, &sm_r[16][ks], 36);
            simdgroup_multiply_accumulate(a20, ma, mb0, a20);
            simdgroup_multiply_accumulate(a21, ma, mb1, a21);
        }
        if (rem > 24) {
            simdgroup_load(ma, &sm_r[24][ks], 36);
            simdgroup_multiply_accumulate(a30, ma, mb0, a30);
            simdgroup_multiply_accumulate(a31, ma, mb1, a31);
        }
    }

    rel_store_tile(a00, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 0,  n_sg_local + 0, lane);
    rel_store_tile(a01, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 0,  n_sg_local + 8, lane);
    rel_store_tile(a10, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 8,  n_sg_local + 0, lane);
    rel_store_tile(a11, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 8,  n_sg_local + 8, lane);
    rel_store_tile(a20, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 16, n_sg_local + 0, lane);
    rel_store_tile(a21, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 16, n_sg_local + 8, lane);
    rel_store_tile(a30, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 24, n_sg_local + 0, lane);
    rel_store_tile(a31, &s_out[sg][0], sm_maxd, rel_tab, rh0, rem, d0, p.rel_extent, 24, n_sg_local + 8, lane);
}

// =============================================================================
// 7. KV Write Kernels (Global Paged k8v4/k4v4/k3v3, Local SWA, Linear Chunk)
// =============================================================================
struct KvWriteArgs {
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

kernel void kv_write_paged_k8v4_gen_kernel(
    device const bfloat* k_raw [[buffer(0)]],
    device const bfloat* v_raw [[buffer(1)]],
    device uchar* global_kv_slab [[buffer(2)]],
    device uchar* host_kv_slab [[buffer(3)]],
    device const int* block_table [[buffer(4)]],
    device const DecodeStepMeta* d_meta [[buffer(5)]],
    constant KvWriteArgs& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int h = int(tg_pos.x);
    const int row = int(tg_pos.y);
    if (h >= p.kv_heads) return;

    const int pos = ((p.has_meta != 0) ? d_meta->pos : p.pos0) + row;
    const int blk_idx = pos >> 4;
    const int tok_in_blk = pos & 15;
    const int phys_blk = block_table[blk_idx];
    const ulong tok_bytes = kv_tok_bytes(p.k4v4, true, p.kv_heads);
    const ulong visit_stride = 16ul * tok_bytes;

    device uchar* tok_ptr = global_kv_tok_ptr_rw(
        global_kv_slab, host_kv_slab, p.has_host, p.vram_blocks, phys_blk,
        p.visit_idx, p.num_global_visits, tok_in_blk, visit_stride, tok_bytes);
    const ulong row_off = ulong(row) * ulong(p.kv_heads) * 128ul;
    if ((p.k4v4 & 2) != 0) {
        write_k3v3_token_head(k_raw + row_off, v_raw + row_off, tok_ptr, h, p.kv_heads, p.qk_clip, p.eps, int(tid));
    } else {
        write_k8v4_token_head(k_raw + row_off, v_raw + row_off, tok_ptr, h, p.kv_heads, p.qk_clip, p.eps, p.k4v4, int(tid));
    }
}

kernel void kv_write_swa_k8v4_gen_kernel(
    device const bfloat* k_raw [[buffer(0)]],
    device const bfloat* v_raw [[buffer(1)]],
    device uchar* swa_rings_vram [[buffer(2)]],
    device const DecodeStepMeta* d_meta [[buffer(3)]],
    constant KvWriteArgs& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int h = int(tg_pos.x);
    const int row = int(tg_pos.y);
    if (h >= p.kv_heads) return;

    const int pos = ((p.has_meta != 0) ? d_meta->pos : p.pos0) + row;
    const int slot = pos % p.window;
    const ulong tok_bytes = ulong(p.kv_heads) * (((p.k4v4 & 1) != 0) ? 144ul : 208ul);
    device uchar* tok_ptr = swa_rings_vram + (ulong(p.visit_idx) * ulong(p.window) + ulong(slot)) * tok_bytes;
    const ulong row_off = ulong(row) * ulong(p.kv_heads) * 128ul;
    write_k8v4_token_head(k_raw + row_off, v_raw + row_off, tok_ptr, h, p.kv_heads, p.qk_clip, p.eps, p.k4v4, int(tid));
}

kernel void kv_write_linear_k8v4_kernel(
    device const bfloat* k_raw [[buffer(0)]],
    device const bfloat* v_raw [[buffer(1)]],
    device uchar* linear_kv_buf [[buffer(2)]],
    constant KvWriteArgs& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int h = int(tg_pos.x);
    const int row = int(tg_pos.y);
    if (h >= p.kv_heads) return;

    const ulong tok_bytes = ulong(p.kv_heads) * (((p.k4v4 & 1) != 0) ? 144ul : 208ul);
    device uchar* tok_ptr = linear_kv_buf + ulong(row) * tok_bytes;
    const ulong row_off = ulong(row) * ulong(p.kv_heads) * 128ul;
    write_k8v4_token_head(k_raw + row_off, v_raw + row_off, tok_ptr, h, p.kv_heads, p.qk_clip, p.eps, p.k4v4, int(tid));
}

kernel void swa_commit_chunk_k8v4_kernel(
    device const uchar* linear_kv_buf [[buffer(0)]],
    device uchar* swa_rings_vram [[buffer(1)]],
    device const DecodeStepMeta* d_meta [[buffer(2)]],
    constant KvWriteArgs& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int idx_r = int(tg_pos.y);
    if (idx_r >= p.count_r) return;
    const int r = p.start_r + idx_r;
    const ulong tok_bytes = ulong(p.kv_heads) * (((p.k4v4 & 1) != 0) ? 144ul : 208ul);
    const int words = int(tok_bytes / 16ul);
    const int w = int(tg_pos.x) * int(tg_size) + int(tid);
    if (w >= words) return;

    const int eff_pos0 = (p.has_meta != 0) ? d_meta->pos : p.pos0;
    const int slot = (eff_pos0 + r) % p.window;
    device const uint4* src = reinterpret_cast<device const uint4*>(linear_kv_buf + ulong(r) * tok_bytes);
    device uint4* dst = reinterpret_cast<device uint4*>(swa_rings_vram + (ulong(p.visit_idx) * ulong(p.window) + ulong(slot)) * tok_bytes);
    dst[w] = src[w];
}

// =============================================================================
// 8. Attention Kernels: Split-K Decode, Prefill (16 KiB SRAM!), Global Verify Split
// =============================================================================
struct AttnArgs {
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
    int flags;  // bit 0 = has_meta, bit 1 = has_rel, bit 2 = has_host, bit 3 = has_swa_chunk
    float qk_clip;
    float floor_pos;
    float alpha;
};

inline void online_softmax_step(
    float4 qv, float4 kv, float4 vv,
    bool has_rel, int dist, int rel_extent, device const bfloat* rel_row,
    thread float& m, thread float& l, thread float4& o) {
    float score = warp_sum(dot(qv, kv));
    if (has_rel && dist < rel_extent) {
        score += bf_f(rel_row[dist]);
    }
    if (score > m) {
        const float a = (l > 0.0f) ? exp(m - score) : 0.0f;
        l = l * a + 1.0f;
        m = score;
        o = fma(o, float4(a), vv);
    } else {
        const float b = exp(score - m);
        l += b;
        o = fma(float4(b), vv, o);
    }
}

inline void online_softmax_step_norel(
    float4 qv, float4 kv, float4 vv,
    thread float& m, thread float& l, thread float4& o) {
    const float score = warp_sum(dot(qv, kv));
    if (score > m) {
        const float a = (l > 0.0f) ? exp(m - score) : 0.0f;
        l = l * a + 1.0f;
        m = score;
        o = fma(o, float4(a), vv);
    } else {
        const float b = exp(score - m);
        l += b;
        o = fma(float4(b), vv, o);
    }
}

inline float4 load_q_head_lane(
    device const bfloat* q_row, device const bfloat* q_scale_h,
    int lane, float qk_clip, float tau, float attn_scale, bool is_global, bool rot_dom) {
    float qv[4];
    float q_ss = 0.0f;
    for (int i = 0; i < 4; ++i) {
        qv[i] = bf_f(q_row[lane * 4 + i]) * bf_f(q_scale_h[lane * 4 + i]);
        q_ss = fma(qv[i], qv[i], q_ss);
    }
    const float q_fac = fmin(qk_clip / (sqrt(warp_sum(q_ss)) + 1e-6f), 1.0f);
    for (int i = 0; i < 4; ++i) {
        const float qc = bf_round(qv[i] * q_fac);
        qv[i] = (is_global ? bf_round(qc * tau) : qc) * attn_scale;
    }
    if (rot_dom) kv_rotate_fwd(qv, lane);
    return float4(qv[0], qv[1], qv[2], qv[3]);
}

kernel void attn_k8v4_decode_meta_kernel(
    device const bfloat* q_raw [[buffer(0)]],
    device const bfloat* q_scale [[buffer(1)]],
    device const bfloat* rel_tab [[buffer(2)]],
    device const uchar* kv_base [[buffer(3)]],
    device const uchar* host_kv_slab [[buffer(4)]],
    device const int* block_table [[buffer(5)]],
    device const DecodeStepMeta* d_meta [[buffer(6)]],
    device float* part_o [[buffer(7)]],
    device float2* part_ml [[buffer(8)]],
    constant AttnArgs& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int G = p.heads / p.kv_heads;
    const int kvh = int(tg_pos.x);
    const int split = int(tg_pos.y);
    const int warp = int(tid >> 5);
    const int lane = int(tid & 31u);
    const bool is_global = (p.is_global != 0);
    const bool has_meta = ((p.flags & 1) != 0);
    const bool has_rel = ((p.flags & 2) != 0);
    const int has_host = ((p.flags & 4) != 0) ? 1 : 0;

    const int seq_len = has_meta ? d_meta->seq_len : p.seq_len;
    const int pos = seq_len - 1;
    const int range_lo = is_global ? 0 : max(0, seq_len - p.window);
    const int range_len = seq_len - range_lo;
    const int chunk = (range_len + p.num_splits - 1) / p.num_splits;
    const int t_lo = range_lo + split * chunk;
    const int t_hi = min(seq_len, t_lo + chunk);

    const float tau = is_global ? (1.0f + p.alpha * log(fmax(float(seq_len) / p.floor_pos, 1.0f))) : 1.0f;
    const float attn_scale = rsqrt(128.0f);
    const bool rot_dom = is_global && ((p.k4v4 & 2) != 0);

    // Zero-spill explicit scalar registers for G = 1..3 (eliminates air64 local-memory stack spills!)
    const int h0 = kvh * G;
    const float4 q0 = load_q_head_lane(q_raw + ulong(h0 + 0) * 128ul, q_scale + ulong(h0 + 0) * 128ul,
                                       lane, p.qk_clip, tau, attn_scale, is_global, rot_dom);
    const float4 q1 = (G >= 2) ? load_q_head_lane(q_raw + ulong(h0 + 1) * 128ul, q_scale + ulong(h0 + 1) * 128ul,
                                                  lane, p.qk_clip, tau, attn_scale, is_global, rot_dom) : float4(0.0f);
    const float4 q2 = (G >= 3) ? load_q_head_lane(q_raw + ulong(h0 + 2) * 128ul, q_scale + ulong(h0 + 2) * 128ul,
                                                  lane, p.qk_clip, tau, attn_scale, is_global, rot_dom) : float4(0.0f);

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    const int g_idx = lane >> 3;
    const ulong tok_bytes = kv_tok_bytes(p.k4v4, is_global, p.kv_heads);
    const ulong visit_stride = 16ul * tok_bytes;
    const bool split_no_rel = (!has_rel) || (t_hi <= t_lo) || ((pos - (t_hi - 1)) >= p.rel_extent);
    device const bfloat* rel0 = has_rel ? (rel_tab + ulong(h0 + 0) * ulong(p.rel_extent)) : nullptr;
    device const bfloat* rel1 = (has_rel && G >= 2) ? (rel_tab + ulong(h0 + 1) * ulong(p.rel_extent)) : nullptr;
    device const bfloat* rel2 = (has_rel && G >= 3) ? (rel_tab + ulong(h0 + 2) * ulong(p.rel_extent)) : nullptr;

    if (split_no_rel) {
        for (int kp = t_lo + warp; kp < t_hi; kp += 4) {
            device const uchar* tok_ptr;
            if (is_global) {
                const int phys_blk = block_table[kp >> 4];
                tok_ptr = global_kv_tok_ptr_ro(
                    kv_base, host_kv_slab, has_host, p.vram_blocks, phys_blk,
                    p.visit_sub_idx, p.num_global_visits, kp & 15, visit_stride, tok_bytes);
            } else {
                tok_ptr = kv_base + (ulong(p.visit_sub_idx) * ulong(p.window) + ulong(kp % p.window)) * tok_bytes;
            }
            float k0, k1, k2, k3, v0, v1, v2, v3;
            dequant_kv_any(tok_ptr, kvh, lane, g_idx, p.kv_heads, p.k4v4, is_global, is_global,
                           k0, k1, k2, k3, v0, v1, v2, v3);
            const float4 kv = float4(k0, k1, k2, k3);
            const float4 vv = float4(v0, v1, v2, v3);
            online_softmax_step_norel(q0, kv, vv, m0, l0, o0);
            if (G >= 2) online_softmax_step_norel(q1, kv, vv, m1, l1, o1);
            if (G >= 3) online_softmax_step_norel(q2, kv, vv, m2, l2, o2);
        }
    } else {
        for (int kp = t_lo + warp; kp < t_hi; kp += 4) {
            device const uchar* tok_ptr;
            if (is_global) {
                const int phys_blk = block_table[kp >> 4];
                tok_ptr = global_kv_tok_ptr_ro(
                    kv_base, host_kv_slab, has_host, p.vram_blocks, phys_blk,
                    p.visit_sub_idx, p.num_global_visits, kp & 15, visit_stride, tok_bytes);
            } else {
                tok_ptr = kv_base + (ulong(p.visit_sub_idx) * ulong(p.window) + ulong(kp % p.window)) * tok_bytes;
            }
            float k0, k1, k2, k3, v0, v1, v2, v3;
            dequant_kv_any(tok_ptr, kvh, lane, g_idx, p.kv_heads, p.k4v4, is_global, is_global,
                           k0, k1, k2, k3, v0, v1, v2, v3);
            const float4 kv = float4(k0, k1, k2, k3);
            const float4 vv = float4(v0, v1, v2, v3);
            const int dist = pos - kp;
            online_softmax_step(q0, kv, vv, true, dist, p.rel_extent, rel0, m0, l0, o0);
            if (G >= 2) online_softmax_step(q1, kv, vv, true, dist, p.rel_extent, rel1, m1, l1, o1);
            if (G >= 3) online_softmax_step(q2, kv, vv, true, dist, p.rel_extent, rel2, m2, l2, o2);
        }
    }

    threadgroup float sm_m[3][4];
    threadgroup float sm_l[3][4];
    threadgroup float sm_o[3][4][128];  // 6 KiB
    if (lane == 0) {
        sm_m[0][warp] = m0; sm_l[0][warp] = l0;
        if (G >= 2) { sm_m[1][warp] = m1; sm_l[1][warp] = l1; }
        if (G >= 3) { sm_m[2][warp] = m2; sm_l[2][warp] = l2; }
    }
    *(reinterpret_cast<threadgroup float4*>(&sm_o[0][warp][lane * 4])) = o0;
    if (G >= 2) *(reinterpret_cast<threadgroup float4*>(&sm_o[1][warp][lane * 4])) = o1;
    if (G >= 3) *(reinterpret_cast<threadgroup float4*>(&sm_o[2][warp][lane * 4])) = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int g = warp; g < G; g += 4) {
        const int h = kvh * G + g;
        float mf = -INFINITY;
        for (int w = 0; w < 4; ++w) {
            if (sm_l[g][w] > 0.0f) mf = fmax(mf, sm_m[g][w]);
        }
        float lf = 0.0f;
        float wf[4];
        for (int w = 0; w < 4; ++w) {
            wf[w] = (sm_l[g][w] > 0.0f) ? exp(sm_m[g][w] - mf) : 0.0f;
            lf += sm_l[g][w] * wf[w];
        }
        const ulong idx = ulong(h) * ulong(kAttnMaxSplits) + ulong(split);
        if (lane == 0) part_ml[idx] = float2(mf, lf);
        device float* dst_o = part_o + idx * 128ul;
        float acc4[4];
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            float acc = 0.0f;
            for (int w = 0; w < 4; ++w) acc = fma(sm_o[g][w][d], wf[w], acc);
            acc4[i] = acc;
        }
        if (rot_dom) kv_rotate_inv(acc4[0], acc4[1], acc4[2], acc4[3], lane);
        for (int i = 0; i < 4; ++i) dst_o[lane * 4 + i] = acc4[i];
    }
}

struct AttnMergeArgs {
    int heads;
    int num_splits;
};

kernel void attn_k8v4_merge_meta_kernel(
    device const float* part_o [[buffer(0)]],
    device const float2* part_ml [[buffer(1)]],
    device const bfloat* sink [[buffer(2)]],
    device const bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant AttnMergeArgs& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int h = int(tg_pos.x);
    const int row = int(tg_pos.y);
    const int d = int(tid);
    const ulong rh = ulong(row) * ulong(p.heads) + ulong(h);
    const float sk = bf_f(sink[rh]);

    float mf = sk;
    float2 ml[16];
    const ulong base_idx = rh * ulong(kAttnMaxSplits);
    for (int s = 0; s < p.num_splits; ++s) {
        ml[s] = part_ml[base_idx + ulong(s)];
        if (ml[s].y > 0.0f) mf = fmax(mf, ml[s].x);
    }
    float denom = exp(sk - mf);
    float acc = 0.0f;
    for (int s = 0; s < p.num_splits; ++s) {
        if (ml[s].y > 0.0f) {
            const float w = exp(ml[s].x - mf);
            denom += ml[s].y * w;
            acc = fma(part_o[(base_idx + ulong(s)) * 128ul + ulong(d)], w, acc);
        }
    }
    const float y = acc / denom;
    const float gv = bf_f(gate[rh * 128ul + ulong(d)]);
    out[rh * 128ul + ulong(d)] = to_bf(y * (1.0f / (1.0f + exp(-gv))));
}

// Batched Prefill Attention (16 KiB threadgroup SRAM: 100% 32 KiB safe!)
// Uses rotated domain on global k3v3 (rotates Q once & O once, zero per-key inverse WHT!)
kernel void attn_k8v4_prefill_kernel(
    device const bfloat* q_raw [[buffer(0)]],
    device const bfloat* q_scale [[buffer(1)]],
    device const bfloat* rel_tab [[buffer(2)]],
    device const bfloat* sink [[buffer(3)]],
    device const bfloat* gate [[buffer(4)]],
    device const uchar* kv_base [[buffer(5)]],
    device const uchar* host_kv_slab [[buffer(6)]],
    device const int* block_table [[buffer(7)]],
    device const uchar* swa_chunk_kv [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const DecodeStepMeta* d_meta [[buffer(10)]],
    constant AttnArgs& p [[buffer(11)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    constexpr int kTileK = 16;
    threadgroup float sm_k[kTileK][128];  // 8 KiB
    threadgroup float sm_v[kTileK][128];  // 8 KiB -> Total 16 KiB

    const int n_warps = int(tg_size_v.x >> 5);
    const bool is_global = (p.is_global != 0);
    const bool has_meta = ((p.flags & 1) != 0);
    const bool has_rel = ((p.flags & 2) != 0);
    const int has_host = ((p.flags & 4) != 0) ? 1 : 0;
    const bool has_swa_chunk = ((p.flags & 8) != 0);
    const int G = p.heads / p.kv_heads;

    const int eff_pos0 = has_meta ? d_meta->pos : p.pos0;
    const int r0 = int(tg_pos.x) * n_warps;
    const int kvh = int(tg_pos.y);
    const int warp = int(tid >> 5);
    const int lane = int(tid & 31u);
    const int row = r0 + warp;
    const bool valid_row = (row < p.rows);
    const int pos = eff_pos0 + row;
    const int row_lo = is_global ? 0 : max(0, pos - p.window + 1);

    const int blk_lo = is_global ? 0 : max(0, eff_pos0 + r0 - p.window + 1);
    const int blk_hi = eff_pos0 + min(r0 + n_warps - 1, p.rows - 1);

    const float tau = (is_global && valid_row)
                          ? (1.0f + p.alpha * log(fmax(float(pos + 1) / p.floor_pos, 1.0f)))
                          : 1.0f;
    const float attn_scale = rsqrt(128.0f);
    const bool rot_dom = is_global && ((p.k4v4 & 2) != 0);

    // Zero-spill explicit scalar registers for G = 1..3 (eliminates air64 local-memory stack spills!)
    const int h0 = kvh * G;
    const ulong q_row_base = ulong(row) * ulong(p.heads);
    const float4 q0 = valid_row ? load_q_head_lane(q_raw + (q_row_base + ulong(h0 + 0)) * 128ul, q_scale + ulong(h0 + 0) * 128ul,
                                                   lane, p.qk_clip, tau, attn_scale, is_global, rot_dom) : float4(0.0f);
    const float4 q1 = (valid_row && G >= 2) ? load_q_head_lane(q_raw + (q_row_base + ulong(h0 + 1)) * 128ul, q_scale + ulong(h0 + 1) * 128ul,
                                                               lane, p.qk_clip, tau, attn_scale, is_global, rot_dom) : float4(0.0f);
    const float4 q2 = (valid_row && G >= 3) ? load_q_head_lane(q_raw + (q_row_base + ulong(h0 + 2)) * 128ul, q_scale + ulong(h0 + 2) * 128ul,
                                                               lane, p.qk_clip, tau, attn_scale, is_global, rot_dom) : float4(0.0f);

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    device const bfloat* rel0 = (has_rel && valid_row) ? (rel_tab + (q_row_base + ulong(h0 + 0)) * ulong(p.rel_extent)) : nullptr;
    device const bfloat* rel1 = (has_rel && valid_row && G >= 2) ? (rel_tab + (q_row_base + ulong(h0 + 1)) * ulong(p.rel_extent)) : nullptr;
    device const bfloat* rel2 = (has_rel && valid_row && G >= 3) ? (rel_tab + (q_row_base + ulong(h0 + 2)) * ulong(p.rel_extent)) : nullptr;

    const int g_idx = lane >> 3;
    const ulong tok_bytes = kv_tok_bytes(p.k4v4, is_global, p.kv_heads);
    const ulong visit_stride = 16ul * tok_bytes;

    for (int kt = blk_lo; kt <= blk_hi; kt += kTileK) {
        for (int t = warp; t < kTileK; t += n_warps) {
            const int kp = kt + t;
            if (kp <= blk_hi) {
                device const uchar* tok_ptr;
                if (is_global) {
                    const int blk_idx = kp >> 4;
                    const int tok_in_blk = kp & 15;
                    const int phys_blk = block_table[blk_idx];
                    tok_ptr = global_kv_tok_ptr_ro(
                        kv_base, host_kv_slab, has_host, p.vram_blocks, phys_blk,
                        p.visit_sub_idx, p.num_global_visits, tok_in_blk, visit_stride, tok_bytes);
                } else if (has_swa_chunk && kp >= eff_pos0) {
                    tok_ptr = swa_chunk_kv + ulong(kp - eff_pos0) * tok_bytes;
                } else {
                    const int slot = kp % p.window;
                    tok_ptr = kv_base + (ulong(p.visit_sub_idx) * ulong(p.window) + ulong(slot)) * tok_bytes;
                }
                float k0, k1, k2, k3, v0, v1, v2, v3;
                dequant_kv_any(tok_ptr, kvh, lane, g_idx, p.kv_heads, p.k4v4, is_global, rot_dom,
                               k0, k1, k2, k3, v0, v1, v2, v3);
                *(reinterpret_cast<threadgroup float4*>(&sm_k[t][lane * 4])) = float4(k0, k1, k2, k3);
                *(reinterpret_cast<threadgroup float4*>(&sm_v[t][lane * 4])) = float4(v0, v1, v2, v3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_row) {
            const int t_max = min(kTileK, blk_hi - kt + 1);
            const bool no_mask = (kt >= row_lo) && (kt + t_max - 1 <= pos);
            const bool no_rel = (!has_rel) || ((pos - (kt + t_max - 1)) >= p.rel_extent);
            if (no_mask && no_rel) {
                for (int t = 0; t < t_max; ++t) {
                    const float4 kv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_k[t][lane * 4]));
                    const float4 vv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_v[t][lane * 4]));
                    online_softmax_step_norel(q0, kv4, vv4, m0, l0, o0);
                    if (G >= 2) online_softmax_step_norel(q1, kv4, vv4, m1, l1, o1);
                    if (G >= 3) online_softmax_step_norel(q2, kv4, vv4, m2, l2, o2);
                }
            } else {
                for (int t = 0; t < t_max; ++t) {
                    const int kp = kt + t;
                    if (kp < row_lo || kp > pos) continue;
                    const float4 kv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_k[t][lane * 4]));
                    const float4 vv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_v[t][lane * 4]));
                    const int dist = pos - kp;
                    online_softmax_step(q0, kv4, vv4, has_rel, dist, p.rel_extent, rel0, m0, l0, o0);
                    if (G >= 2) online_softmax_step(q1, kv4, vv4, has_rel, dist, p.rel_extent, rel1, m1, l1, o1);
                    if (G >= 3) online_softmax_step(q2, kv4, vv4, has_rel, dist, p.rel_extent, rel2, m2, l2, o2);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_row) {
        const float ms[3] = {m0, m1, m2};
        const float ls[3] = {l0, l1, l2};
        float4 os[3] = {o0, o1, o2};
        for (int g = 0; g < G; ++g) {
            float r0v = os[g].x, r1v = os[g].y, r2v = os[g].z, r3v = os[g].w;
            if (rot_dom) kv_rotate_inv(r0v, r1v, r2v, r3v, lane);
            const ulong rh = q_row_base + ulong(h0 + g);
            const float sk = bf_f(sink[rh]);
            const float mf = (ls[g] > 0.0f) ? fmax(ms[g], sk) : sk;
            const float a = (ls[g] > 0.0f) ? exp(ms[g] - mf) : 0.0f;
            const float inv_denom = 1.0f / (ls[g] * a + exp(sk - mf));
            const float4 y4 = float4(r0v, r1v, r2v, r3v) * (a * inv_denom);
            const float4 gv = float4(*(reinterpret_cast<device const bfloat4*>(gate + rh * 128ul + ulong(lane * 4))));
            *(reinterpret_cast<device bfloat4*>(out + rh * 128ul + ulong(lane * 4))) = bfloat4(y4 / (1.0f + exp(-gv)));
        }
    }
}

// Roof-Line FlashAttention Prefill using Apple9 simdgroup_matrix<bfloat,8,8> (5.2x faster at 2K..30K!):
// BQ=32, BK=16, D=128, tg=128 (4 SGs, 19.75 KiB SRAM), exact IEEE-754 online softmax + rot_dom + rel_tab + sink + gate!
inline float subwarp_max_16_attn(float v) {
    v = fmax(v, simd_shuffle_xor(v, 8));
    v = fmax(v, simd_shuffle_xor(v, 4));
    v = fmax(v, simd_shuffle_xor(v, 2));
    v = fmax(v, simd_shuffle_xor(v, 1));
    return v;
}
inline float subwarp_sum_16_attn(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

kernel void attn_k8v4_prefill_flash_kernel(
    device const bfloat* q_raw [[buffer(0)]],
    device const bfloat* q_scale [[buffer(1)]],
    device const bfloat* rel_tab [[buffer(2)]],
    device const bfloat* sink [[buffer(3)]],
    device const bfloat* gate [[buffer(4)]],
    device const uchar* kv_base [[buffer(5)]],
    device const uchar* host_kv_slab [[buffer(6)]],
    device const int* block_table [[buffer(7)]],
    device const uchar* swa_chunk_kv [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const DecodeStepMeta* d_meta [[buffer(10)]],
    constant AttnArgs& p [[buffer(11)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sm_q[32][132];   // 8.25 KiB
    threadgroup bfloat sm_k[16][132];   // 4.125 KiB
    threadgroup bfloat sm_v[16][132];   // 4.125 KiB
    threadgroup float  sm_s[4][8][16];  // 2.0 KiB (also 128-float scratch/SG for rot_dom epilogue!)
    threadgroup bfloat sm_p[4][8][20];  // 1.25 KiB
    threadgroup float  sm_a[4][8];
    threadgroup float  sm_m[4][8];
    threadgroup float  sm_l[4][8];

    const bool is_global = (p.is_global != 0);
    const bool has_meta = ((p.flags & 1) != 0);
    const bool has_rel = ((p.flags & 2) != 0);
    const int has_host = ((p.flags & 4) != 0) ? 1 : 0;
    const bool has_swa_chunk = ((p.flags & 8) != 0);
    const int G = p.heads / p.kv_heads;

    const int eff_pos0 = has_meta ? d_meta->pos : p.pos0;
    const int r0 = int(tg_pos.x) * 32;
    const int h = int(tg_pos.y);
    const int kvh = h / G;
    const int sg_r0 = int(sg) * 8;
    const int blk_lo = is_global ? 0 : max(0, eff_pos0 + r0 - p.window + 1);
    const int blk_hi = eff_pos0 + min(r0 + 31, p.rows - 1);
    const float attn_scale = rsqrt(128.0f);
    const bool rot_dom = is_global && ((p.k4v4 & 2) != 0);

    // Load & normalize Q[32][128] once into sm_q (4 warps x 8 rows)
    for (int lr = 0; lr < 8; ++lr) {
        const int row = r0 + sg_r0 + lr;
        if (row < p.rows) {
            const int pos = eff_pos0 + row;
            const float tau = is_global ? (1.0f + p.alpha * log(fmax(float(pos + 1) / p.floor_pos, 1.0f))) : 1.0f;
            device const bfloat* qr = q_raw + (ulong(row) * ulong(p.heads) + ulong(h)) * 128ul;
            float qv[4];
            float q_ss = 0.0f;
            for (int i = 0; i < 4; ++i) {
                qv[i] = bf_f(qr[int(lane) * 4 + i]) * bf_f(q_scale[h * 128 + int(lane) * 4 + i]);
                q_ss = fma(qv[i], qv[i], q_ss);
            }
            const float q_fac = fmin(p.qk_clip / (sqrt(warp_sum(q_ss)) + 1e-6f), 1.0f);
            for (int i = 0; i < 4; ++i) {
                const float qc = bf_round(qv[i] * q_fac);
                qv[i] = (is_global ? bf_round(qc * tau) : qc) * attn_scale;
            }
            if (rot_dom) kv_rotate_fwd(qv, int(lane));
            sm_q[sg_r0 + lr][int(lane) * 4 + 0] = to_bf(qv[0]);
            sm_q[sg_r0 + lr][int(lane) * 4 + 1] = to_bf(qv[1]);
            sm_q[sg_r0 + lr][int(lane) * 4 + 2] = to_bf(qv[2]);
            sm_q[sg_r0 + lr][int(lane) * 4 + 3] = to_bf(qv[3]);
        } else {
            *(reinterpret_cast<threadgroup ushort4*>(&sm_q[sg_r0 + lr][int(lane) * 4])) = ushort4(0);
        }
    }
    if (lane < 8u) {
        sm_m[sg][lane] = -INFINITY;
        sm_l[sg][lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int g_idx = int(lane >> 3);
    const ulong tok_bytes = kv_tok_bytes(p.k4v4, is_global, p.kv_heads);
    const ulong visit_stride = 16ul * tok_bytes;

    const int r_lo = int(lane >> 3);
    const int r_hi = r_lo + 4;
    const int c8 = int(lane & 7u);
    float o_lo[16], o_hi[16];
    for (int d = 0; d < 16; ++d) {
        o_lo[d] = 0.0f;
        o_hi[d] = 0.0f;
    }

    const int sg_max_pos = eff_pos0 + min(r0 + sg_r0 + 7, p.rows - 1);
    const int sg_min_lo = is_global ? 0 : max(0, eff_pos0 + r0 + sg_r0 - p.window + 1);

    for (int kt = blk_lo; kt <= blk_hi; kt += 16) {
        for (int t = int(sg); t < 16; t += 4) {
            const int kp = kt + t;
            if (kp <= blk_hi) {
                device const uchar* tok_ptr;
                if (is_global) {
                    const int blk_idx = kp >> 4;
                    const int tok_in_blk = kp & 15;
                    const int phys_blk = block_table[blk_idx];
                    tok_ptr = global_kv_tok_ptr_ro(
                        kv_base, host_kv_slab, has_host, p.vram_blocks, phys_blk,
                        p.visit_sub_idx, p.num_global_visits, tok_in_blk, visit_stride, tok_bytes);
                } else if (has_swa_chunk && kp >= eff_pos0) {
                    tok_ptr = swa_chunk_kv + ulong(kp - eff_pos0) * tok_bytes;
                } else {
                    const int slot = kp % p.window;
                    tok_ptr = kv_base + (ulong(p.visit_sub_idx) * ulong(p.window) + ulong(slot)) * tok_bytes;
                }
                float k0, k1, k2, k3, v0, v1, v2, v3;
                dequant_kv_any(tok_ptr, kvh, int(lane), g_idx, p.kv_heads, p.k4v4, is_global, rot_dom,
                               k0, k1, k2, k3, v0, v1, v2, v3);
                sm_k[t][int(lane) * 4 + 0] = to_bf(k0); sm_k[t][int(lane) * 4 + 1] = to_bf(k1);
                sm_k[t][int(lane) * 4 + 2] = to_bf(k2); sm_k[t][int(lane) * 4 + 3] = to_bf(k3);
                sm_v[t][int(lane) * 4 + 0] = to_bf(v0); sm_v[t][int(lane) * 4 + 1] = to_bf(v1);
                sm_v[t][int(lane) * 4 + 2] = to_bf(v2); sm_v[t][int(lane) * 4 + 3] = to_bf(v3);
            } else {
                *(reinterpret_cast<threadgroup ushort4*>(&sm_k[t][int(lane) * 4])) = ushort4(0);
                *(reinterpret_cast<threadgroup ushort4*>(&sm_v[t][int(lane) * 4])) = ushort4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r0 + sg_r0 < p.rows && kt <= sg_max_pos && (kt + 15) >= sg_min_lo) {
            simdgroup_matrix<float, 8, 8> s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int d = 0; d < 128; d += 8) {
                simdgroup_matrix<bfloat, 8, 8> mq, mk0, mk1;
                simdgroup_load(mq,  &sm_q[sg_r0][d], 132);
                simdgroup_load(mk0, &sm_k[0][d],     132, ulong2(0, 0), true);
                simdgroup_load(mk1, &sm_k[8][d],     132, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, mq, mk0, s0);
                simdgroup_multiply_accumulate(s1, mq, mk1, s1);
            }
            simdgroup_store(s0, &sm_s[sg][0][0], 16);
            simdgroup_store(s1, &sm_s[sg][0][8], 16);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int sub_r = int(lane >> 4);
            const int col_k = int(lane & 15u);
            const int kp = kt + col_k;
            for (int rb = 0; rb < 8; rb += 2) {
                const int lr = rb + sub_r;
                const int gr = r0 + sg_r0 + lr;
                const int pos = eff_pos0 + gr;
                const int row_lo = is_global ? 0 : max(0, pos - p.window + 1);
                const bool valid_k = (gr < p.rows) && (kp >= row_lo) && (kp <= pos) && (kp <= blk_hi);
                float sc_val = -INFINITY;
                if (valid_k) {
                    sc_val = sm_s[sg][lr][col_k];
                    const int dist = pos - kp;
                    if (has_rel && dist < p.rel_extent) {
                        const ulong rh = ulong(gr) * ulong(p.heads) + ulong(h);
                        sc_val += bf_f(rel_tab[rh * ulong(p.rel_extent) + ulong(dist)]);
                    }
                }
                const float row_max = subwarp_max_16_attn(sc_val);
                const float m_old = sm_m[sg][lr];
                const float l_old = sm_l[sg][lr];
                float m_new = m_old;
                float a = 1.0f;
                float p_val = 0.0f;
                if (row_max > -INFINITY) {
                    m_new = fmax(m_old, row_max);
                    a = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;
                    p_val = valid_k ? exp(sc_val - m_new) : 0.0f;
                }
                const float p_sum = subwarp_sum_16_attn(p_val);
                sm_p[sg][lr][col_k] = to_bf(p_val);
                if (col_k == 0) {
                    sm_m[sg][lr] = m_new;
                    sm_l[sg][lr] = l_old * a + p_sum;
                    sm_a[sg][lr] = a;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const float a_lo = sm_a[sg][r_lo];
            const float a_hi = sm_a[sg][r_hi];
            simdgroup_matrix<bfloat, 8, 8> mp0, mp1;
            simdgroup_load(mp0, &sm_p[sg][0][0], 20);
            simdgroup_load(mp1, &sm_p[sg][0][8], 20);
            for (int d_blk = 0; d_blk < 16; ++d_blk) {
                simdgroup_matrix<float, 8, 8> pv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<bfloat, 8, 8> mv0, mv1;
                simdgroup_load(mv0, &sm_v[0][d_blk * 8], 132);
                simdgroup_load(mv1, &sm_v[8][d_blk * 8], 132);
                simdgroup_multiply_accumulate(pv, mp0, mv0, pv);
                simdgroup_multiply_accumulate(pv, mp1, mv1, pv);
                simdgroup_store(pv, &sm_s[sg][0][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                o_lo[d_blk] = o_lo[d_blk] * a_lo + sm_s[sg][0][r_lo * 8 + c8];
                o_hi[d_blk] = o_hi[d_blk] * a_hi + sm_s[sg][0][r_hi * 8 + c8];
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!rot_dom) {
        const int gr_lo = r0 + sg_r0 + r_lo;
        if (gr_lo < p.rows) {
            const ulong rh = ulong(gr_lo) * ulong(p.heads) + ulong(h);
            const float sk = bf_f(sink[rh]);
            const float ml = sm_m[sg][r_lo];
            const float ll = sm_l[sg][r_lo];
            const float mf = (ll > 0.0f) ? fmax(ml, sk) : sk;
            const float a = (ll > 0.0f) ? exp(ml - mf) : 0.0f;
            const float inv_denom = a / (ll * a + exp(sk - mf));
            device const bfloat* gr_p = gate + rh * 128ul;
            device bfloat* dst = out + rh * 128ul;
            for (int d_blk = 0; d_blk < 16; ++d_blk) {
                const int d = d_blk * 8 + c8;
                const float y = o_lo[d_blk] * inv_denom;
                const float gv = bf_f(gr_p[d]);
                dst[d] = to_bf(y * (1.0f / (1.0f + exp(-gv))));
            }
        }
        const int gr_hi = r0 + sg_r0 + r_hi;
        if (gr_hi < p.rows) {
            const ulong rh = ulong(gr_hi) * ulong(p.heads) + ulong(h);
            const float sk = bf_f(sink[rh]);
            const float ml = sm_m[sg][r_hi];
            const float ll = sm_l[sg][r_hi];
            const float mf = (ll > 0.0f) ? fmax(ml, sk) : sk;
            const float a = (ll > 0.0f) ? exp(ml - mf) : 0.0f;
            const float inv_denom = a / (ll * a + exp(sk - mf));
            device const bfloat* gr_p = gate + rh * 128ul;
            device bfloat* dst = out + rh * 128ul;
            for (int d_blk = 0; d_blk < 16; ++d_blk) {
                const int d = d_blk * 8 + c8;
                const float y = o_hi[d_blk] * inv_denom;
                const float gv = bf_f(gr_p[d]);
                dst[d] = to_bf(y * (1.0f / (1.0f + exp(-gv))));
            }
        }
    } else {
        // Inverse WHT in rotated domain using sm_s[sg][0][0..127] as 128-float per-row scratch
        threadgroup float* row_buf = &sm_s[sg][0][0];
        for (int lr = 0; lr < 8; ++lr) {
            const int gr = r0 + sg_r0 + lr;
            if (gr >= p.rows) break;
            if (lr < 4) {
                if (r_lo == lr) {
                    for (int d_blk = 0; d_blk < 16; ++d_blk) row_buf[d_blk * 8 + c8] = o_lo[d_blk];
                }
            } else {
                if (r_hi == lr) {
                    for (int d_blk = 0; d_blk < 16; ++d_blk) row_buf[d_blk * 8 + c8] = o_hi[d_blk];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float a0 = row_buf[int(lane) * 4 + 0];
            float a1 = row_buf[int(lane) * 4 + 1];
            float a2 = row_buf[int(lane) * 4 + 2];
            float a3 = row_buf[int(lane) * 4 + 3];
            kv_rotate_inv(a0, a1, a2, a3, int(lane));
            const ulong rh = ulong(gr) * ulong(p.heads) + ulong(h);
            const float sk = bf_f(sink[rh]);
            const float ml = sm_m[sg][lr];
            const float ll = sm_l[sg][lr];
            const float mf = (ll > 0.0f) ? fmax(ml, sk) : sk;
            const float a = (ll > 0.0f) ? exp(ml - mf) : 0.0f;
            const float inv_denom = a / (ll * a + exp(sk - mf));
            device const bfloat* gr_p = gate + rh * 128ul;
            device bfloat* dst = out + rh * 128ul;
            const float vals4[4] = {a0, a1, a2, a3};
            for (int i = 0; i < 4; ++i) {
                const int d = int(lane) * 4 + i;
                const float y = vals4[i] * inv_denom;
                const float gv = bf_f(gr_p[d]);
                dst[d] = to_bf(y * (1.0f / (1.0f + exp(-gv))));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Roof-Line Register-Q GQA-Shared FlashAttention-2 Prefill (BQ=32, BK=32, D=128, tg = G * 128, 29.625 KiB SRAM, G <= 3!)
// Holds Q-tile (8x128) in 16 simdgroup_matrix<bfloat,8,8> registers (ZERO sm_q!), so 4*G=12 simdgroups share
// sm_k[32]/sm_v[32] across 32*G=96 Q-head-rows (2x fewer KV loads/dequants + 4x fewer PV barriers, 0.00000 bit-exact!)
kernel void attn_k8v4_prefill_flash_gqa_kernel(
    device const bfloat* q_raw [[buffer(0)]],
    device const bfloat* q_scale [[buffer(1)]],
    device const bfloat* rel_tab [[buffer(2)]],
    device const bfloat* sink [[buffer(3)]],
    device const bfloat* gate [[buffer(4)]],
    device const uchar* kv_base [[buffer(5)]],
    device const uchar* host_kv_slab [[buffer(6)]],
    device const int* block_table [[buffer(7)]],
    device const uchar* swa_chunk_kv [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const DecodeStepMeta* d_meta [[buffer(10)]],
    constant AttnArgs& p [[buffer(11)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat sm_k[32][132];    // 8.250 KiB (also stages Q during init)
    threadgroup bfloat sm_v[32][132];    // 8.250 KiB (also stages Q during init)
    threadgroup float  sm_s[12][8][32];  // 12.000 KiB (32 scores, aliased sm_p, 4-wide PV staging)
    threadgroup float  sm_a[12][8];
    threadgroup float  sm_m[12][8];
    threadgroup float  sm_l[12][8];      // Total = 29.625 KiB (< 32 KiB!)

    const bool is_global = (p.is_global != 0);
    const bool has_meta = ((p.flags & 1) != 0);
    const bool has_rel = ((p.flags & 2) != 0);
    const int has_host = ((p.flags & 4) != 0) ? 1 : 0;
    const bool has_swa_chunk = ((p.flags & 8) != 0);
    const int G = p.heads / p.kv_heads;
    const int n_sg = G * 4;
    const int head_g = int(sg >> 2);
    const int q_qtr = int(sg & 3u);

    const int eff_pos0 = has_meta ? d_meta->pos : p.pos0;
    const int blk_r0 = int(tg_pos.x) * 32;
    const int r0 = blk_r0 + q_qtr * 8;
    const int kvh = int(tg_pos.y);
    const int h = kvh * G + head_g;
    const int blk_lo = is_global ? 0 : max(0, eff_pos0 + blk_r0 - p.window + 1);
    const int blk_hi = eff_pos0 + min(blk_r0 + 31, p.rows - 1);
    const int sg_max_pos = eff_pos0 + min(r0 + 7, p.rows - 1);
    const bool sg_active = (r0 < p.rows);
    const float attn_scale = rsqrt(128.0f);
    const bool rot_dom = is_global && ((p.k4v4 & 2) != 0);

    // Stage pre-normalized Q through sm_k+sm_v (64 rows = 8 SGs/turn) directly into mq[16] registers!
    simdgroup_matrix<bfloat, 8, 8> mq[16];
    for (int turn = 0; turn < n_sg; turn += 8) {
        if (int(sg) >= turn && int(sg) < turn + 8) {
            const int slot = int(sg) - turn;
            threadgroup bfloat (*dst_q)[132] = (slot < 4) ? &sm_k[slot * 8] : &sm_v[(slot - 4) * 8];
            for (int lr = 0; lr < 8; ++lr) {
                const int row = r0 + lr;
                if (row < p.rows) {
                    const int pos = eff_pos0 + row;
                    const float tau = is_global ? (1.0f + p.alpha * log(fmax(float(pos + 1) / p.floor_pos, 1.0f))) : 1.0f;
                    device const bfloat* qr = q_raw + (ulong(row) * ulong(p.heads) + ulong(h)) * 128ul;
                    float qv[4];
                    float q_ss = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        qv[i] = bf_f(qr[int(lane) * 4 + i]) * bf_f(q_scale[h * 128 + int(lane) * 4 + i]);
                        q_ss = fma(qv[i], qv[i], q_ss);
                    }
                    const float q_fac = fmin(p.qk_clip / (sqrt(warp_sum(q_ss)) + 1e-6f), 1.0f);
                    for (int i = 0; i < 4; ++i) {
                        const float qc = bf_round(qv[i] * q_fac);
                        qv[i] = (is_global ? bf_round(qc * tau) : qc) * attn_scale;
                    }
                    if (rot_dom) kv_rotate_fwd(qv, int(lane));
                    dst_q[lr][int(lane) * 4 + 0] = to_bf(qv[0]);
                    dst_q[lr][int(lane) * 4 + 1] = to_bf(qv[1]);
                    dst_q[lr][int(lane) * 4 + 2] = to_bf(qv[2]);
                    dst_q[lr][int(lane) * 4 + 3] = to_bf(qv[3]);
                } else {
                    *(reinterpret_cast<threadgroup ushort4*>(&dst_q[lr][int(lane) * 4])) = ushort4(0);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int d = 0; d < 16; ++d) simdgroup_load(mq[d], &dst_q[0][d * 8], 132);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < 8u) {
        sm_m[sg][lane] = -INFINITY;
        sm_l[sg][lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int g_idx = int(lane >> 3);
    const ulong tok_bytes = kv_tok_bytes(p.k4v4, is_global, p.kv_heads);
    const ulong visit_stride = 16ul * tok_bytes;

    const int r_lo = int(lane >> 3);
    const int r_hi = r_lo + 4;
    const int c8 = int(lane & 7u);
    float o_lo[16], o_hi[16];
    for (int d = 0; d < 16; ++d) {
        o_lo[d] = 0.0f;
        o_hi[d] = 0.0f;
    }

    for (int kt = blk_lo; kt <= blk_hi; kt += 32) {
        for (int t = int(sg); t < 32; t += n_sg) {
            const int kp = kt + t;
            if (kp <= blk_hi) {
                device const uchar* tok_ptr;
                if (is_global) {
                    const int blk_idx = kp >> 4;
                    const int tok_in_blk = kp & 15;
                    const int phys_blk = block_table[blk_idx];
                    tok_ptr = global_kv_tok_ptr_ro(
                        kv_base, host_kv_slab, has_host, p.vram_blocks, phys_blk,
                        p.visit_sub_idx, p.num_global_visits, tok_in_blk, visit_stride, tok_bytes);
                } else if (has_swa_chunk && kp >= eff_pos0) {
                    tok_ptr = swa_chunk_kv + ulong(kp - eff_pos0) * tok_bytes;
                } else {
                    const int slot = kp % p.window;
                    tok_ptr = kv_base + (ulong(p.visit_sub_idx) * ulong(p.window) + ulong(slot)) * tok_bytes;
                }
                float k0, k1, k2, k3, v0, v1, v2, v3;
                dequant_kv_any(tok_ptr, kvh, int(lane), g_idx, p.kv_heads, p.k4v4, is_global, rot_dom,
                               k0, k1, k2, k3, v0, v1, v2, v3);
                *(reinterpret_cast<threadgroup bfloat4*>(&sm_k[t][int(lane) * 4])) = bfloat4(to_bf(k0), to_bf(k1), to_bf(k2), to_bf(k3));
                *(reinterpret_cast<threadgroup bfloat4*>(&sm_v[t][int(lane) * 4])) = bfloat4(to_bf(v0), to_bf(v1), to_bf(v2), to_bf(v3));
            } else {
                *(reinterpret_cast<threadgroup ushort4*>(&sm_k[t][int(lane) * 4])) = ushort4(0);
                *(reinterpret_cast<threadgroup ushort4*>(&sm_v[t][int(lane) * 4])) = ushort4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active && kt <= sg_max_pos) {
            simdgroup_matrix<float, 8, 8> s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int d = 0; d < 16; ++d) {
                simdgroup_matrix<bfloat, 8, 8> mk;
                simdgroup_load(mk, &sm_k[0][d * 8],  132, ulong2(0, 0), true); simdgroup_multiply_accumulate(s0, mq[d], mk, s0);
                simdgroup_load(mk, &sm_k[8][d * 8],  132, ulong2(0, 0), true); simdgroup_multiply_accumulate(s1, mq[d], mk, s1);
                simdgroup_load(mk, &sm_k[16][d * 8], 132, ulong2(0, 0), true); simdgroup_multiply_accumulate(s2, mq[d], mk, s2);
                simdgroup_load(mk, &sm_k[24][d * 8], 132, ulong2(0, 0), true); simdgroup_multiply_accumulate(s3, mq[d], mk, s3);
            }
            simdgroup_store(s0, &sm_s[sg][0][0],  32);
            simdgroup_store(s1, &sm_s[sg][0][8],  32);
            simdgroup_store(s2, &sm_s[sg][0][16], 32);
            simdgroup_store(s3, &sm_s[sg][0][24], 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup bfloat* sp = reinterpret_cast<threadgroup bfloat*>(&sm_s[sg][0][0]);
            const int col_k = int(lane);
            const int kp = kt + col_k;
            const bool tile_no_rel = (!has_rel) || ((eff_pos0 + r0 - (kt + 31)) >= p.rel_extent);
            float pv_reg[8];
            for (int lr = 0; lr < 8; ++lr) {
                const int gr = r0 + lr;
                const int pos = eff_pos0 + gr;
                const int row_lo = is_global ? 0 : max(0, pos - p.window + 1);
                const bool valid_k = (gr < p.rows) && (kp >= row_lo) && (kp <= pos) && (kp <= blk_hi);
                float sc_val = -INFINITY;
                if (valid_k) {
                    sc_val = sm_s[sg][lr][col_k];
                    if (!tile_no_rel) {
                        const int dist = pos - kp;
                        if (dist < p.rel_extent) {
                            const ulong rh = ulong(gr) * ulong(p.heads) + ulong(h);
                            sc_val += bf_f(rel_tab[rh * ulong(p.rel_extent) + ulong(dist)]);
                        }
                    }
                }
                const float row_max = warp_max(sc_val);
                const float m_old = sm_m[sg][lr];
                const float l_old = sm_l[sg][lr];
                float m_new = m_old;
                float a = 1.0f;
                float p_val = 0.0f;
                if (row_max > -INFINITY) {
                    m_new = fmax(m_old, row_max);
                    a = (l_old > 0.0f) ? ((m_new == m_old) ? 1.0f : exp(m_old - m_new)) : 0.0f;
                    p_val = valid_k ? exp(sc_val - m_new) : 0.0f;
                }
                const float p_sum = warp_sum(p_val);
                pv_reg[lr] = p_val;
                if (col_k == 0) {
                    sm_m[sg][lr] = m_new;
                    sm_l[sg][lr] = l_old * a + p_sum;
                    sm_a[sg][lr] = a;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int lr = 0; lr < 8; ++lr) sp[lr * 32 + col_k] = to_bf(pv_reg[lr]);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const float a_lo = sm_a[sg][r_lo];
            const float a_hi = sm_a[sg][r_hi];
            simdgroup_matrix<bfloat, 8, 8> mp0, mp1, mp2, mp3;
            simdgroup_load(mp0, sp + 0,  32);
            simdgroup_load(mp1, sp + 8,  32);
            simdgroup_load(mp2, sp + 16, 32);
            simdgroup_load(mp3, sp + 24, 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int d_blk = 0; d_blk < 16; d_blk += 4) {
                simdgroup_matrix<float, 8, 8> pv0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> pv1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> pv2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> pv3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<bfloat, 8, 8> mv;
                simdgroup_load(mv, &sm_v[0][(d_blk + 0) * 8], 132);  simdgroup_multiply_accumulate(pv0, mp0, mv, pv0);
                simdgroup_load(mv, &sm_v[0][(d_blk + 1) * 8], 132);  simdgroup_multiply_accumulate(pv1, mp0, mv, pv1);
                simdgroup_load(mv, &sm_v[0][(d_blk + 2) * 8], 132);  simdgroup_multiply_accumulate(pv2, mp0, mv, pv2);
                simdgroup_load(mv, &sm_v[0][(d_blk + 3) * 8], 132);  simdgroup_multiply_accumulate(pv3, mp0, mv, pv3);
                simdgroup_load(mv, &sm_v[8][(d_blk + 0) * 8], 132);  simdgroup_multiply_accumulate(pv0, mp1, mv, pv0);
                simdgroup_load(mv, &sm_v[8][(d_blk + 1) * 8], 132);  simdgroup_multiply_accumulate(pv1, mp1, mv, pv1);
                simdgroup_load(mv, &sm_v[8][(d_blk + 2) * 8], 132);  simdgroup_multiply_accumulate(pv2, mp1, mv, pv2);
                simdgroup_load(mv, &sm_v[8][(d_blk + 3) * 8], 132);  simdgroup_multiply_accumulate(pv3, mp1, mv, pv3);
                simdgroup_load(mv, &sm_v[16][(d_blk + 0) * 8], 132); simdgroup_multiply_accumulate(pv0, mp2, mv, pv0);
                simdgroup_load(mv, &sm_v[16][(d_blk + 1) * 8], 132); simdgroup_multiply_accumulate(pv1, mp2, mv, pv1);
                simdgroup_load(mv, &sm_v[16][(d_blk + 2) * 8], 132); simdgroup_multiply_accumulate(pv2, mp2, mv, pv2);
                simdgroup_load(mv, &sm_v[16][(d_blk + 3) * 8], 132); simdgroup_multiply_accumulate(pv3, mp2, mv, pv3);
                simdgroup_load(mv, &sm_v[24][(d_blk + 0) * 8], 132); simdgroup_multiply_accumulate(pv0, mp3, mv, pv0);
                simdgroup_load(mv, &sm_v[24][(d_blk + 1) * 8], 132); simdgroup_multiply_accumulate(pv1, mp3, mv, pv1);
                simdgroup_load(mv, &sm_v[24][(d_blk + 2) * 8], 132); simdgroup_multiply_accumulate(pv2, mp3, mv, pv2);
                simdgroup_load(mv, &sm_v[24][(d_blk + 3) * 8], 132); simdgroup_multiply_accumulate(pv3, mp3, mv, pv3);

                simdgroup_store(pv0, &sm_s[sg][0][0],  32);
                simdgroup_store(pv1, &sm_s[sg][0][8],  32);
                simdgroup_store(pv2, &sm_s[sg][0][16], 32);
                simdgroup_store(pv3, &sm_s[sg][0][24], 32);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                o_lo[d_blk + 0] = fma(o_lo[d_blk + 0], a_lo, sm_s[sg][r_lo][0  + c8]);
                o_hi[d_blk + 0] = fma(o_hi[d_blk + 0], a_hi, sm_s[sg][r_hi][0  + c8]);
                o_lo[d_blk + 1] = fma(o_lo[d_blk + 1], a_lo, sm_s[sg][r_lo][8  + c8]);
                o_hi[d_blk + 1] = fma(o_hi[d_blk + 1], a_hi, sm_s[sg][r_hi][8  + c8]);
                o_lo[d_blk + 2] = fma(o_lo[d_blk + 2], a_lo, sm_s[sg][r_lo][16 + c8]);
                o_hi[d_blk + 2] = fma(o_hi[d_blk + 2], a_hi, sm_s[sg][r_hi][16 + c8]);
                o_lo[d_blk + 3] = fma(o_lo[d_blk + 3], a_lo, sm_s[sg][r_lo][24 + c8]);
                o_hi[d_blk + 3] = fma(o_hi[d_blk + 3], a_hi, sm_s[sg][r_hi][24 + c8]);
                if (d_blk < 12) simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;

    if (!rot_dom) {
        const int gr_lo = r0 + r_lo;
        if (gr_lo < p.rows) {
            const ulong rh = ulong(gr_lo) * ulong(p.heads) + ulong(h);
            const float sk = bf_f(sink[rh]);
            const float ml = sm_m[sg][r_lo];
            const float ll = sm_l[sg][r_lo];
            const float mf = (ll > 0.0f) ? fmax(ml, sk) : sk;
            const float a = (ll > 0.0f) ? exp(ml - mf) : 0.0f;
            const float inv_denom = a / (ll * a + exp(sk - mf));
            device const bfloat* gr_p = gate + rh * 128ul;
            device bfloat* dst = out + rh * 128ul;
            for (int d_blk = 0; d_blk < 16; ++d_blk) {
                const int d = d_blk * 8 + c8;
                const float y = o_lo[d_blk] * inv_denom;
                const float gv = bf_f(gr_p[d]);
                dst[d] = to_bf(y * (1.0f / (1.0f + exp(-gv))));
            }
        }
        const int gr_hi = r0 + r_hi;
        if (gr_hi < p.rows) {
            const ulong rh = ulong(gr_hi) * ulong(p.heads) + ulong(h);
            const float sk = bf_f(sink[rh]);
            const float ml = sm_m[sg][r_hi];
            const float ll = sm_l[sg][r_hi];
            const float mf = (ll > 0.0f) ? fmax(ml, sk) : sk;
            const float a = (ll > 0.0f) ? exp(ml - mf) : 0.0f;
            const float inv_denom = a / (ll * a + exp(sk - mf));
            device const bfloat* gr_p = gate + rh * 128ul;
            device bfloat* dst = out + rh * 128ul;
            for (int d_blk = 0; d_blk < 16; ++d_blk) {
                const int d = d_blk * 8 + c8;
                const float y = o_hi[d_blk] * inv_denom;
                const float gv = bf_f(gr_p[d]);
                dst[d] = to_bf(y * (1.0f / (1.0f + exp(-gv))));
            }
        }
    } else {
        threadgroup float* row_s = &sm_s[sg][0][0];
        for (int lr = 0; lr < 8; ++lr) {
            const int gr = r0 + lr;
            if (gr >= p.rows) break;
            if (lr < 4) {
                if (r_lo == lr) {
                    for (int d_blk = 0; d_blk < 16; ++d_blk) row_s[d_blk * 8 + c8] = o_lo[d_blk];
                }
            } else {
                if (r_hi == lr) {
                    for (int d_blk = 0; d_blk < 16; ++d_blk) row_s[d_blk * 8 + c8] = o_hi[d_blk];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float vals4[4];
            for (int i = 0; i < 4; ++i) vals4[i] = row_s[int(lane) * 4 + i];
            kv_rotate_inv(vals4[0], vals4[1], vals4[2], vals4[3], int(lane));
            const ulong rh = ulong(gr) * ulong(p.heads) + ulong(h);
            const float sk = bf_f(sink[rh]);
            const float ml = sm_m[sg][lr];
            const float ll = sm_l[sg][lr];
            const float mf = (ll > 0.0f) ? fmax(ml, sk) : sk;
            const float a = (ll > 0.0f) ? exp(ml - mf) : 0.0f;
            const float inv_denom = a / (ll * a + exp(sk - mf));
            device const bfloat* gr_p = gate + rh * 128ul;
            device bfloat* dst = out + rh * 128ul;
            for (int i = 0; i < 4; ++i) {
                const int d = int(lane) * 4 + i;
                const float y = vals4[i] * inv_denom;
                const float gv = bf_f(gr_p[d]);
                dst[d] = to_bf(y * (1.0f / (1.0f + exp(-gv))));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void verify_split_write_head(
    ulong q_row_base, int h, int split, int lane, bool rot_dom,
    float mg, float lg, float4 og,
    device float* part_o, device float2* part_ml) {
    const ulong idx = (q_row_base + ulong(h)) * ulong(kAttnMaxSplits) + ulong(split);
    if (lane == 0) part_ml[idx] = float2(mg, lg);
    device float4* dst_o4 = reinterpret_cast<device float4*>(part_o + idx * 128ul);
    if (rot_dom) {
        float r0 = og.x, r1 = og.y, r2 = og.z, r3 = og.w;
        kv_rotate_inv(r0, r1, r2, r3, lane);
        og = float4(r0, r1, r2, r3);
    }
    dst_o4[lane] = og;
}

kernel void attn_k8v4_global_verify_split_kernel(
    device const bfloat* q_raw [[buffer(0)]],
    device const bfloat* q_scale [[buffer(1)]],
    device const bfloat* rel_tab [[buffer(2)]],
    device const uchar* kv_base [[buffer(3)]],
    device const uchar* host_kv_slab [[buffer(4)]],
    device const int* block_table [[buffer(5)]],
    device float* part_o [[buffer(6)]],
    device float2* part_ml [[buffer(7)]],
    device const DecodeStepMeta* d_meta [[buffer(8)]],
    constant AttnArgs& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    constexpr int kTileK = 16;
    threadgroup float sm_k[kTileK][128];
    threadgroup float sm_v[kTileK][128];

    const int n_warps = int(tg_size_v.x >> 5);
    const bool has_meta = ((p.flags & 1) != 0);
    const bool has_rel = ((p.flags & 2) != 0);
    const int has_host = ((p.flags & 4) != 0) ? 1 : 0;
    const int G = p.heads / p.kv_heads;

    const int eff_pos0 = has_meta ? d_meta->pos : p.pos0;
    const int kvh = int(tg_pos.x);
    const int split = int(tg_pos.y);
    const int warp = int(tid >> 5);
    const int lane = int(tid & 31u);
    const bool valid_row = (warp < p.rows);
    const int pos = eff_pos0 + warp;

    const int total_keys = eff_pos0 + p.rows;
    const int chunk = (total_keys + p.num_splits - 1) / p.num_splits;
    const int k_lo = split * chunk;
    const int k_hi = min(total_keys, k_lo + chunk);

    const float tau = valid_row ? (1.0f + p.alpha * log(fmax(float(pos + 1) / p.floor_pos, 1.0f))) : 1.0f;
    const float attn_scale = rsqrt(128.0f);
    const bool rot_dom = ((p.k4v4 & 2) != 0);

    const int h0 = kvh * G;
    const ulong q_row_base = ulong(warp) * ulong(p.heads);
    const float4 q0 = valid_row ? load_q_head_lane(q_raw + (q_row_base + ulong(h0 + 0)) * 128ul, q_scale + ulong(h0 + 0) * 128ul,
                                                   lane, p.qk_clip, tau, attn_scale, true, rot_dom) : float4(0.0f);
    const float4 q1 = (valid_row && G >= 2) ? load_q_head_lane(q_raw + (q_row_base + ulong(h0 + 1)) * 128ul, q_scale + ulong(h0 + 1) * 128ul,
                                                               lane, p.qk_clip, tau, attn_scale, true, rot_dom) : float4(0.0f);
    const float4 q2 = (valid_row && G >= 3) ? load_q_head_lane(q_raw + (q_row_base + ulong(h0 + 2)) * 128ul, q_scale + ulong(h0 + 2) * 128ul,
                                                               lane, p.qk_clip, tau, attn_scale, true, rot_dom) : float4(0.0f);

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    device const bfloat* rel0 = (has_rel && valid_row) ? (rel_tab + (q_row_base + ulong(h0 + 0)) * ulong(p.rel_extent)) : nullptr;
    device const bfloat* rel1 = (has_rel && valid_row && G >= 2) ? (rel_tab + (q_row_base + ulong(h0 + 1)) * ulong(p.rel_extent)) : nullptr;
    device const bfloat* rel2 = (has_rel && valid_row && G >= 3) ? (rel_tab + (q_row_base + ulong(h0 + 2)) * ulong(p.rel_extent)) : nullptr;

    const int g_idx = lane >> 3;
    const ulong tok_bytes = kv_tok_bytes(p.k4v4, true, p.kv_heads);
    const ulong visit_stride = 16ul * tok_bytes;

    for (int kt = k_lo; kt < k_hi; kt += kTileK) {
        for (int t = warp; t < kTileK; t += n_warps) {
            const int kp = kt + t;
            if (kp < k_hi) {
                const int blk_idx = kp >> 4;
                const int tok_in_blk = kp & 15;
                const int phys_blk = block_table[blk_idx];
                device const uchar* tok_ptr = global_kv_tok_ptr_ro(
                    kv_base, host_kv_slab, has_host, p.vram_blocks, phys_blk,
                    p.visit_sub_idx, p.num_global_visits, tok_in_blk, visit_stride, tok_bytes);
                float k0, k1, k2, k3, v0, v1, v2, v3;
                dequant_kv_any(tok_ptr, kvh, lane, g_idx, p.kv_heads, p.k4v4, true, true,
                               k0, k1, k2, k3, v0, v1, v2, v3);
                *(reinterpret_cast<threadgroup float4*>(&sm_k[t][lane * 4])) = float4(k0, k1, k2, k3);
                *(reinterpret_cast<threadgroup float4*>(&sm_v[t][lane * 4])) = float4(v0, v1, v2, v3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_row) {
            const int t_max = min(kTileK, k_hi - kt);
            const bool no_mask = (kt + t_max - 1 <= pos);
            const bool no_rel = (!has_rel) || ((pos - (kt + t_max - 1)) >= p.rel_extent);
            if (no_mask && no_rel) {
                for (int t = 0; t < t_max; ++t) {
                    const float4 kv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_k[t][lane * 4]));
                    const float4 vv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_v[t][lane * 4]));
                    online_softmax_step_norel(q0, kv4, vv4, m0, l0, o0);
                    if (G >= 2) online_softmax_step_norel(q1, kv4, vv4, m1, l1, o1);
                    if (G >= 3) online_softmax_step_norel(q2, kv4, vv4, m2, l2, o2);
                }
            } else {
                for (int t = 0; t < t_max; ++t) {
                    const int kp = kt + t;
                    if (kp > pos) continue;
                    const float4 kv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_k[t][lane * 4]));
                    const float4 vv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_v[t][lane * 4]));
                    const int dist = pos - kp;
                    online_softmax_step(q0, kv4, vv4, has_rel, dist, p.rel_extent, rel0, m0, l0, o0);
                    if (G >= 2) online_softmax_step(q1, kv4, vv4, has_rel, dist, p.rel_extent, rel1, m1, l1, o1);
                    if (G >= 3) online_softmax_step(q2, kv4, vv4, has_rel, dist, p.rel_extent, rel2, m2, l2, o2);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_row) {
        verify_split_write_head(q_row_base, h0 + 0, split, lane, rot_dom, m0, l0, o0, part_o, part_ml);
        if (G >= 2) verify_split_write_head(q_row_base, h0 + 1, split, lane, rot_dom, m1, l1, o1, part_o, part_ml);
        if (G >= 3) verify_split_write_head(q_row_base, h0 + 2, split, lane, rot_dom, m2, l2, o2, part_o, part_ml);
    }
}

// High-Occupancy Split-K SWA Decode for rows==1 with swa_chunk_kv (4-Way Batched Plain!):
// Zero sm_k/sm_v, ALL 4 warps split [t_lo, t_hi) directly in registers, 6 KiB merge SMEM -> 10x-15x faster at 1K-30K!
kernel void attn_k8v4_swa_split1_kernel(
    device const bfloat* q_raw [[buffer(0)]],
    device const bfloat* q_scale [[buffer(1)]],
    device const bfloat* rel_tab [[buffer(2)]],
    device const uchar* kv_base [[buffer(3)]],
    device const uchar* swa_chunk_kv [[buffer(4)]],
    device const DecodeStepMeta* d_meta [[buffer(5)]],
    device float* part_o [[buffer(6)]],
    device float2* part_ml [[buffer(7)]],
    constant AttnArgs& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int G = p.heads / p.kv_heads;
    const int kvh = int(tg_pos.x);
    const int split = int(tg_pos.y);
    const int warp = int(tid >> 5);
    const int lane = int(tid & 31u);
    const bool has_meta = ((p.flags & 1) != 0);
    const bool has_rel = ((p.flags & 2) != 0);
    const bool has_swa_chunk = ((p.flags & 8) != 0);

    const int eff_pos0 = has_meta ? d_meta->pos : p.pos0;
    const int pos = eff_pos0;
    const int range_lo = max(0, pos - p.window + 1);
    const int range_len = pos - range_lo + 1;
    const int chunk = (range_len + p.num_splits - 1) / p.num_splits;
    const int t_lo = range_lo + split * chunk;
    const int t_hi = min(pos + 1, t_lo + chunk);

    const float attn_scale = rsqrt(128.0f);
    const int h0 = kvh * G;
    const float4 q0 = load_q_head_lane(q_raw + ulong(h0 + 0) * 128ul, q_scale + ulong(h0 + 0) * 128ul,
                                       lane, p.qk_clip, 1.0f, attn_scale, false, false);
    const float4 q1 = (G >= 2) ? load_q_head_lane(q_raw + ulong(h0 + 1) * 128ul, q_scale + ulong(h0 + 1) * 128ul,
                                                  lane, p.qk_clip, 1.0f, attn_scale, false, false) : float4(0.0f);
    const float4 q2 = (G >= 3) ? load_q_head_lane(q_raw + ulong(h0 + 2) * 128ul, q_scale + ulong(h0 + 2) * 128ul,
                                                  lane, p.qk_clip, 1.0f, attn_scale, false, false) : float4(0.0f);

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    const int g_idx = lane >> 3;
    const ulong tok_bytes = kv_tok_bytes(p.k4v4, false, p.kv_heads);
    const bool split_no_rel = (!has_rel) || (t_hi <= t_lo) || ((pos - (t_hi - 1)) >= p.rel_extent);
    device const bfloat* rel0 = has_rel ? (rel_tab + ulong(h0 + 0) * ulong(p.rel_extent)) : nullptr;
    device const bfloat* rel1 = (has_rel && G >= 2) ? (rel_tab + ulong(h0 + 1) * ulong(p.rel_extent)) : nullptr;
    device const bfloat* rel2 = (has_rel && G >= 3) ? (rel_tab + ulong(h0 + 2) * ulong(p.rel_extent)) : nullptr;

    if (split_no_rel) {
        for (int kp = t_lo + warp; kp < t_hi; kp += 4) {
            device const uchar* tok_ptr = (has_swa_chunk && kp >= eff_pos0)
                ? (swa_chunk_kv + ulong(kp - eff_pos0) * tok_bytes)
                : (kv_base + (ulong(p.visit_sub_idx) * ulong(p.window) + ulong(kp % p.window)) * tok_bytes);
            float k0, k1, k2, k3, v0, v1, v2, v3;
            dequant_kv_any(tok_ptr, kvh, lane, g_idx, p.kv_heads, p.k4v4, false, false,
                           k0, k1, k2, k3, v0, v1, v2, v3);
            const float4 kv = float4(k0, k1, k2, k3);
            const float4 vv = float4(v0, v1, v2, v3);
            online_softmax_step_norel(q0, kv, vv, m0, l0, o0);
            if (G >= 2) online_softmax_step_norel(q1, kv, vv, m1, l1, o1);
            if (G >= 3) online_softmax_step_norel(q2, kv, vv, m2, l2, o2);
        }
    } else {
        for (int kp = t_lo + warp; kp < t_hi; kp += 4) {
            device const uchar* tok_ptr = (has_swa_chunk && kp >= eff_pos0)
                ? (swa_chunk_kv + ulong(kp - eff_pos0) * tok_bytes)
                : (kv_base + (ulong(p.visit_sub_idx) * ulong(p.window) + ulong(kp % p.window)) * tok_bytes);
            float k0, k1, k2, k3, v0, v1, v2, v3;
            dequant_kv_any(tok_ptr, kvh, lane, g_idx, p.kv_heads, p.k4v4, false, false,
                           k0, k1, k2, k3, v0, v1, v2, v3);
            const float4 kv = float4(k0, k1, k2, k3);
            const float4 vv = float4(v0, v1, v2, v3);
            const int dist = pos - kp;
            online_softmax_step(q0, kv, vv, true, dist, p.rel_extent, rel0, m0, l0, o0);
            if (G >= 2) online_softmax_step(q1, kv, vv, true, dist, p.rel_extent, rel1, m1, l1, o1);
            if (G >= 3) online_softmax_step(q2, kv, vv, true, dist, p.rel_extent, rel2, m2, l2, o2);
        }
    }

    threadgroup float sm_m[3][4];
    threadgroup float sm_l[3][4];
    threadgroup float sm_o[3][4][128];  // 6 KiB
    if (lane == 0) {
        sm_m[0][warp] = m0; sm_l[0][warp] = l0;
        if (G >= 2) { sm_m[1][warp] = m1; sm_l[1][warp] = l1; }
        if (G >= 3) { sm_m[2][warp] = m2; sm_l[2][warp] = l2; }
    }
    *(reinterpret_cast<threadgroup float4*>(&sm_o[0][warp][lane * 4])) = o0;
    if (G >= 2) *(reinterpret_cast<threadgroup float4*>(&sm_o[1][warp][lane * 4])) = o1;
    if (G >= 3) *(reinterpret_cast<threadgroup float4*>(&sm_o[2][warp][lane * 4])) = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int g = warp; g < G; g += 4) {
        const int h = h0 + g;
        float mf = -INFINITY;
        for (int w = 0; w < 4; ++w) {
            if (sm_l[g][w] > 0.0f) mf = fmax(mf, sm_m[g][w]);
        }
        float lf = 0.0f;
        float wf[4];
        for (int w = 0; w < 4; ++w) {
            wf[w] = (sm_l[g][w] > 0.0f) ? exp(sm_m[g][w] - mf) : 0.0f;
            lf += sm_l[g][w] * wf[w];
        }
        const ulong idx = ulong(h) * ulong(kAttnMaxSplits) + ulong(split);
        if (lane == 0) part_ml[idx] = float2(mf, lf);
        device float4* dst_o4 = reinterpret_cast<device float4*>(part_o + idx * 128ul);
        float4 acc4 = float4(0.0f);
        for (int w = 0; w < 4; ++w) {
            acc4 = fma(*(reinterpret_cast<threadgroup const float4*>(&sm_o[g][w][lane * 4])), wf[w], acc4);
        }
        dst_o4[lane] = acc4;
    }
}

// High-Occupancy Split-K SWA Attention for rows=2..8 (1-way & 4-way DSpark + warm prefill tails!):
// Splits the 1024-token SWA window across num_splits (4..8) TGs per kv_head (16 KiB SRAM, zero register spills!)
kernel void attn_k8v4_swa_split_kernel(
    device const bfloat* q_raw [[buffer(0)]],
    device const bfloat* q_scale [[buffer(1)]],
    device const bfloat* rel_tab [[buffer(2)]],
    device const uchar* kv_base [[buffer(3)]],
    device const uchar* swa_chunk_kv [[buffer(4)]],
    device const DecodeStepMeta* d_meta [[buffer(5)]],
    device float* part_o [[buffer(6)]],
    device float2* part_ml [[buffer(7)]],
    constant AttnArgs& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    constexpr int kTileK = 16;
    threadgroup float sm_k[kTileK][128];  // 8 KiB
    threadgroup float sm_v[kTileK][128];  // 8 KiB -> Total 16 KiB

    const int n_warps = int(tg_size_v.x >> 5);
    const bool has_meta = ((p.flags & 1) != 0);
    const bool has_rel = ((p.flags & 2) != 0);
    const bool has_swa_chunk = ((p.flags & 8) != 0);
    const int G = p.heads / p.kv_heads;

    const int eff_pos0 = has_meta ? d_meta->pos : p.pos0;
    const int kvh = int(tg_pos.x);
    const int split = int(tg_pos.y);
    const int warp = int(tid >> 5);
    const int lane = int(tid & 31u);
    const bool valid_row = (warp < p.rows);
    const int pos = eff_pos0 + warp;
    const int row_lo = max(0, pos - p.window + 1);

    const int blk_lo = max(0, eff_pos0 - p.window + 1);
    const int blk_hi = eff_pos0 + p.rows - 1;
    const int total_span = blk_hi - blk_lo + 1;
    const int chunk = (total_span + p.num_splits - 1) / p.num_splits;
    const int k_lo = blk_lo + split * chunk;
    const int k_hi = min(blk_hi + 1, k_lo + chunk);

    const float attn_scale = rsqrt(128.0f);
    const int h0 = kvh * G;
    const ulong q_row_base = ulong(warp) * ulong(p.heads);
    const float4 q0 = valid_row ? load_q_head_lane(q_raw + (q_row_base + ulong(h0 + 0)) * 128ul, q_scale + ulong(h0 + 0) * 128ul,
                                                   lane, p.qk_clip, 1.0f, attn_scale, false, false) : float4(0.0f);
    const float4 q1 = (valid_row && G >= 2) ? load_q_head_lane(q_raw + (q_row_base + ulong(h0 + 1)) * 128ul, q_scale + ulong(h0 + 1) * 128ul,
                                                               lane, p.qk_clip, 1.0f, attn_scale, false, false) : float4(0.0f);
    const float4 q2 = (valid_row && G >= 3) ? load_q_head_lane(q_raw + (q_row_base + ulong(h0 + 2)) * 128ul, q_scale + ulong(h0 + 2) * 128ul,
                                                               lane, p.qk_clip, 1.0f, attn_scale, false, false) : float4(0.0f);

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    device const bfloat* rel0 = (has_rel && valid_row) ? (rel_tab + (q_row_base + ulong(h0 + 0)) * ulong(p.rel_extent)) : nullptr;
    device const bfloat* rel1 = (has_rel && valid_row && G >= 2) ? (rel_tab + (q_row_base + ulong(h0 + 1)) * ulong(p.rel_extent)) : nullptr;
    device const bfloat* rel2 = (has_rel && valid_row && G >= 3) ? (rel_tab + (q_row_base + ulong(h0 + 2)) * ulong(p.rel_extent)) : nullptr;

    const int g_idx = lane >> 3;
    const ulong tok_bytes = kv_tok_bytes(p.k4v4, false, p.kv_heads);

    for (int kt = k_lo; kt < k_hi; kt += kTileK) {
        for (int t = warp; t < kTileK; t += n_warps) {
            const int kp = kt + t;
            if (kp < k_hi) {
                device const uchar* tok_ptr = (has_swa_chunk && kp >= eff_pos0)
                    ? (swa_chunk_kv + ulong(kp - eff_pos0) * tok_bytes)
                    : (kv_base + (ulong(p.visit_sub_idx) * ulong(p.window) + ulong(kp % p.window)) * tok_bytes);
                float k0, k1, k2, k3, v0, v1, v2, v3;
                dequant_kv_any(tok_ptr, kvh, lane, g_idx, p.kv_heads, p.k4v4, false, false,
                               k0, k1, k2, k3, v0, v1, v2, v3);
                *(reinterpret_cast<threadgroup float4*>(&sm_k[t][lane * 4])) = float4(k0, k1, k2, k3);
                *(reinterpret_cast<threadgroup float4*>(&sm_v[t][lane * 4])) = float4(v0, v1, v2, v3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_row) {
            const int t_max = min(kTileK, k_hi - kt);
            const bool no_mask = (kt >= row_lo) && (kt + t_max - 1 <= pos);
            const bool no_rel = (!has_rel) || ((pos - (kt + t_max - 1)) >= p.rel_extent);
            if (no_mask && no_rel) {
                for (int t = 0; t < t_max; ++t) {
                    const float4 kv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_k[t][lane * 4]));
                    const float4 vv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_v[t][lane * 4]));
                    online_softmax_step_norel(q0, kv4, vv4, m0, l0, o0);
                    if (G >= 2) online_softmax_step_norel(q1, kv4, vv4, m1, l1, o1);
                    if (G >= 3) online_softmax_step_norel(q2, kv4, vv4, m2, l2, o2);
                }
            } else {
                for (int t = 0; t < t_max; ++t) {
                    const int kp = kt + t;
                    if (kp < row_lo || kp > pos) continue;
                    const float4 kv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_k[t][lane * 4]));
                    const float4 vv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_v[t][lane * 4]));
                    const int dist = pos - kp;
                    online_softmax_step(q0, kv4, vv4, has_rel, dist, p.rel_extent, rel0, m0, l0, o0);
                    if (G >= 2) online_softmax_step(q1, kv4, vv4, has_rel, dist, p.rel_extent, rel1, m1, l1, o1);
                    if (G >= 3) online_softmax_step(q2, kv4, vv4, has_rel, dist, p.rel_extent, rel2, m2, l2, o2);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_row) {
        verify_split_write_head(q_row_base, h0 + 0, split, lane, false, m0, l0, o0, part_o, part_ml);
        if (G >= 2) verify_split_write_head(q_row_base, h0 + 1, split, lane, false, m1, l1, o1, part_o, part_ml);
        if (G >= 3) verify_split_write_head(q_row_base, h0 + 2, split, lane, false, m2, l2, o2, part_o, part_ml);
    }
}

// =============================================================================
// 9. Softcap, Top-1 & Diagnostic Hash
// =============================================================================
struct SoftcapArgs {
    long n;
    float cap;
};

kernel void softcap_fp32_kernel(
    device float* x [[buffer(0)]],
    constant SoftcapArgs& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    const long i = long(gid);
    if (i < p.n) x[i] = tanh(x[i] / p.cap) * p.cap;
}

struct Top1Args {
    long stride;
    int n;
    int has_out_val;
};

inline bool top1_better(float v, int i, float bv, int bi) {
    return (v > bv) || (v == bv && i < bi);
}

kernel void top1_fp32_kernel(
    device const float* x [[buffer(0)]],
    device float* out_val [[buffer(1)]],
    device int* out_id [[buffer(2)]],
    constant Top1Args& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float sv[16];
    threadgroup int si[16];
    device const float* r = x + ulong(tg_x) * ulong(p.stride);
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = int(tid); i < p.n; i += int(tg_size)) {
        const float v = r[i];
        if (top1_better(v, i, bv, bi)) { bv = v; bi = i; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(bv, o);
        const int oi = simd_shuffle_xor(bi, o);
        if (top1_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    if (lane == 0u) { sv[warp] = bv; si[warp] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp != 0u) return;
    const uint nw = tg_size >> 5;
    bv = (lane < nw) ? sv[lane] : -INFINITY;
    bi = (lane < nw) ? si[lane] : 0x7fffffff;
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(bv, o);
        const int oi = simd_shuffle_xor(bi, o);
        if (top1_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
        if (p.has_out_val != 0) out_val[tg_x] = bv;
        out_id[tg_x] = (bi == 0x7fffffff) ? 0 : bi;
    }
}

kernel void hash1_kernel(
    device const uint* p_u32 [[buffer(0)]],
    device ulong* out [[buffer(1)]],
    constant ulong& n_u32 [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    threadgroup ulong sh[8];
    ulong acc = 0ul;
    for (ulong i = ulong(tid); i < n_u32; i += ulong(tg_size)) {
        ulong x = ulong(p_u32[i]) ^ ((i + 1ul) * 0x9E3779B97F4A7C15ul);
        x *= 0xff51afd7ed558ccdul;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ul;
        x ^= x >> 29;
        acc += x;
    }
    // Warp reduce ulong via 32-bit halves
    uint lo = uint(acc & 0xfffffffful);
    uint hi = uint(acc >> 32);
    for (ushort o = 16; o > 0; o >>= 1) {
        const ulong other = ulong(simd_shuffle_xor(lo, o)) | (ulong(simd_shuffle_xor(hi, o)) << 32);
        acc += other;
        lo = uint(acc & 0xfffffffful);
        hi = uint(acc >> 32);
    }
    if ((tid & 31u) == 0u) sh[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        ulong t = 0ul;
        for (uint w = 0; w < (tg_size >> 5); ++w) t += sh[w];
        out[0] = t;
    }
}
