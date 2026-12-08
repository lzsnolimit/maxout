#include "ink4060_common.h"

// =============================================================================
// 1. SWA Backup / Restore & ShortConv 3-Tap History Rewind
// =============================================================================
struct SwaRewindArgs {
    int pos0;
    int accepted;
    int count;
    int num_local_visits;
    int window;
    int tok_bytes;
    int has_meta;
};

kernel void swa_backup_slots_kernel(
    device const uchar* swa_rings [[buffer(0)]],
    device uchar* backup_buf [[buffer(1)]],
    device const DecodeStepMeta* d_meta [[buffer(2)]],
    constant SwaRewindArgs& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int lv = int(tg_pos.y);
    const int i = int(tg_pos.x);
    if (lv >= p.num_local_visits || i >= p.count) return;
    const int eff_pos0 = (p.has_meta != 0) ? d_meta->pos : p.pos0;
    const int slot = (eff_pos0 + i) % p.window;
    device const uint* s4 = reinterpret_cast<device const uint*>(
        swa_rings + (ulong(lv) * ulong(p.window) + ulong(slot)) * ulong(p.tok_bytes));
    device uint* d4 = reinterpret_cast<device uint*>(
        backup_buf + (ulong(lv) * ulong(p.count) + ulong(i)) * ulong(p.tok_bytes));
    const int n4 = p.tok_bytes >> 2;
    for (int j = int(tid); j < n4; j += int(tg_size)) d4[j] = s4[j];
}

kernel void swa_restore_slots_kernel(
    device const uchar* backup_buf [[buffer(0)]],
    device uchar* swa_rings [[buffer(1)]],
    constant SwaRewindArgs& p [[buffer(2)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int lv = int(tg_pos.y);
    const int i = p.accepted + int(tg_pos.x);
    if (lv >= p.num_local_visits || i >= p.count) return;
    const int slot = (p.pos0 + i) % p.window;
    device const uint* s4 = reinterpret_cast<device const uint*>(
        backup_buf + (ulong(lv) * ulong(p.count) + ulong(i)) * ulong(p.tok_bytes));
    device uint* d4 = reinterpret_cast<device uint*>(
        swa_rings + (ulong(lv) * ulong(p.window) + ulong(slot)) * ulong(p.tok_bytes));
    const int n4 = p.tok_bytes >> 2;
    for (int j = int(tid); j < n4; j += int(tg_size)) d4[j] = s4[j];
}

struct SconvRewindArgs {
    int accepted;
    int max_count;
    int num_visits;
    int C;
    int kv_width;
};

kernel void sconv_rewind_from_history_kernel(
    device float* conv_state [[buffer(0)]],
    device const float* conv_backup [[buffer(1)]],
    device const bfloat* saved_x [[buffer(2)]],
    constant SconvRewindArgs& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int v = int(tg_pos.y);
    if (v >= p.num_visits) return;
    const int C = p.C;
    const int kv_width = p.kv_width;
    const int total_ch = 2 * C + 2 * kv_width;
    const int idx = int(tg_pos.x) * int(tg_size) + int(tid);
    if (idx >= total_ch) return;

    const ulong st_visit_stride = 3ul * ulong(total_ch);
    const ulong x_visit_stride = ulong(p.max_count) * ulong(total_ch);

    int dim = C;
    ulong st_off = 0ul;
    ulong x_off = 0ul;
    int ch = idx;
    if (idx < C) {
        dim = C; st_off = 0ul; x_off = 0ul; ch = idx;
    } else if (idx < 2 * C) {
        dim = C; st_off = 3ul * ulong(C); x_off = ulong(p.max_count) * ulong(C); ch = idx - C;
    } else if (idx < 2 * C + kv_width) {
        dim = kv_width; st_off = 6ul * ulong(C); x_off = ulong(2 * p.max_count) * ulong(C); ch = idx - 2 * C;
    } else {
        dim = kv_width;
        st_off = 6ul * ulong(C) + 3ul * ulong(kv_width);
        x_off = ulong(2 * p.max_count) * ulong(C) + ulong(p.max_count) * ulong(kv_width);
        ch = idx - 2 * C - kv_width;
    }

    device float* dst = conv_state + ulong(v) * st_visit_stride + st_off;
    device const float* bak = conv_backup + ulong(v) * st_visit_stride + st_off;
    device const bfloat* sx = saved_x + ulong(v) * x_visit_stride + x_off;

    for (int t = 0; t < 3; ++t) {
        const int k = p.accepted + t;
        dst[ulong(t) * ulong(dim) + ulong(ch)] =
            (k < 3) ? bak[ulong(k) * ulong(dim) + ulong(ch)]
                    : bf_f(sx[ulong(k - 3) * ulong(dim) + ulong(ch)]);
    }
}

// =============================================================================
// 2. DSpark Transformer & KV Kernels
// =============================================================================
struct DsparkTapArgs {
    int rows;
    int tap_idx;
    int num_taps;
    int C;
    float eps;
};

kernel void dspark_scatter_tap_kernel(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst_taps [[buffer(1)]],
    constant DsparkTapArgs& p [[buffer(2)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int row = int(tg_pos.y);
    const int c = int(tg_pos.x) * int(tg_size) + int(tid);
    if (row >= p.rows || c >= p.C) return;
    dst_taps[(ulong(row) * ulong(p.num_taps) + ulong(p.tap_idx)) * ulong(p.C) + ulong(c)] =
        src[ulong(row) * ulong(p.C) + ulong(c)];
}

kernel void dspark_mix_rmsnorm_kernel(
    device const bfloat* targets [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant DsparkTapArgs& p [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    const ulong row = ulong(tg_x);
    device const bfloat* row_ptr = targets + row * ulong(p.num_taps) * ulong(p.C);
    float ss = 0.0f;
    for (int c = int(tid); c < p.C; c += int(tg_size)) {
        float m = 0.0f;
        for (int t = 0; t < p.num_taps; ++t) m = fma(bf_f(row_ptr[ulong(t) * ulong(p.C) + ulong(c)]), alpha[t], m);
        ss = fma(m, m, ss);
    }
    const float inv_rms = rsqrt(block_sum_1(ss, sh, tid, tg_size) / float(p.C) + p.eps);
    device bfloat* dst = out + row * ulong(p.C);
    for (int c = int(tid); c < p.C; c += int(tg_size)) {
        float m = 0.0f;
        for (int t = 0; t < p.num_taps; ++t) m = fma(bf_f(row_ptr[ulong(t) * ulong(p.C) + ulong(c)]), alpha[t], m);
        dst[c] = to_bf((m * inv_rms) * bf_f(weight[c]));
    }
}

struct DsparkRopeArgs {
    int pos0;
    int num_q_heads;
    int num_kv_heads;
    int head_dim;
    int has_q;
    int has_meta;
    float rope_theta;
    float eps;
};

kernel void dspark_qk_norm_rope_kernel(
    device bfloat* q_bf16 [[buffer(0)]],
    device bfloat* k_bf16 [[buffer(1)]],
    device const bfloat* q_norm_w [[buffer(2)]],
    device const bfloat* k_norm_w [[buffer(3)]],
    device const DecodeStepMeta* d_meta [[buffer(4)]],
    constant DsparkRopeArgs& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    threadgroup float sh[8];
    const int row = int(tg_pos.x);
    const int h_idx = int(tg_pos.y);
    const int half_d = p.head_dim >> 1;
    if (int(tid) >= half_d) return;

    const bool is_q = (p.has_q != 0) && (h_idx < p.num_q_heads);
    device bfloat* vec = is_q
                             ? (q_bf16 + (ulong(row) * ulong(p.num_q_heads) + ulong(h_idx)) * ulong(p.head_dim))
                             : (k_bf16 + (ulong(row) * ulong(p.num_kv_heads) + ulong((p.has_q != 0) ? (h_idx - p.num_q_heads) : h_idx)) * ulong(p.head_dim));
    device const bfloat* nw = is_q ? q_norm_w : k_norm_w;

    const float v1 = bf_f(vec[tid]);
    const float v2 = bf_f(vec[int(tid) + half_d]);
    const float ss = fma(v1, v1, v2 * v2);
    const float total_ss = block_sum_1(ss, sh, tid, tg_size);
    const float inv = rsqrt(total_ss / float(p.head_dim) + p.eps);

    const float x1 = bf_round((v1 * inv) * bf_f(nw[tid]));
    const float x2 = bf_round((v2 * inv) * bf_f(nw[int(tid) + half_d]));

    const int eff_pos0 = (p.has_meta != 0) ? d_meta->pos : p.pos0;
    const float pos_f = float(eff_pos0 + row);
    const float inv_freq = pow(p.rope_theta, -2.0f * float(tid) / float(p.head_dim));
    const float angle = pos_f * inv_freq;
    float c_val = 0.0f;
    const float s_val = sincos(angle, c_val);

    vec[tid] = to_bf(fma(x1, c_val, -x2 * s_val));
    vec[int(tid) + half_d] = to_bf(fma(x2, c_val, x1 * s_val));
}

kernel void dspark_add_rmsnorm_kernel(
    device const bfloat* x [[buffer(0)]],
    device bfloat* residual [[buffer(1)]],
    device const bfloat* norm_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant DsparkTapArgs& p [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float sh[32];
    const ulong row = ulong(tg_x);
    device const bfloat* xr = x + row * ulong(p.C);
    device bfloat* rr = residual + row * ulong(p.C);
    device bfloat* oo = out + row * ulong(p.C);

    float ss = 0.0f;
    for (int c = int(tid); c < p.C; c += int(tg_size)) {
        const float sum = bf_f(rr[c]) + bf_f(xr[c]);
        ss = fma(sum, sum, ss);
    }
    const float inv = rsqrt(block_sum_1(ss, sh, tid, tg_size) / float(p.C) + p.eps);
    for (int c = int(tid); c < p.C; c += int(tg_size)) {
        const float sum = bf_f(rr[c]) + bf_f(xr[c]);
        rr[c] = to_bf(sum);
        oo[c] = to_bf((sum * inv) * bf_f(norm_w[c]));
    }
}

kernel void dspark_silu_mul_kernel(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant long& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const long i = long(gid);
    if (i >= n) return;
    const float g = bf_f(gate[i]);
    const float u = bf_f(up[i]);
    out[i] = to_bf((g / (1.0f + exp(-g))) * u);
}

struct DsparkKvArgs {
    int pos0;
    int rows;
    int local_idx;
    int window;
    int kv_width;
    int kv_heads;
};

kernel void dspark_kv_write_local_bf16_kernel(
    device const bfloat* k_bf16 [[buffer(0)]],
    device const bfloat* v_bf16 [[buffer(1)]],
    device bfloat* local_ring [[buffer(2)]],
    constant DsparkKvArgs& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int row = int(tg_pos.y);
    const int c = int(tg_pos.x) * int(tg_size) + int(tid);
    if (row >= p.rows || c >= p.kv_width) return;
    const int slot = (p.pos0 + row) % p.window;
    const ulong dst_base = (ulong(p.local_idx) * ulong(p.window) + ulong(slot)) * ulong(2 * p.kv_width);
    local_ring[dst_base + ulong(c)] = k_bf16[ulong(row) * ulong(p.kv_width) + ulong(c)];
    local_ring[dst_base + ulong(p.kv_width) + ulong(c)] = v_bf16[ulong(row) * ulong(p.kv_width) + ulong(c)];
}

kernel void dspark_kv_write_global_q8_kernel(
    device const bfloat* k_bf16 [[buffer(0)]],
    device const bfloat* v_bf16 [[buffer(1)]],
    device uchar* global_kv_slab [[buffer(2)]],
    device const int* block_table [[buffer(3)]],
    constant DsparkKvArgs& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int row = int(tg_pos.x);
    const int kvh = int(tg_pos.y);
    if (row >= p.rows || kvh >= p.kv_heads) return;
    const int grp = int(tid >> 5);
    const int lane = int(tid & 31u);

    const int pos = p.pos0 + row;
    const int blk_idx = pos >> 4;
    const int tok_in_blk = pos & 15;
    const int phys_blk = block_table[blk_idx];

    const ulong tok_bytes = ulong(p.kv_heads) * 144ul;
    const ulong blk_bytes = ulong(kDsparkBlockTokens) * tok_bytes;
    device uchar* tok_ptr = global_kv_slab + ulong(phys_blk) * blk_bytes + ulong(tok_in_blk) * tok_bytes;

    const float kv = bf_f(k_bf16[(ulong(row) * ulong(p.kv_heads) + ulong(kvh)) * 128ul + ulong(tid)]);
    const float vv = bf_f(v_bf16[(ulong(row) * ulong(p.kv_heads) + ulong(kvh)) * 128ul + ulong(tid)]);

    const half k_sc_h = half(warp_max(fabs(kv)) / 7.0f);
    const half v_sc_h = half(warp_max(fabs(vv)) / 7.0f);
    const float k_sc = float(k_sc_h);
    const float v_sc = float(v_sc_h);
    const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
    const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;

    const int qk = clamp(int(rint(kv * k_inv)), -8, 7) + 8;
    const int qv = clamp(int(rint(vv * v_inv)), -8, 7) + 8;
    const int qk_hi = simd_shuffle_down(qk, 1);
    const int qv_hi = simd_shuffle_down(qv, 1);

    const ulong k_sc_off = ulong(p.kv_heads) * 64ul;
    const ulong v_c_off = ulong(p.kv_heads) * 72ul;
    const ulong v_sc_off = ulong(p.kv_heads) * 136ul;

    if ((lane & 1) == 0) {
        tok_ptr[ulong(kvh) * 64ul + ulong(tid >> 1)] = uchar((qk & 0x0f) | ((qk_hi & 0x0f) << 4));
        (tok_ptr + v_c_off)[ulong(kvh) * 64ul + ulong(tid >> 1)] = uchar((qv & 0x0f) | ((qv_hi & 0x0f) << 4));
    }
    if (lane == 0) {
        (reinterpret_cast<device half*>(tok_ptr + k_sc_off))[kvh * 4 + grp] = k_sc_h;
        (reinterpret_cast<device half*>(tok_ptr + v_sc_off))[kvh * 4 + grp] = v_sc_h;
    }
}

struct DsparkAttnArgs {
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

constant float kDsparkLog2e = 1.4426950408889634f;

kernel void dspark_block_attn_split_kernel(
    device const bfloat* q_bf16 [[buffer(0)]],
    device const bfloat* blk_k [[buffer(1)]],
    device const bfloat* blk_v [[buffer(2)]],
    device const uchar* ctx_kv_base [[buffer(3)]],
    device const int* block_table [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    device float2* part_ml [[buffer(6)]],
    device const DecodeStepMeta* d_meta [[buffer(7)]],
    device bfloat* out_bf16 [[buffer(8)]],
    constant DsparkAttnArgs& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr int kTileK = 16;
    threadgroup float sm_k[kTileK][128];   // 8 KiB
    threadgroup float sm_v[kTileK][128];   // 8 KiB
    threadgroup float sm_s[8][3][kTileK];  // 1.5 KiB -> Total 17.5 KiB (32 KiB safe!)

    const int G = p.heads / p.kv_heads;
    const int eff_ctx_start = (p.has_meta != 0) ? d_meta->seq_len : p.ctx_start;
    const int eff_pos0 = (p.has_meta != 0) ? d_meta->pos : p.pos0;
    const int kvh = int(tg_pos.x);
    const int split = int(tg_pos.y);
    const int warp = int(tid >> 5);
    const int lane = int(tid & 31u);
    const bool valid_q = (warp < p.block_size);

    const int ctx_lo = max(eff_ctx_start, (p.is_local != 0) ? max(0, eff_pos0 - p.window) : 0);
    const int ctx_len = max(0, eff_pos0 - ctx_lo);
    const int total_keys = ctx_len + p.block_size;
    const int chunk = (total_keys + p.num_splits - 1) / p.num_splits;
    const int k_lo = split * chunk;
    const int k_hi = min(total_keys, k_lo + chunk);

    const float attn_scale = rsqrt(128.0f);
    const int h0 = kvh * G;
    const ulong q_row_base = ulong(warp) * ulong(p.heads);
    const float4 q0 = valid_q
        ? (float4(*(reinterpret_cast<device const bfloat4*>(q_bf16 + (q_row_base + ulong(h0 + 0)) * 128ul + ulong(lane * 4)))) * attn_scale)
        : float4(0.0f);
    const float4 q1 = (valid_q && G >= 2)
        ? (float4(*(reinterpret_cast<device const bfloat4*>(q_bf16 + (q_row_base + ulong(h0 + 1)) * 128ul + ulong(lane * 4)))) * attn_scale)
        : float4(0.0f);
    const float4 q2 = (valid_q && G >= 3)
        ? (float4(*(reinterpret_cast<device const bfloat4*>(q_bf16 + (q_row_base + ulong(h0 + 2)) * 128ul + ulong(lane * 4)))) * attn_scale)
        : float4(0.0f);

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    const int g_idx = lane >> 3;
    const int kv_width = p.kv_heads * 128;
    const ulong tok_bytes = ulong(p.kv_heads) * 144ul;
    const ulong blk_bytes = ulong(kDsparkBlockTokens) * tok_bytes;
    const ulong k_sc_off = ulong(p.kv_heads) * 64ul;
    const ulong v_c_off = ulong(p.kv_heads) * 72ul;
    const ulong v_sc_off = ulong(p.kv_heads) * 136ul;

    for (int kt = k_lo; kt < k_hi; kt += kTileK) {
        for (int t = warp; t < kTileK; t += 8) {
            const int ki = kt + t;
            if (ki < k_hi) {
                if (ki >= ctx_len) {
                    const int bi = ki - ctx_len;
                    const ulong off = (ulong(bi) * ulong(p.kv_heads) + ulong(kvh)) * 128ul + ulong(lane * 4);
                    *(reinterpret_cast<threadgroup float4*>(&sm_k[t][lane * 4])) =
                        float4(*(reinterpret_cast<device const bfloat4*>(blk_k + off)));
                    *(reinterpret_cast<threadgroup float4*>(&sm_v[t][lane * 4])) =
                        float4(*(reinterpret_cast<device const bfloat4*>(blk_v + off)));
                } else if (p.is_local != 0) {
                    const int kp_pos = ctx_lo + ki;
                    const int slot = kp_pos % p.window;
                    device const bfloat* ring = reinterpret_cast<device const bfloat*>(ctx_kv_base);
                    const ulong base = (ulong(p.local_idx) * ulong(p.window) + ulong(slot)) * ulong(2 * kv_width);
                    *(reinterpret_cast<threadgroup float4*>(&sm_k[t][lane * 4])) =
                        float4(*(reinterpret_cast<device const bfloat4*>(ring + base + ulong(kvh * 128 + lane * 4))));
                    *(reinterpret_cast<threadgroup float4*>(&sm_v[t][lane * 4])) =
                        float4(*(reinterpret_cast<device const bfloat4*>(ring + base + ulong(kv_width + kvh * 128 + lane * 4))));
                } else {
                    const int kp_pos = ctx_lo + ki;
                    const int rel_kp = kp_pos - eff_ctx_start;
                    const int blk_idx = rel_kp >> 4;
                    const int tok_in_blk = rel_kp & 15;
                    const int phys_blk = block_table[blk_idx];
                    device const uchar* tok_ptr = ctx_kv_base + ulong(phys_blk) * blk_bytes + ulong(tok_in_blk) * tok_bytes;
                    const float k_sc = float((reinterpret_cast<device const half*>(tok_ptr + k_sc_off))[kvh * 4 + g_idx]);
                    const ushort k_pk = *(reinterpret_cast<device const ushort*>(tok_ptr + ulong(kvh * 64 + lane * 2)));
                    *(reinterpret_cast<threadgroup float4*>(&sm_k[t][lane * 4])) = float4(
                        float(int(k_pk & 0x0fu) - 8) * k_sc,
                        float(int((k_pk >> 4) & 0x0fu) - 8) * k_sc,
                        float(int((k_pk >> 8) & 0x0fu) - 8) * k_sc,
                        float(int((k_pk >> 12) & 0x0fu) - 8) * k_sc);

                    const float v_sc = float((reinterpret_cast<device const half*>(tok_ptr + v_sc_off))[kvh * 4 + g_idx]);
                    const ushort v_pk = *(reinterpret_cast<device const ushort*>(tok_ptr + v_c_off + ulong(kvh * 64 + lane * 2)));
                    *(reinterpret_cast<threadgroup float4*>(&sm_v[t][lane * 4])) = float4(
                        float(int(v_pk & 0x0fu) - 8) * v_sc,
                        float(int((v_pk >> 4) & 0x0fu) - 8) * v_sc,
                        float(int((v_pk >> 8) & 0x0fu) - 8) * v_sc,
                        float(int((v_pk >> 12) & 0x0fu) - 8) * v_sc);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_q) {
            const int t_max = min(kTileK, k_hi - kt);
            float tm0 = -INFINITY, tm1 = -INFINITY, tm2 = -INFINITY;
            for (int t = 0; t < t_max; ++t) {
                const float4 kv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_k[t][lane * 4]));
                const float s0 = warp_sum(dot(q0, kv4));
                if (lane == 0) sm_s[warp][0][t] = s0;
                tm0 = fmax(tm0, s0);
                if (G >= 2) {
                    const float s1 = warp_sum(dot(q1, kv4));
                    if (lane == 0) sm_s[warp][1][t] = s1;
                    tm1 = fmax(tm1, s1);
                }
                if (G >= 3) {
                    const float s2 = warp_sum(dot(q2, kv4));
                    if (lane == 0) sm_s[warp][2][t] = s2;
                    tm2 = fmax(tm2, s2);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float nm0 = fmax(m0, tm0);
            const float a0 = (l0 > 0.0f) ? exp2((m0 - nm0) * kDsparkLog2e) : 0.0f;
            l0 *= a0; o0 *= a0; m0 = nm0;
            if (G >= 2) {
                const float nm1 = fmax(m1, tm1);
                const float a1 = (l1 > 0.0f) ? exp2((m1 - nm1) * kDsparkLog2e) : 0.0f;
                l1 *= a1; o1 *= a1; m1 = nm1;
            }
            if (G >= 3) {
                const float nm2 = fmax(m2, tm2);
                const float a2 = (l2 > 0.0f) ? exp2((m2 - nm2) * kDsparkLog2e) : 0.0f;
                l2 *= a2; o2 *= a2; m2 = nm2;
            }
            for (int t = 0; t < t_max; ++t) {
                const float4 vv4 = *(reinterpret_cast<threadgroup const float4*>(&sm_v[t][lane * 4]));
                const float p0 = exp2((sm_s[warp][0][t] - m0) * kDsparkLog2e);
                l0 += p0; o0 = fma(float4(p0), vv4, o0);
                if (G >= 2) {
                    const float p1 = exp2((sm_s[warp][1][t] - m1) * kDsparkLog2e);
                    l1 += p1; o1 = fma(float4(p1), vv4, o1);
                }
                if (G >= 3) {
                    const float p2 = exp2((sm_s[warp][2][t] - m2) * kDsparkLog2e);
                    l2 += p2; o2 = fma(float4(p2), vv4, o2);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        if (p.num_splits == 1) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            *(reinterpret_cast<device bfloat4*>(out_bf16 + (q_row_base + ulong(h0 + 0)) * 128ul + ulong(lane * 4))) =
                bfloat4(o0 * inv0);
            if (G >= 2) {
                const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
                *(reinterpret_cast<device bfloat4*>(out_bf16 + (q_row_base + ulong(h0 + 1)) * 128ul + ulong(lane * 4))) =
                    bfloat4(o1 * inv1);
            }
            if (G >= 3) {
                const float inv2 = (l2 > 0.0f) ? (1.0f / l2) : 0.0f;
                *(reinterpret_cast<device bfloat4*>(out_bf16 + (q_row_base + ulong(h0 + 2)) * 128ul + ulong(lane * 4))) =
                    bfloat4(o2 * inv2);
            }
        } else {
            const ulong idx0 = (q_row_base + ulong(h0 + 0)) * ulong(kAttnMaxSplits) + ulong(split);
            if (lane == 0) part_ml[idx0] = float2(m0, l0);
            *(reinterpret_cast<device float4*>(part_o + idx0 * 128ul + ulong(lane * 4))) = o0;
            if (G >= 2) {
                const ulong idx1 = (q_row_base + ulong(h0 + 1)) * ulong(kAttnMaxSplits) + ulong(split);
                if (lane == 0) part_ml[idx1] = float2(m1, l1);
                *(reinterpret_cast<device float4*>(part_o + idx1 * 128ul + ulong(lane * 4))) = o1;
            }
            if (G >= 3) {
                const ulong idx2 = (q_row_base + ulong(h0 + 2)) * ulong(kAttnMaxSplits) + ulong(split);
                if (lane == 0) part_ml[idx2] = float2(m2, l2);
                *(reinterpret_cast<device float4*>(part_o + idx2 * 128ul + ulong(lane * 4))) = o2;
            }
        }
    }
}

kernel void dspark_block_attn_merge_kernel(
    device const float* part_o [[buffer(0)]],
    device const float2* part_ml [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant DsparkAttnArgs& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int b = int(tg_pos.y);
    const int h = int(tg_pos.x);
    const int d = int(tid);

    float mf = -INFINITY;
    float2 ml[16];
    const ulong base_idx = (ulong(b) * ulong(p.heads) + ulong(h)) * ulong(kAttnMaxSplits);
    for (int s = 0; s < p.num_splits; ++s) {
        ml[s] = part_ml[base_idx + ulong(s)];
        if (ml[s].y > 0.0f) mf = fmax(mf, ml[s].x);
    }
    float denom = 0.0f, acc = 0.0f;
    for (int s = 0; s < p.num_splits; ++s) {
        if (ml[s].y > 0.0f) {
            const float w = exp(ml[s].x - mf);
            denom += ml[s].y * w;
            acc = fma(part_o[(base_idx + ulong(s)) * 128ul + ulong(d)], w, acc);
        }
    }
    const float y = (denom > 0.0f) ? (acc / denom) : 0.0f;
    out[(ulong(b) * ulong(p.heads) + ulong(h)) * 128ul + ulong(d)] = to_bf(y);
}

// =============================================================================
// 3. DSpark Init & Markov Head Helpers + Fused 1..4-Stream Markov Q8 Top-1
// =============================================================================
struct DsparkMiscArgs {
    int a;
    int b;
    int c;
    int d;
    float f;
};

kernel void dspark_dequant_q6_rows_kernel(
    device const uchar* lo4 [[buffer(0)]],
    device const uchar* hi2 [[buffer(1)]],
    device const half* sc [[buffer(2)]],
    device bfloat* out_bf16 [[buffer(3)]],
    constant DsparkMiscArgs& p [[buffer(4)]],  // a=row_start, b=num_rows, c=K
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int r = int(tg_pos.y);
    const int k = int(tg_pos.x) * int(tg_size) + int(tid);
    const int K = p.c;
    if (r >= p.b || k >= K) return;
    const ulong gr = ulong(p.a + r);
    const float s = float(sc[gr * ulong(K >> 5) + ulong(k >> 5)]);
    const uchar lb = lo4[gr * ulong(K >> 1) + ulong(k >> 1)];
    const uint l4 = (k & 1) ? ((uint(lb) >> 4) & 0xfu) : (uint(lb) & 0xfu);
    const uchar hb = hi2[gr * ulong(K >> 2) + ulong(k >> 2)];
    const uint h2 = (uint(hb) >> (2 * (k & 3))) & 0x3u;
    const int q = int(l4 | (h2 << 4)) - 32;
    out_bf16[ulong(r) * ulong(K) + ulong(k)] = to_bf(float(q) * s);
}

kernel void dspark_dequant_q8_rows_kernel(
    device const char* codes [[buffer(0)]],
    device const half* sc [[buffer(1)]],
    device bfloat* out_bf16 [[buffer(2)]],
    constant DsparkMiscArgs& p [[buffer(3)]],  // a=row_start, b=num_rows, c=K
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int r = int(tg_pos.y);
    const int k = int(tg_pos.x) * int(tg_size) + int(tid);
    const int K = p.c;
    if (r >= p.b || k >= K) return;
    const ulong gr = ulong(p.a + r);
    const float s = float(sc[gr * ulong(K >> 5) + ulong(k >> 5)]);
    out_bf16[ulong(r) * ulong(K) + ulong(k)] = to_bf(float(codes[gr * ulong(K) + ulong(k)]) * s);
}

kernel void dspark_quant_fp32_to_q8_rows_kernel(
    device const float* in_fp32 [[buffer(0)]],
    device char* out_codes [[buffer(1)]],
    device half* out_sc [[buffer(2)]],
    constant DsparkMiscArgs& p [[buffer(3)]],  // a=row_start, b=num_rows, c=K
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int r = int(tg_pos.y);
    const int grp = int(tg_pos.x) * int(tg_size >> 5) + int(tid >> 5);
    const int lane = int(tid & 31u);
    const int K = p.c;
    const int ngrp = K >> 5;
    if (r >= p.b || grp >= ngrp) return;

    const float v = in_fp32[ulong(r) * ulong(K) + ulong(grp * 32 + lane)];
    const half sc_h = half(warp_max(fabs(v)) / 127.0f);
    const float sc = float(sc_h);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const int q = clamp(int(rint(v * inv)), -127, 127);

    const ulong gr = ulong(p.a + r);
    out_codes[gr * ulong(K) + ulong(grp * 32 + lane)] = char(q);
    if (lane == 0) out_sc[gr * ulong(ngrp) + ulong(grp)] = sc_h;
}

kernel void dspark_transpose_bf16_kernel(
    device const bfloat* in [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant DsparkMiscArgs& p [[buffer(2)]],  // a=rows, b=cols
    uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int r = int(gid.y);
    if (r >= p.a || c >= p.b) return;
    out[ulong(c) * ulong(p.a) + ulong(r)] = in[ulong(r) * ulong(p.b) + ulong(c)];
}

kernel void dspark_split_rnn_proj_q8_kernel(
    device const char* codes [[buffer(0)]],
    device const half* sc [[buffer(1)]],
    device bfloat* out_w_state [[buffer(2)]],
    device bfloat* out_w_ctx [[buffer(3)]],
    constant DsparkMiscArgs& p [[buffer(4)]],  // a=out_rows, b=two_r, c=two_c
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int r = int(tg_pos.y);
    const int k = int(tg_pos.x) * int(tg_size) + int(tid);
    const int total_k = p.b + p.c;
    if (r >= p.a || k >= total_k) return;
    const float s = float(sc[ulong(r) * ulong(total_k >> 5) + ulong(k >> 5)]);
    const float val = float(codes[ulong(r) * ulong(total_k) + ulong(k)]) * s;
    if (k < p.b) {
        out_w_state[ulong(r) * ulong(p.b) + ulong(k)] = to_bf(val);
    } else {
        out_w_ctx[ulong(r) * ulong(p.c) + ulong(k - p.b)] = to_bf(val);
    }
}

kernel void dspark_build_markov_ctx_inputs_kernel(
    device const bfloat* hidden [[buffer(0)]],
    device const bfloat* f_rnn [[buffer(1)]],
    device bfloat* out_concat [[buffer(2)]],
    constant DsparkMiscArgs& p [[buffer(3)]],  // a=n_spec, b=C
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int s = int(tg_pos.y);
    const int c = int(tg_pos.x) * int(tg_size) + int(tid);
    if (s >= p.a || c >= p.b) return;
    device bfloat* dst = out_concat + ulong(s) * ulong(2 * p.b);
    dst[c] = hidden[ulong(s) * ulong(p.b) + ulong(c)];
    dst[p.b + c] = f_rnn[c];
}

kernel void dspark_add_bias_bf16_to_fp32_kernel(
    device float* x [[buffer(0)]],
    device const bfloat* bias [[buffer(1)]],
    constant DsparkMiscArgs& p [[buffer(2)]],  // a=rows, b=cols
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]) {
    const uint tg_size = tg_size_v.x;
    const int r = int(tg_pos.y);
    const int c = int(tg_pos.x) * int(tg_size) + int(tid);
    if (r >= p.a || c >= p.b) return;
    x[ulong(r) * ulong(p.b) + ulong(c)] += bf_f(bias[c]);
}

kernel void dspark_markov_w1_lookup_kernel(
    device const char* w1_codes [[buffer(0)]],
    device const half* w1_sc [[buffer(1)]],
    device const bfloat* w1_bf16 [[buffer(2)]],
    device const int* d_token_id [[buffer(3)]],
    device bfloat* out_vec [[buffer(4)]],
    constant DsparkMiscArgs& p [[buffer(5)]],  // a=token_id, b=vocab_size, c=rank, d=flags(bit0=has_bf16, bit1=has_dtok)
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= p.c) return;
    const int raw_id = ((p.d & 2) != 0) ? d_token_id[0] : p.a;
    const int tid_v = (raw_id >= 0 && raw_id < p.b) ? raw_id : 0;
    if ((p.d & 1) != 0) {
        out_vec[c] = w1_bf16[ulong(tid_v) * ulong(p.c) + ulong(c)];
    } else {
        const float s = float(w1_sc[ulong(tid_v) * ulong(p.c >> 5) + ulong(c >> 5)]);
        out_vec[c] = to_bf(float(w1_codes[ulong(tid_v) * ulong(p.c) + ulong(c)]) * s);
    }
}

kernel void dspark_markov_gate_kernel(
    device const float* raw_step [[buffer(0)]],
    device const float* ctx_step [[buffer(1)]],
    device bfloat* state_io [[buffer(2)]],
    device bfloat* latent_out [[buffer(3)]],
    constant int& rank [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= rank) return;
    const float g_in = bf_round(ctx_step[c] + raw_step[c]);
    const float c_in = bf_round(ctx_step[rank + c] + raw_step[rank + c]);
    const float o_in = bf_round(ctx_step[2 * rank + c] + raw_step[2 * rank + c]);
    const float st = bf_f(state_io[c]);

    const float gate = bf_round(1.0f / (1.0f + exp(-g_in)));
    const float cand = bf_round(tanh(c_in));
    const float keep = bf_round(gate * st);
    const float upd = bf_round(bf_round(1.0f - gate) * cand);
    state_io[c] = to_bf(keep + upd);
    latent_out[c] = to_bf(tanh(o_in));
}

kernel void dspark_add_softcap_fp32_kernel(
    device const float* base_logits [[buffer(0)]],
    device const float* step_bias [[buffer(1)]],
    device const float* fold_bias [[buffer(2)]],
    device float* out_logits [[buffer(3)]],
    constant DsparkMiscArgs& p [[buffer(4)]],  // a=vocab, f=softcap
    uint gid [[thread_position_in_grid]]) {
    const int i = int(gid);
    if (i >= p.a) return;
    const float a = bf_round(base_logits[i]);
    const float b = bf_round(step_bias[i] + fold_bias[i]);
    const float x = bf_round(a + b);
    out_logits[i] = (p.f > 0.0f) ? (p.f * tanh(x / p.f)) : x;
}

// Unified Fused 1..4-Stream Markov Q8 Top-1: reads 51 MB fold_codes ONCE across all streams!
struct MarkovTop1Args {
    int n_streams;
    int vocab;
    int rank;
    float softcap;
};

kernel void dspark_markov_q8_multi_block_top1_kernel(
    device const bfloat* latent0 [[buffer(0)]],
    device const bfloat* latent1 [[buffer(1)]],
    device const bfloat* latent2 [[buffer(2)]],
    device const bfloat* latent3 [[buffer(3)]],
    device const char* fold_codes [[buffer(4)]],
    device const half* fold_sc [[buffer(5)]],
    device const float* base_logits0 [[buffer(6)]],
    device const float* base_logits1 [[buffer(7)]],
    device const float* base_logits2 [[buffer(8)]],
    device const float* base_logits3 [[buffer(9)]],
    device const float* fold_bias [[buffer(10)]],
    device float* part_vals0 [[buffer(11)]],
    device int* part_ids0 [[buffer(12)]],
    device float* part_vals1 [[buffer(13)]],
    device int* part_ids1 [[buffer(14)]],
    device float* part_vals2 [[buffer(15)]],
    device int* part_ids2 [[buffer(16)]],
    device float* part_vals3 [[buffer(17)]],
    device int* part_ids3 [[buffer(18)]],
    constant MarkovTop1Args& p [[buffer(19)]],
    threadgroup float* sh_mem [[threadgroup(0)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int ns = p.n_streams;
    const int rank = p.rank;
    for (int i = int(tid); i < rank; i += int(tg_size)) {
        sh_mem[0 * rank + i] = bf_f(latent0[i]);
        if (ns >= 2) sh_mem[1 * rank + i] = bf_f(latent1[i]);
        if (ns >= 3) sh_mem[2 * rank + i] = bf_f(latent2[i]);
        if (ns >= 4) sh_mem[3 * rank + i] = bf_f(latent3[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sub_in_blk = int(tid >> 3);  // 0..31 (32 vocab rows/tg)
    const int sub_lane = int(tid & 7u);
    const int row = int(tg_x) * 32 + sub_in_blk;

    float rs0 = -INFINITY, rs1 = -INFINITY, rs2 = -INFINITY, rs3 = -INFINITY;
    if (row < p.vocab) {
        const int num_groups = rank >> 5;
        device const char* r_codes = fold_codes + ulong(row) * ulong(rank);
        device const half* r_sc = fold_sc + ulong(row) * ulong(num_groups);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        if (ns == 1) {
            for (int g = sub_lane; g < num_groups; g += 8) {
                const float sc = float(r_sc[g]);
                const uint4 c0 = *(reinterpret_cast<device const uint4*>(r_codes + ulong(g) * 32ul));
                const uint4 c1 = *(reinterpret_cast<device const uint4*>(r_codes + ulong(g) * 32ul + 16ul));
                threadgroup const float4* x0 = reinterpret_cast<threadgroup const float4*>(sh_mem + (g << 5));
                const float l0 =
                    dot(float4(as_type<char4>(c0.x)), x0[0]) + dot(float4(as_type<char4>(c0.y)), x0[1]) +
                    dot(float4(as_type<char4>(c0.z)), x0[2]) + dot(float4(as_type<char4>(c0.w)), x0[3]) +
                    dot(float4(as_type<char4>(c1.x)), x0[4]) + dot(float4(as_type<char4>(c1.y)), x0[5]) +
                    dot(float4(as_type<char4>(c1.z)), x0[6]) + dot(float4(as_type<char4>(c1.w)), x0[7]);
                a0 = fma(l0, sc, a0);
            }
            a0 = subwarp_sum_8(a0);
            if (sub_lane == 0) {
                // softcap * tanh(x / softcap) is strictly monotone for softcap > 0 -> raw x preserves exact Top-1 argmax!
                const float fb = fold_bias[row];
                rs0 = bf_round(bf_round(base_logits0[row]) + bf_round(a0 + fb));
            }
        } else {
            for (int g = sub_lane; g < num_groups; g += 8) {
                const float sc = float(r_sc[g]);
                const uint4 c0 = *(reinterpret_cast<device const uint4*>(r_codes + ulong(g) * 32ul));
                const uint4 c1 = *(reinterpret_cast<device const uint4*>(r_codes + ulong(g) * 32ul + 16ul));
                threadgroup const float4* x0 = reinterpret_cast<threadgroup const float4*>(sh_mem + 0 * rank + (g << 5));
                threadgroup const float4* x1 = reinterpret_cast<threadgroup const float4*>(sh_mem + 1 * rank + (g << 5));
                threadgroup const float4* x2 = reinterpret_cast<threadgroup const float4*>(sh_mem + 2 * rank + (g << 5));
                threadgroup const float4* x3 = reinterpret_cast<threadgroup const float4*>(sh_mem + 3 * rank + (g << 5));
                auto dot_u4 = [](uint4 v0, uint4 v1, threadgroup const float4* xp) {
                    return dot(float4(as_type<char4>(v0.x)), xp[0]) + dot(float4(as_type<char4>(v0.y)), xp[1]) +
                           dot(float4(as_type<char4>(v0.z)), xp[2]) + dot(float4(as_type<char4>(v0.w)), xp[3]) +
                           dot(float4(as_type<char4>(v1.x)), xp[4]) + dot(float4(as_type<char4>(v1.y)), xp[5]) +
                           dot(float4(as_type<char4>(v1.z)), xp[6]) + dot(float4(as_type<char4>(v1.w)), xp[7]);
                };
                a0 = fma(dot_u4(c0, c1, x0), sc, a0);
                a1 = fma(dot_u4(c0, c1, x1), sc, a1);
                if (ns >= 3) a2 = fma(dot_u4(c0, c1, x2), sc, a2);
                if (ns >= 4) a3 = fma(dot_u4(c0, c1, x3), sc, a3);
            }
            a0 = subwarp_sum_8(a0);
            a1 = subwarp_sum_8(a1);
            if (ns >= 3) a2 = subwarp_sum_8(a2);
            if (ns >= 4) a3 = subwarp_sum_8(a3);
            if (sub_lane == 0) {
                // softcap * tanh(x / softcap) is strictly monotone for softcap > 0 -> raw x preserves exact Top-1 argmax!
                const float fb = fold_bias[row];
                rs0 = bf_round(bf_round(base_logits0[row]) + bf_round(a0 + fb));
                rs1 = bf_round(bf_round(base_logits1[row]) + bf_round(a1 + fb));
                if (ns >= 3) rs2 = bf_round(bf_round(base_logits2[row]) + bf_round(a2 + fb));
                if (ns >= 4) rs3 = bf_round(bf_round(base_logits3[row]) + bf_round(a3 + fb));
            }
        }
    }

    threadgroup float sh_v[4][32];
    threadgroup int sh_i[4][32];
    if (sub_lane == 0) {
        sh_v[0][sub_in_blk] = rs0; sh_i[0][sub_in_blk] = row;
        if (ns >= 2) { sh_v[1][sub_in_blk] = rs1; sh_i[1][sub_in_blk] = row; }
        if (ns >= 3) { sh_v[2][sub_in_blk] = rs2; sh_i[2][sub_in_blk] = row; }
        if (ns >= 4) { sh_v[3][sub_in_blk] = rs3; sh_i[3][sub_in_blk] = row; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        for (int s = 0; s < ns; ++s) {
            float bv = sh_v[s][tid];
            int bi = sh_i[s][tid];
            for (ushort off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (tid == 0u) {
                if (s == 0) { part_vals0[tg_x] = bv; part_ids0[tg_x] = bi; }
                else if (s == 1) { part_vals1[tg_x] = bv; part_ids1[tg_x] = bi; }
                else if (s == 2) { part_vals2[tg_x] = bv; part_ids2[tg_x] = bi; }
                else { part_vals3[tg_x] = bv; part_ids3[tg_x] = bi; }
            }
        }
    }
}

// Pass 13 Full-Occupancy W=2 Markov Q8 Top-1 for rank==64 (128 vocab rows/tg, 0 idle lanes, 4x fewer TGs!)
kernel void dspark_markov_q8_multi_r64_top1_kernel(
    device const bfloat* latent0 [[buffer(0)]],
    device const bfloat* latent1 [[buffer(1)]],
    device const bfloat* latent2 [[buffer(2)]],
    device const bfloat* latent3 [[buffer(3)]],
    device const char* fold_codes [[buffer(4)]],
    device const half* fold_sc [[buffer(5)]],
    device const float* base_logits0 [[buffer(6)]],
    device const float* base_logits1 [[buffer(7)]],
    device const float* base_logits2 [[buffer(8)]],
    device const float* base_logits3 [[buffer(9)]],
    device const float* fold_bias [[buffer(10)]],
    device float* part_vals0 [[buffer(11)]],
    device int* part_ids0 [[buffer(12)]],
    device float* part_vals1 [[buffer(13)]],
    device int* part_ids1 [[buffer(14)]],
    device float* part_vals2 [[buffer(15)]],
    device int* part_ids2 [[buffer(16)]],
    device float* part_vals3 [[buffer(17)]],
    device int* part_ids3 [[buffer(18)]],
    constant MarkovTop1Args& p [[buffer(19)]],
    threadgroup float* sh_mem [[threadgroup(0)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int ns = p.n_streams;
    if (tid < 64u) {
        sh_mem[0 * 64 + tid] = bf_f(latent0[tid]);
        if (ns >= 2) sh_mem[1 * 64 + tid] = bf_f(latent1[tid]);
        if (ns >= 3) sh_mem[2 * 64 + tid] = bf_f(latent2[tid]);
        if (ns >= 4) sh_mem[3 * 64 + tid] = bf_f(latent3[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 256 threads -> 128 vocab rows/TG (W=2 lanes/row: sub_lane 0 -> group 0, sub_lane 1 -> group 1!)
    const int sub_in_blk = int(tid >> 1);
    const int sub_lane = int(tid & 1u);
    const int row = int(tg_x) * 128 + sub_in_blk;

    float rs0 = -INFINITY, rs1 = -INFINITY, rs2 = -INFINITY, rs3 = -INFINITY;
    if (row < p.vocab) {
        const float sc = float(fold_sc[ulong(row) * 2ul + ulong(sub_lane)]);
        device const uint4* cp = reinterpret_cast<device const uint4*>(fold_codes + ulong(row) * 64ul + ulong(sub_lane) * 32ul);
        const uint4 c0 = cp[0];
        const uint4 c1 = cp[1];
        const int xoff = sub_lane << 5;
        auto dot_u4 = [](uint4 v, threadgroup const float4* x4) {
            return dot(float4(as_type<char4>(v.x)), x4[0])
                 + dot(float4(as_type<char4>(v.y)), x4[1])
                 + dot(float4(as_type<char4>(v.z)), x4[2])
                 + dot(float4(as_type<char4>(v.w)), x4[3]);
        };
        threadgroup const float4* x0 = reinterpret_cast<threadgroup const float4*>(sh_mem + 0 * 64 + xoff);
        float a0 = (dot_u4(c0, x0) + dot_u4(c1, x0 + 4)) * sc;
        a0 += simd_shuffle_xor(a0, 1);
        if (ns == 1) {
            if (sub_lane == 0) {
                rs0 = bf_round(bf_round(base_logits0[row]) + bf_round(a0 + fold_bias[row]));
            }
        } else {
            threadgroup const float4* x1 = reinterpret_cast<threadgroup const float4*>(sh_mem + 1 * 64 + xoff);
            float a1 = (dot_u4(c0, x1) + dot_u4(c1, x1 + 4)) * sc;
            a1 += simd_shuffle_xor(a1, 1);
            float a2 = 0.0f, a3 = 0.0f;
            if (ns >= 3) {
                threadgroup const float4* x2 = reinterpret_cast<threadgroup const float4*>(sh_mem + 2 * 64 + xoff);
                a2 = (dot_u4(c0, x2) + dot_u4(c1, x2 + 4)) * sc;
                a2 += simd_shuffle_xor(a2, 1);
            }
            if (ns >= 4) {
                threadgroup const float4* x3 = reinterpret_cast<threadgroup const float4*>(sh_mem + 3 * 64 + xoff);
                a3 = (dot_u4(c0, x3) + dot_u4(c1, x3 + 4)) * sc;
                a3 += simd_shuffle_xor(a3, 1);
            }
            if (sub_lane == 0) {
                const float fb = fold_bias[row];
                rs0 = bf_round(bf_round(base_logits0[row]) + bf_round(a0 + fb));
                rs1 = bf_round(bf_round(base_logits1[row]) + bf_round(a1 + fb));
                if (ns >= 3) rs2 = bf_round(bf_round(base_logits2[row]) + bf_round(a2 + fb));
                if (ns >= 4) rs3 = bf_round(bf_round(base_logits3[row]) + bf_round(a3 + fb));
            }
        }
    }

    // 8 warps reduce 16 vocab rows each -> 8 partial winners -> warp 0 reduces 8 to 1!
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    threadgroup float sh_v[4][8];
    threadgroup int sh_i[4][8];
    auto warp_max_idx = [](thread float& bv, thread int& bi) {
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
    };
    {
        float bv = (sub_lane == 0) ? rs0 : -INFINITY;
        int bi = row;
        warp_max_idx(bv, bi);
        if (lane == 0u) { sh_v[0][warp] = bv; sh_i[0][warp] = bi; }
    }
    if (ns >= 2) {
        float bv = (sub_lane == 0) ? rs1 : -INFINITY;
        int bi = row;
        warp_max_idx(bv, bi);
        if (lane == 0u) { sh_v[1][warp] = bv; sh_i[1][warp] = bi; }
    }
    if (ns >= 3) {
        float bv = (sub_lane == 0) ? rs2 : -INFINITY;
        int bi = row;
        warp_max_idx(bv, bi);
        if (lane == 0u) { sh_v[2][warp] = bv; sh_i[2][warp] = bi; }
    }
    if (ns >= 4) {
        float bv = (sub_lane == 0) ? rs3 : -INFINITY;
        int bi = row;
        warp_max_idx(bv, bi);
        if (lane == 0u) { sh_v[3][warp] = bv; sh_i[3][warp] = bi; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        for (int s = 0; s < ns; ++s) {
            float bv = (lane < 8u) ? sh_v[s][lane] : -INFINITY;
            int bi = (lane < 8u) ? sh_i[s][lane] : 0;
            for (ushort off = 4; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                if (s == 0) { part_vals0[tg_x] = bv; part_ids0[tg_x] = bi; }
                else if (s == 1) { part_vals1[tg_x] = bv; part_ids1[tg_x] = bi; }
                else if (s == 2) { part_vals2[tg_x] = bv; part_ids2[tg_x] = bi; }
                else { part_vals3[tg_x] = bv; part_ids3[tg_x] = bi; }
            }
        }
    }
}

kernel void dspark_markov_reduce_top1_kernel(
    device const float* part_vals [[buffer(0)]],
    device const int* part_ids [[buffer(1)]],
    device int* out_id [[buffer(2)]],
    constant int& n_parts [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    float bv = -INFINITY;
    int bi = 0;
    for (int i = int(tid); i < n_parts; i += int(tg_size)) {
        const float v = part_vals[i];
        const int id = part_ids[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const int oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sh_v[8];
    threadgroup int sh_i[8];
    const uint lane = tid & 31u;
    const uint warp = tid >> 5;
    if (lane == 0u) { sh_v[warp] = bv; sh_i[warp] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        bv = (lane < 8u) ? sh_v[lane] : -INFINITY;
        bi = (lane < 8u) ? sh_i[lane] : 0;
        for (ushort off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) *out_id = bi;
    }
}

// =============================================================================
// 4. VisionEncoder Kernels (PE-Lang ViT + 2D RoPE + Bidirectional Attn + GELU)
// =============================================================================
struct VisionArgs {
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

inline float erf_approx_f32(float x) {
    // Abramowitz & Stegun 7.1.26 (max error <= 1.5e-7)
    const float sign = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sign * y;
}

kernel void vision_layernorm_bf16_kernel(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisionArgs& p [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int row = int(tg_x);
    if (row >= p.T) return;
    const int D = p.D_or_N;
    device const bfloat* xr = x + ulong(row) * ulong(D);
    device bfloat* orow = out + ulong(row) * ulong(D);
    threadgroup float sh[32];

    float sum = 0.0f;
    for (int c = int(tid); c < D; c += int(tg_size)) sum += bf_f(xr[c]);
    const float mean = block_sum_1(sum, sh, tid, tg_size) / float(D);

    float sq = 0.0f;
    for (int c = int(tid); c < D; c += int(tg_size)) {
        const float d = bf_f(xr[c]) - mean;
        sq += d * d;
    }
    const float inv_std = rsqrt(block_sum_1(sq, sh, tid, tg_size) / float(D) + p.f0);

    for (int c = int(tid); c < D; c += int(tg_size)) {
        const float norm = (bf_f(xr[c]) - mean) * inv_std;
        const float w = ((p.flags & 1) != 0) ? bf_f(weight[c]) : 1.0f;
        const float b = ((p.flags & 2) != 0) ? bf_f(bias[c]) : 0.0f;
        orow[c] = to_bf(norm * w + b);
    }
}

kernel void vision_add_posemb_and_cls_kernel(
    device const bfloat* patch_emb [[buffer(0)]],
    device const bfloat* class_emb [[buffer(1)]],
    device const bfloat* cls_pos_emb [[buffer(2)]],
    device const bfloat* pos_grid [[buffer(3)]],
    device const int* meta_rc [[buffer(4)]],
    device bfloat* out_x [[buffer(5)]],
    constant VisionArgs& p [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const int t = int(tg_x);
    if (t >= p.T) return;
    const int D = p.D_or_N;
    const int row = meta_rc[2 * t];
    const int col = meta_rc[2 * t + 1];
    device bfloat* dst = out_x + ulong(t) * ulong(D);
    if (row < 0) {
        for (int c = int(tid); c < D; c += int(tg_size)) {
            dst[c] = to_bf(bf_f(class_emb[c]) + bf_f(cls_pos_emb[c]));
        }
        return;
    }
    float fy = (float(row) + 0.5f) * float(p.G) / float(p.Gh) - 0.5f;
    float fx = (float(col) + 0.5f) * float(p.G) / float(p.Gw) - 0.5f;
    fy = clamp(fy, 0.0f, float(p.G - 1));
    fx = clamp(fx, 0.0f, float(p.G - 1));
    const int y0 = int(floor(fy));
    const int x0 = int(floor(fx));
    const int y1 = min(y0 + 1, p.G - 1);
    const int x1 = min(x0 + 1, p.G - 1);
    const float wy = fy - float(y0);
    const float wx = fx - float(x0);
    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;
    device const bfloat* p00 = pos_grid + ulong(y0 * p.G + x0) * ulong(D);
    device const bfloat* p01 = pos_grid + ulong(y0 * p.G + x1) * ulong(D);
    device const bfloat* p10 = pos_grid + ulong(y1 * p.G + x0) * ulong(D);
    device const bfloat* p11 = pos_grid + ulong(y1 * p.G + x1) * ulong(D);
    device const bfloat* pe_in = patch_emb + ulong(t - 1) * ulong(D);
    for (int c = int(tid); c < D; c += int(tg_size)) {
        const float pe = w00 * bf_f(p00[c]) + w01 * bf_f(p01[c]) + w10 * bf_f(p10[c]) + w11 * bf_f(p11[c]);
        dst[c] = to_bf(bf_f(pe_in[c]) + pe);
    }
}

kernel void vision_add_bias_bf16_kernel(
    device bfloat* x [[buffer(0)]],
    device const bfloat* bias [[buffer(1)]],
    constant VisionArgs& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    const long idx = long(gid);
    const long total = long(p.T) * long(p.D_or_N);
    if (idx >= total) return;
    const int col = int(idx % long(p.D_or_N));
    x[idx] = to_bf(bf_f(x[idx]) + bf_f(bias[col]));
}

kernel void vision_rope2d_inplace_kernel(
    device bfloat* q [[buffer(0)]],
    device bfloat* k [[buffer(1)]],
    device const int* meta_rc [[buffer(2)]],
    constant VisionArgs& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int t = int(tg_pos.x);
    const int h = int(tg_pos.y);
    const int pr = int(tid);
    const int pairs = p.head_dim >> 1;
    if (t >= p.T || h >= p.H || pr >= pairs) return;
    const int row = meta_rc[2 * t];
    const int col = meta_rc[2 * t + 1];
    if (row < 0) return;

    const int half_pairs = pairs >> 1;
    float angle = 0.0f;
    if (pr < half_pairs) {
        angle = float(col) * pow(p.f0, -float(pr) / float(half_pairs));
    } else {
        angle = float(row) * pow(p.f0, -float(pr - half_pairs) / float(half_pairs));
    }
    float cv = 0.0f;
    const float sv = sincos(angle, cv);
    const ulong base = (ulong(t) * ulong(p.H) + ulong(h)) * ulong(p.head_dim) + ulong(2 * pr);
    const float q0 = bf_f(q[base]), q1 = bf_f(q[base + 1]);
    q[base] = to_bf(q0 * cv - q1 * sv);
    q[base + 1] = to_bf(q0 * sv + q1 * cv);
    const float k0 = bf_f(k[base]), k1 = bf_f(k[base + 1]);
    k[base] = to_bf(k0 * cv - k1 * sv);
    k[base + 1] = to_bf(k0 * sv + k1 * cv);
}

kernel void vision_bidir_attn_d64_kernel(
    device const bfloat* Q [[buffer(0)]],
    device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]],
    device bfloat* Out [[buffer(3)]],
    constant VisionArgs& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr int D = 64;
    constexpr int BK = 32;
    threadgroup bfloat sK[BK][D];
    threadgroup bfloat sV[BK][D];

    const int warp = int(tid >> 5);
    const int lane = int(tid & 31u);
    const int q_row = int(tg_pos.x) * 4 + warp;
    const int h = int(tg_pos.y);
    if (h >= p.H) return;

    const int stride = p.H * D;
    const int h_off = h * D;
    float q0 = 0.0f, q1 = 0.0f;
    const bool valid_q = (q_row < p.T);
    if (valid_q) {
        device const bfloat* qr = Q + ulong(q_row) * ulong(stride) + ulong(h_off);
        q0 = bf_f(qr[lane]);
        q1 = bf_f(qr[lane + 32]);
    }
    float m_max = -1e30f, l_sum = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    for (int k0 = 0; k0 < p.T; k0 += BK) {
        const int tile_len = min(BK, p.T - k0);
        for (int idx = int(tid); idx < tile_len * D; idx += 128) {
            const int tk = idx / D;
            const int d = idx % D;
            const ulong g_off = ulong(k0 + tk) * ulong(stride) + ulong(h_off + d);
            sK[tk][d] = K[g_off];
            sV[tk][d] = V[g_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_q) {
            for (int tk = 0; tk < tile_len; ++tk) {
                const float dot = warp_sum(q0 * bf_f(sK[tk][lane]) + q1 * bf_f(sK[tk][lane + 32]));
                const float score = dot * 0.125f;
                const float m_new = fmax(m_max, score);
                const float alpha = exp(m_max - m_new);
                const float pw = exp(score - m_new);
                l_sum = l_sum * alpha + pw;
                acc0 = acc0 * alpha + pw * bf_f(sV[tk][lane]);
                acc1 = acc1 * alpha + pw * bf_f(sV[tk][lane + 32]);
                m_max = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_q) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device bfloat* orow = Out + ulong(q_row) * ulong(stride) + ulong(h_off);
        orow[lane] = to_bf(acc0 * inv_l);
        orow[lane + 32] = to_bf(acc1 * inv_l);
    }
}

kernel void vision_layerscale_residual_bf16_kernel(
    device bfloat* x [[buffer(0)]],
    device const bfloat* y [[buffer(1)]],
    device const bfloat* gamma [[buffer(2)]],
    constant VisionArgs& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const long idx = long(gid);
    const long total = long(p.T) * long(p.D_or_N);
    if (idx >= total) return;
    const int col = int(idx % long(p.D_or_N));
    x[idx] = to_bf(bf_f(x[idx]) + bf_f(gamma[col]) * bf_f(y[idx]));
}

kernel void vision_gelu_bf16_kernel(
    device bfloat* x [[buffer(0)]],
    constant long& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    const long idx = long(gid);
    if (idx >= count) return;
    const float v = bf_f(x[idx]);
    x[idx] = to_bf(0.5f * v * (1.0f + erf_approx_f32(v * 0.7071067811865475244f)));
}
