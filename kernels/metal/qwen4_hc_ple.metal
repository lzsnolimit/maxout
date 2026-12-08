#include "qwen4_common.h"

// =============================================================================
// Hyper-Connections (4-Stream Gated Residual) & PLE (Engram N-gram) Kernels
// =============================================================================

struct HcWriteNormArgs {
    int M;
    int hc_count;     // 4
    int hidden_size;  // 2048
    int has_write;    // 1 if fusing deferred residual writeback, 0 otherwise
    float eps;        // 1e-6
};

// Fused deferred residual writeback + grouped FP32-scale RMSNorm across 4 streams.
// One threadgroup (256 threads) handles 1 (row m, stream s) of width hidden_size=2048!
// Grid: (hc_count, M, 1), TG: (256, 1, 1)
kernel void qwen4_hc_write_and_norm_kernel(
    device bfloat* hyper_in [[buffer(0)]],         // [M, hc_count, hidden_size] (updated in-place if has_write)
    device bfloat* normed_out [[buffer(1)]],       // [M, hc_count, hidden_size]
    const device bfloat* branch [[buffer(2)]],     // [M, hidden_size] (used if has_write)
    const device float* inj_w [[buffer(3)]],       // [M, hc_count] (used if has_write)
    const device float* norm_scale [[buffer(4)]],  // [hc_count * hidden_size] precomputed FP32 (1+w)
    constant HcWriteNormArgs& args [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int s = int(tgid.x);
    const int m = int(tgid.y);
    if (s >= args.hc_count || m >= args.M) return;

    const int D = args.hidden_size;
    const size_t base = (size_t(m) * size_t(args.hc_count) + size_t(s)) * size_t(D);
    device bfloat* h_ptr = hyper_in + base;
    device bfloat* n_ptr = normed_out + base;
    const device bfloat* b_ptr = branch + size_t(m) * size_t(D);
    const device float* sc_ptr = norm_scale + size_t(s) * size_t(D);

    const float iw = args.has_write ? inj_w[m * args.hc_count + s] : 0.0f;

    // Pass 1: optional in-place writeback + sum of squares (each thread owns 8 elements for D=2048).
    float vals[8];
    float sq = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + i * 256;
        if (d < D) {
            float v = float(h_ptr[d]);
            if (args.has_write) {
                v = float(bfloat(v + float(b_ptr[d]) * iw));
                h_ptr[d] = bfloat(v);
            }
            vals[i] = v;
            sq += v * v;
        }
    }

    // Threadgroup reduction of sq
    threadgroup float sg_sum[8];
    float ssum = simd_sum(sq);
    if (lane == 0) sg_sum[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < 8) ? sg_sum[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) sg_sum[0] = rsqrt(t / float(D) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sum[0];

    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + i * 256;
        if (d < D) {
            n_ptr[d] = bfloat((vals[i] * inv_rms) * sc_ptr[d]);
        }
    }
}

// Standalone residual writeback (used before PLE at Layer 1):
// hyper_in[m, s, d] += branch[m, d] * inj_w[m, s]
kernel void qwen4_hc_write_only_kernel(
    device bfloat* hyper_in [[buffer(0)]],
    const device bfloat* branch [[buffer(1)]],
    const device float* inj_w [[buffer(2)]],
    constant HcWriteNormArgs& args [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int d = int(gid.x);
    const int m = int(gid.y);
    if (d >= args.hidden_size || m >= args.M) return;
    const float bv = float(branch[size_t(m) * size_t(args.hidden_size) + size_t(d)]);
    for (int s = 0; s < args.hc_count; ++s) {
        const size_t idx = (size_t(m) * size_t(args.hc_count) + size_t(s)) * size_t(args.hidden_size) + size_t(d);
        const float iw = inj_w[m * args.hc_count + s];
        hyper_in[idx] = bfloat(float(hyper_in[idx]) + bv * iw);
    }
}

struct HcActArgs {
    int M;
    int hc_lowrank;   // 256
    int hc_count;     // 4
    int has_inject;   // 1 if block_inject present, 0 on final mixer
};

// Apply silu(mix / hc_count) in-place AND compute inj_w = 2 * sigmoid(raw_inj / hc_count).
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void qwen4_hc_silu_inject_kernel(
    device bfloat* mix_buf [[buffer(0)]],         // [M, hc_lowrank] in-place
    device float* inj_w_out [[buffer(1)]],        // [M, hc_count]
    const device bfloat* raw_inj [[buffer(2)]],   // [M, hc_count]
    constant HcActArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    const int m = int(tgid);
    if (m >= args.M) return;
    const float inv_hc = 1.0f / float(args.hc_count);
    for (int i = int(tid); i < args.hc_lowrank; i += 256) {
        const size_t idx = size_t(m) * size_t(args.hc_lowrank) + size_t(i);
        mix_buf[idx] = bfloat(fast_silu(float(mix_buf[idx]) * inv_hc));
    }
    if (args.has_inject && int(tid) < args.hc_count) {
        const size_t idx = size_t(m) * size_t(args.hc_count) + size_t(tid);
        inj_w_out[idx] = 2.0f * fast_sigmoid(float(raw_inj[idx]) * inv_hc);
    }
}

// Fused variant reading combined [M, hc_lowrank + hc_count] -> mix_out [M, hc_lowrank] + inj_w_out [M, hc_count].
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void qwen4_hc_silu_inject_fused_kernel(
    device bfloat* mix_out [[buffer(0)]],
    device float* inj_w_out [[buffer(1)]],
    const device bfloat* fused_in [[buffer(2)]],
    constant HcActArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    const int m = int(tgid);
    if (m >= args.M) return;
    const float inv_hc = 1.0f / float(args.hc_count);
    const int stride = args.hc_lowrank + args.hc_count;
    const device bfloat* src = fused_in + size_t(m) * size_t(stride);
    for (int i = int(tid); i < args.hc_lowrank; i += 256) {
        mix_out[size_t(m) * size_t(args.hc_lowrank) + size_t(i)] = bfloat(fast_silu(float(src[i]) * inv_hc));
    }
    if (int(tid) < args.hc_count) {
        inj_w_out[size_t(m) * size_t(args.hc_count) + size_t(tid)] =
            2.0f * fast_sigmoid(float(src[args.hc_lowrank + int(tid)]) * inv_hc);
    }
}

struct HcMixArgs {
    int M;
    int hc_count;     // 4
    int hidden_size;  // 2048
};

// mixed_out[m, d] = mean_{s=0..hc_count-1}(sigmoid(mix_up[m, s, d]) * normed[m, s, d])
// Grid: ((hidden_size + 255) / 256, M, 1), TG: (256, 1, 1)
kernel void qwen4_hc_mix_streams_kernel(
    device bfloat* mixed_out [[buffer(0)]],      // [M, hidden_size]
    const device bfloat* normed [[buffer(1)]],   // [M, hc_count, hidden_size]
    const device bfloat* mix_up [[buffer(2)]],   // [M, hc_count, hidden_size]
    constant HcMixArgs& args [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int d = int(gid.x);
    const int m = int(gid.y);
    if (d >= args.hidden_size || m >= args.M) return;

    float sum = 0.0f;
    const size_t row_base = size_t(m) * size_t(args.hc_count * args.hidden_size);
    for (int s = 0; s < args.hc_count; ++s) {
        const size_t idx = row_base + size_t(s * args.hidden_size + d);
        const float g = fast_sigmoid(float(mix_up[idx]));
        sum += g * float(normed[idx]);
    }
    mixed_out[size_t(m) * size_t(args.hidden_size) + size_t(d)] = bfloat(sum / float(args.hc_count));
}

// =============================================================================
// PLE (Per-Layer Embedding / Engram) Fused Gate + Norm + Dilated ShortConv
// =============================================================================

struct PleGateArgs {
    int M;
    int hc_count;     // 4
    int hidden_size;  // 2048
    float eps;        // 1e-6
};

// Fuses:
//   keys = norm_key(raw_keys)          [M, 4, 2048]
//   queries = norm_query(hidden_states)[M, 4, 2048]
//   gate = sum_d(keys * queries) / sqrt(2048)
//   gate = sign(gate) * sqrt(max(|gate|, 1e-6))
//   gated_val = sigmoid(gate) * values [M, 4, 2048]
//   normed_conv = norm_conv(gated_val) [M, 4, 2048]
// Grid: (hc_count, M, 1), TG: (256, 1, 1)
kernel void qwen4_ple_gate_norm_kernel(
    device bfloat* gated_val_out [[buffer(0)]],      // [M, hc_count, hidden_size]
    device bfloat* normed_conv_out [[buffer(1)]],    // [M, hc_count, hidden_size]
    const device bfloat* raw_keys [[buffer(2)]],     // [M, hc_count, hidden_size]
    const device bfloat* values [[buffer(3)]],       // [M, hidden_size]
    const device bfloat* hidden_states [[buffer(4)]],// [M, hc_count, hidden_size]
    const device float* norm_key_sc [[buffer(5)]],   // [hc_count * hidden_size]
    const device float* norm_query_sc [[buffer(6)]], // [hc_count * hidden_size]
    const device float* norm_conv_sc [[buffer(7)]],  // [hc_count * hidden_size]
    constant PleGateArgs& args [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int s = int(tgid.x);
    const int m = int(tgid.y);
    if (s >= args.hc_count || m >= args.M) return;

    const int D = args.hidden_size;
    const size_t base = (size_t(m) * size_t(args.hc_count) + size_t(s)) * size_t(D);
    const device bfloat* rk_ptr = raw_keys + base;
    const device bfloat* q_ptr = hidden_states + base;
    const device bfloat* v_ptr = values + size_t(m) * size_t(D);
    const device float* nk_sc = norm_key_sc + size_t(s) * size_t(D);
    const device float* nq_sc = norm_query_sc + size_t(s) * size_t(D);
    const device float* nc_sc = norm_conv_sc + size_t(s) * size_t(D);

    float rk[8], hq[8];
    float sq_k = 0.0f, sq_q = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + i * 256;
        if (d < D) {
            rk[i] = float(rk_ptr[d]);
            hq[i] = float(q_ptr[d]);
            sq_k += rk[i] * rk[i];
            sq_q += hq[i] * hq[i];
        }
    }

    threadgroup float sg_k[8], sg_q[8];
    threadgroup float s_bcast[4];
    float sk = simd_sum(sq_k);
    float sq = simd_sum(sq_q);
    if (lane == 0) { sg_k[sg] = sk; sg_q[sg] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tk = simd_sum((lane < 8) ? sg_k[lane] : 0.0f);
        float tq = simd_sum((lane < 8) ? sg_q[lane] : 0.0f);
        if (lane == 0) {
            s_bcast[0] = rsqrt(tk / float(D) + args.eps);
            s_bcast[1] = rsqrt(tq / float(D) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_k = s_bcast[0];
    const float inv_q = s_bcast[1];

    // Dot product of normalized keys and queries
    float dot_kq = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + i * 256;
        if (d < D) {
            const float kv = float(bfloat((rk[i] * inv_k) * nk_sc[d]));
            const float qv = float(bfloat((hq[i] * inv_q) * nq_sc[d]));
            dot_kq += kv * qv;
        }
    }
    float sdot = simd_sum(dot_kq);
    if (lane == 0) sg_k[sg] = sdot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float td = simd_sum((lane < 8) ? sg_k[lane] : 0.0f);
        if (lane == 0) {
            float g = td * rsqrt(float(D));
            float ag = max(abs(g), 1e-6f);
            float sg_signed = (g >= 0.0f ? 1.0f : -1.0f) * sqrt(ag);
            s_bcast[2] = fast_sigmoid(sg_signed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate_val = s_bcast[2];

    // Compute gated_values and norm_conv(gated_values)
    float gv[8];
    float sq_g = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + i * 256;
        if (d < D) {
            const bfloat gvb = bfloat(gate_val * float(v_ptr[d]));
            gated_val_out[base + d] = gvb;
            gv[i] = float(gvb);
            sq_g += gv[i] * gv[i];
        }
    }
    float sgv = simd_sum(sq_g);
    if (lane == 0) sg_q[sg] = sgv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tg = simd_sum((lane < 8) ? sg_q[lane] : 0.0f);
        if (lane == 0) s_bcast[3] = rsqrt(tg / float(D) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_g = s_bcast[3];

    for (int i = 0; i < 8; ++i) {
        const int d = int(tid) + i * 256;
        if (d < D) {
            normed_conv_out[base + d] = bfloat((gv[i] * inv_g) * nc_sc[d]);
        }
    }
}

struct PleConvArgs {
    int T;            // sequence length (1 for decode, chunk for prefill)
    int C;            // 8192 (hc_hidden_size)
    int K;            // 4 (ple_conv_kernel_size)
    int dilation;     // 3 (ngram_size)
    int state_len;    // (K - 1) * dilation = 9
};

// Dilated causal depthwise conv1d + SiLU + residual add onto hidden_states, updating conv_state in-place!
// Supports single stream (T >= 1). One thread per channel c -> sequential over T (zero write race on state!).
// Grid: ((C + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void qwen4_ple_dilated_conv_add_kernel(
    device bfloat* hidden_states [[buffer(0)]],       // [T, C] in-place += gated_val + silu(conv)
    device bfloat* conv_state [[buffer(1)]],          // [state_len, C] updated in-place
    const device bfloat* gated_val [[buffer(2)]],     // [T, C]
    const device bfloat* normed_conv [[buffer(3)]],   // [T, C]
    const device bfloat* conv_w [[buffer(4)]],        // [C, K]
    constant PleConvArgs& args [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= args.C) return;

    const int S = args.state_len;  // 9
    const int K = args.K;          // 4
    const int D = args.dilation;   // 3
    const int T = args.T;

    float w[4];
    for (int k = 0; k < K; ++k) w[k] = float(conv_w[size_t(c) * size_t(K) + size_t(k)]);

    // Cache rolling history in registers (state_len <= 9).
    float ring[12];
    for (int i = 0; i < S; ++i) {
        ring[i] = float(conv_state[size_t(i) * size_t(args.C) + size_t(c)]);
    }

    for (int t = 0; t < T; ++t) {
        const size_t idx = size_t(t) * size_t(args.C) + size_t(c);
        const float cur = float(normed_conv[idx]);
        // Window is [ring[0..S-1], cur] of length S + 1 = (K-1)*D + 1.
        // Tap k (0..K-1) reads position k * D in this window.
        float acc = 0.0f;
        for (int k = 0; k < K - 1; ++k) {
            acc += ring[k * D] * w[k];
        }
        acc += cur * w[K - 1];
        const float conv_out = fast_silu(float(bfloat(acc)));
        const float ple_out = float(gated_val[idx]) + conv_out;
        hidden_states[idx] = bfloat(float(hidden_states[idx]) + ple_out);

        // Shift ring left by 1 and push cur
        for (int i = 0; i < S - 1; ++i) ring[i] = ring[i + 1];
        ring[S - 1] = cur;
    }

    for (int i = 0; i < S; ++i) {
        conv_state[size_t(i) * size_t(args.C) + size_t(c)] = bfloat(ring[i]);
    }
}

// Zero-Backup 1-Way Speculative Verify-K PLE Dilated Conv1D + Residual Add (T = K + 1 >= 2):
// Row 0 (anchor) commits conv_state IN-PLACE; draft rows 1..T-1 execute in registers read-only!
// Grid: ((C + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void qwen4_ple_dilated_conv_add_verify_k_kernel(
    device bfloat* hidden_states [[buffer(0)]],       // [T, C]
    device bfloat* conv_state [[buffer(1)]],          // [state_len, C] updated for row 0 only
    const device bfloat* gated_val [[buffer(2)]],     // [T, C]
    const device bfloat* normed_conv [[buffer(3)]],   // [T, C]
    const device bfloat* conv_w [[buffer(4)]],        // [C, K]
    constant PleConvArgs& args [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= args.C) return;

    const int S = args.state_len;  // 9
    const int K = args.K;          // 4
    const int D = args.dilation;   // 3
    const int T = args.T;

    float w[4];
    for (int k = 0; k < K; ++k) w[k] = float(conv_w[size_t(c) * size_t(K) + size_t(k)]);

    float ring[12];
    for (int i = 0; i < S; ++i) {
        ring[i] = float(conv_state[size_t(i) * size_t(args.C) + size_t(c)]);
    }

    for (int t = 0; t < T; ++t) {
        const size_t idx = size_t(t) * size_t(args.C) + size_t(c);
        const float cur = float(normed_conv[idx]);
        float acc = 0.0f;
        for (int k = 0; k < K - 1; ++k) {
            acc += ring[k * D] * w[k];
        }
        acc += cur * w[K - 1];
        const float conv_out = fast_silu(float(bfloat(acc)));
        const float ple_out = float(gated_val[idx]) + conv_out;
        hidden_states[idx] = bfloat(float(hidden_states[idx]) + ple_out);

        for (int i = 0; i < S - 1; ++i) ring[i] = ring[i + 1];
        ring[S - 1] = cur;

        if (t == 0) {
            for (int i = 0; i < S; ++i) {
                conv_state[size_t(i) * size_t(args.C) + size_t(c)] = bfloat(ring[i]);
            }
        }
    }
}

// =============================================================================
// General RMSNorm & MTP Input Fusion Kernels
// =============================================================================

struct RmsNormArgs {
    int M;
    int D;
    float eps;
};

// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void qwen4_rmsnorm_kernel(
    device bfloat* out [[buffer(0)]],
    const device bfloat* in [[buffer(1)]],
    const device float* scale [[buffer(2)]],  // FP32 precomputed (1 + w)
    constant RmsNormArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int m = int(tgid);
    if (m >= args.M) return;

    const int D = args.D;
    const device bfloat* src = in + size_t(m) * size_t(D);
    device bfloat* dst = out + size_t(m) * size_t(D);

    float sq = 0.0f;
    for (int d = int(tid); d < D; d += 256) {
        const float v = float(src[d]);
        sq += v * v;
    }
    threadgroup float sg_sum[8];
    float s = simd_sum(sq);
    if (lane == 0) sg_sum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum((lane < 8) ? sg_sum[lane] : 0.0f);
        if (lane == 0) sg_sum[0] = rsqrt(t / float(D) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sum[0];

    for (int d = int(tid); d < D; d += 256) {
        dst[d] = bfloat((float(src[d]) * inv_rms) * scale[d]);
    }
}

// MTP fuse_inputs add: out[m, s, d] = proj_emb[m, d] + proj_hid[m, s, d]
kernel void qwen4_mtp_fuse_add_kernel(
    device bfloat* out [[buffer(0)]],
    const device bfloat* proj_emb [[buffer(1)]],  // [M, hidden_size]
    const device bfloat* proj_hid [[buffer(2)]],  // [M * hc_count, hidden_size]
    constant HcMixArgs& args [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int d = int(gid.x);
    const int m = int(gid.y);
    if (d >= args.hidden_size || m >= args.M) return;
    const float ev = float(proj_emb[size_t(m) * size_t(args.hidden_size) + size_t(d)]);
    for (int s = 0; s < args.hc_count; ++s) {
        const size_t idx = (size_t(m) * size_t(args.hc_count) + size_t(s)) * size_t(args.hidden_size) + size_t(d);
        out[idx] = bfloat(ev + float(proj_hid[idx]));
    }
}

struct PleConvMultiArgs {
    int W;
    int C;
    int K;
    int dilation;
    int state_len;
};

// 1 single dispatch covers ALL W=1..8 streams for T=1 Layer-1 PLE dilated Conv1D + residual add!
// Grid: ((C + 255) / 256, W, 1), TG: (256, 1, 1)
kernel void qwen4_ple_dilated_conv_add_multi_kernel(
    device bfloat* hidden_states [[buffer(0)]],  // [W, C] updated in-place
    const device bfloat* gated_val [[buffer(1)]],
    const device bfloat* normed_conv [[buffer(2)]],
    const device bfloat* conv_w [[buffer(3)]],
    device bfloat* st0 [[buffer(4)]],
    device bfloat* st1 [[buffer(5)]],
    device bfloat* st2 [[buffer(6)]],
    device bfloat* st3 [[buffer(7)]],
    device bfloat* st4 [[buffer(8)]],
    device bfloat* st5 [[buffer(9)]],
    device bfloat* st6 [[buffer(10)]],
    device bfloat* st7 [[buffer(11)]],
    constant PleConvMultiArgs& args [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int s = int(gid.y);
    if (c >= args.C || s >= args.W) return;

    device bfloat* conv_state = (s == 0) ? st0 : (s == 1) ? st1 : (s == 2) ? st2 : (s == 3) ? st3
                              : (s == 4) ? st4 : (s == 5) ? st5 : (s == 6) ? st6 : st7;
    const int K = args.K;
    const int D = args.dilation;
    const int S = args.state_len;
    const size_t C = size_t(args.C);

    float w[4];
    for (int k = 0; k < K; ++k) w[k] = float(conv_w[size_t(c) * size_t(K) + size_t(k)]);
    float ring[12];
    for (int i = 0; i < S; ++i) ring[i] = float(conv_state[size_t(i) * C + size_t(c)]);

    const size_t idx = size_t(s) * C + size_t(c);
    const float cur = float(normed_conv[idx]);
    float acc = 0.0f;
    for (int k = 0; k < K - 1; ++k) acc += ring[k * D] * w[k];
    acc += cur * w[K - 1];
    const float conv_out = fast_silu(float(bfloat(acc)));
    hidden_states[idx] = bfloat(float(hidden_states[idx]) + float(gated_val[idx]) + conv_out);

    for (int i = 0; i < S - 1; ++i) conv_state[size_t(i) * C + size_t(c)] = bfloat(ring[i + 1]);
    conv_state[size_t(S - 1) * C + size_t(c)] = bfloat(cur);
}

// Zero-backup Multi-Stream (W = 1..8) MTP Verify-2 PLE dilated Conv1D + residual add!
// Blocked layout [2*W, C]: rows [0..W-1] = anchor (commits conv_state in-place),
// rows [W..2*W-1] = speculative draft (read-only from post-anchor ring, ZERO state mutation!).
// Grid: ((C + 255) / 256, W, 1), TG: (256, 1, 1)
kernel void qwen4_ple_dilated_conv_add_multi_verify2_kernel(
    device bfloat* hidden_states [[buffer(0)]],  // [2*W, C] updated in-place
    const device bfloat* gated_val [[buffer(1)]],
    const device bfloat* normed_conv [[buffer(2)]],
    const device bfloat* conv_w [[buffer(3)]],
    device bfloat* st0 [[buffer(4)]],
    device bfloat* st1 [[buffer(5)]],
    device bfloat* st2 [[buffer(6)]],
    device bfloat* st3 [[buffer(7)]],
    device bfloat* st4 [[buffer(8)]],
    device bfloat* st5 [[buffer(9)]],
    device bfloat* st6 [[buffer(10)]],
    device bfloat* st7 [[buffer(11)]],
    constant PleConvMultiArgs& args [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int s = int(gid.y);
    if (c >= args.C || s >= args.W) return;

    device bfloat* conv_state = (s == 0) ? st0 : (s == 1) ? st1 : (s == 2) ? st2 : (s == 3) ? st3
                              : (s == 4) ? st4 : (s == 5) ? st5 : (s == 6) ? st6 : st7;
    const int K = args.K;
    const int D = args.dilation;
    const int S = args.state_len;
    const size_t C = size_t(args.C);

    float w[4];
    for (int k = 0; k < K; ++k) w[k] = float(conv_w[size_t(c) * size_t(K) + size_t(k)]);
    float ring[12];
    for (int i = 0; i < S; ++i) ring[i] = float(conv_state[size_t(i) * C + size_t(c)]);

    // Step 0: Anchor row s -> compute & commit conv_state in-place!
    const size_t idx0 = size_t(s) * C + size_t(c);
    const float cur0 = float(normed_conv[idx0]);
    float acc0 = 0.0f;
    for (int k = 0; k < K - 1; ++k) acc0 += ring[k * D] * w[k];
    acc0 += cur0 * w[K - 1];
    hidden_states[idx0] = bfloat(float(hidden_states[idx0]) + float(gated_val[idx0]) + fast_silu(float(bfloat(acc0))));

    for (int i = 0; i < S - 1; ++i) {
        ring[i] = ring[i + 1];
        conv_state[size_t(i) * C + size_t(c)] = bfloat(ring[i]);
    }
    ring[S - 1] = cur0;
    conv_state[size_t(S - 1) * C + size_t(c)] = bfloat(cur0);

    // Step 1: Draft row (W + s) -> READ-ONLY from post-anchor ring (NO state mutation!)
    const size_t idx1 = size_t(args.W + s) * C + size_t(c);
    const float cur1 = float(normed_conv[idx1]);
    float acc1 = 0.0f;
    for (int k = 0; k < K - 1; ++k) acc1 += ring[k * D] * w[k];
    acc1 += cur1 * w[K - 1];
    hidden_states[idx1] = bfloat(float(hidden_states[idx1]) + float(gated_val[idx1]) + fast_silu(float(bfloat(acc1))));
}



// =============================================================================
// Pass 5 HLO Vectorized (bfloat4 / float4) Hyper-Connection Kernels
// =============================================================================

// Vectorized deferred residual writeback + RMSNorm (4x fewer memory transactions vs scalar!).
// Requires hidden_size % 4 == 0 (D = 2048 -> 2 x bfloat4 per thread across 256 threads).
// Grid: (hc_count, M, 1), TG: (256, 1, 1)
kernel void qwen4_hc_write_and_norm_vec4_kernel(
    device bfloat* hyper_in [[buffer(0)]],
    device bfloat* normed_out [[buffer(1)]],
    const device bfloat* branch [[buffer(2)]],
    const device float* inj_w [[buffer(3)]],
    const device float* norm_scale [[buffer(4)]],
    constant HcWriteNormArgs& args [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int s = int(tgid.x);
    const int m = int(tgid.y);
    if (s >= args.hc_count || m >= args.M) return;

    const int D = args.hidden_size;
    const int D4 = D >> 2;
    const size_t base4 = ((size_t(m) * size_t(args.hc_count) + size_t(s)) * size_t(D)) >> 2;
    device bfloat4* h4 = reinterpret_cast<device bfloat4*>(hyper_in) + base4;
    device bfloat4* n4 = reinterpret_cast<device bfloat4*>(normed_out) + base4;
    const device bfloat4* b4 = reinterpret_cast<const device bfloat4*>(branch) + (size_t(m) * size_t(D4));
    const device float4* sc4 = reinterpret_cast<const device float4*>(norm_scale) + (size_t(s) * size_t(D4));

    const float iw = args.has_write ? inj_w[m * args.hc_count + s] : 0.0f;

    float4 vals[4];
    float sq = 0.0f;
    int n_it = 0;
    for (int d4 = int(tid); d4 < D4; d4 += 256) {
        float4 v = float4(h4[d4]);
        if (args.has_write) {
            bfloat4 bv = bfloat4(v + float4(b4[d4]) * iw);
            h4[d4] = bv;
            v = float4(bv);
        }
        if (n_it < 4) vals[n_it] = v;
        ++n_it;
        sq += dot(v, v);
    }

    threadgroup float sg_sum[8];
    const float ssum = simd_sum(sq);
    if (lane == 0) sg_sum[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < 8) ? sg_sum[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) sg_sum[0] = rsqrt(t / float(D) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sum[0];

    int k = 0;
    for (int d4 = int(tid); d4 < D4; d4 += 256) {
        const float4 v = (k < 4) ? vals[k] : float4(h4[d4]);
        ++k;
        n4[d4] = bfloat4((v * inv_rms) * sc4[d4]);
    }
}

// Vectorized stream mixing: mixed_out[m, d] = mean_s(sigmoid(mix_up[m, s, d]) * normed[m, s, d]).
// Grid: ((hidden_size / 4 + 255) / 256, M, 1), TG: (256, 1, 1)
kernel void qwen4_hc_mix_streams_vec4_kernel(
    device bfloat* mixed_out [[buffer(0)]],
    const device bfloat* normed [[buffer(1)]],
    const device bfloat* mix_up [[buffer(2)]],
    constant HcMixArgs& args [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int D4 = args.hidden_size >> 2;
    const int d4 = int(gid.x);
    const int m = int(gid.y);
    if (d4 >= D4 || m >= args.M) return;

    const device bfloat4* n4 = reinterpret_cast<const device bfloat4*>(normed);
    const device bfloat4* mu4 = reinterpret_cast<const device bfloat4*>(mix_up);
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(mixed_out);

    const size_t row_base4 = size_t(m) * size_t(args.hc_count * D4);
    float4 sum = float4(0.0f);
    for (int s = 0; s < args.hc_count; ++s) {
        const size_t idx4 = row_base4 + size_t(s * D4 + d4);
        const float4 mv = float4(mu4[idx4]);
        const float4 g = float4(fast_sigmoid(mv.x), fast_sigmoid(mv.y), fast_sigmoid(mv.z), fast_sigmoid(mv.w));
        sum += g * float4(n4[idx4]);
    }
    out4[size_t(m) * size_t(D4) + size_t(d4)] = bfloat4(sum / float(args.hc_count));
}


// =============================================================================
// Round 2: Zero-Backup Tree-Verify PLE & Multi-Stream Verify-K PLE Kernels!
// =============================================================================

struct PleConvTreeArgs {
    int T;            // number of tree nodes (1..8)
    int C;
    int K;
    int dilation;
    int state_len;
    int parent[8];    // parent[0] = -1, 0 <= parent[t] < t
};

// Zero-backup Tree-Verify PLE dilated Conv1D + residual add (T = 1..8 tree nodes).
// Node 0 (anchor) commits conv_state in-place; nodes 1..T-1 read exact ancestor taps (ZERO mutation!).
// Grid: ((C + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void qwen4_ple_dilated_conv_add_tree_kernel(
    device bfloat* hidden_states [[buffer(0)]],  // [T, C] updated in-place
    device bfloat* conv_state [[buffer(1)]],     // [state_len, C] updated for node 0 ONLY
    const device bfloat* gated_val [[buffer(2)]],
    const device bfloat* normed_conv [[buffer(3)]],
    const device bfloat* conv_w [[buffer(4)]],
    constant PleConvTreeArgs& args [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= args.C) return;

    const int K = args.K;
    const int D = args.dilation;
    const int S = args.state_len;
    const size_t C = size_t(args.C);

    float w[4];
    for (int k = 0; k < K; ++k) w[k] = float(conv_w[size_t(c) * size_t(K) + size_t(k)]);
    float ring_pre[12];
    for (int i = 0; i < S; ++i) ring_pre[i] = float(conv_state[size_t(i) * C + size_t(c)]);

    float nval[8];
    for (int t = 0; t < args.T; ++t) nval[t] = float(normed_conv[size_t(t) * C + size_t(c)]);

    for (int t = 0; t < args.T; ++t) {
        float acc = nval[t] * w[K - 1];
        for (int k = 0; k < K - 1; ++k) {
            const int lag = (K - 1 - k) * D;
            int node = t;
            int rem = lag;
            while (rem > 0 && node >= 0) {
                node = args.parent[node];
                --rem;
            }
            float tap = 0.0f;
            if (node >= 0) {
                tap = nval[node];
            } else {
                // rem == 0 means 1 step before node 0 -> ring_pre[S - 1]; rem == r -> ring_pre[S - 1 - r]
                const int r_idx = S - 1 - rem;
                tap = (r_idx >= 0 && r_idx < S) ? ring_pre[r_idx] : 0.0f;
            }
            acc += tap * w[k];
        }
        const size_t idx = size_t(t) * C + size_t(c);
        hidden_states[idx] = bfloat(float(hidden_states[idx]) + float(gated_val[idx]) + fast_silu(float(bfloat(acc))));
    }

    // Commit ONLY node 0 (anchor) into conv_state!
    for (int i = 0; i < S - 1; ++i) conv_state[size_t(i) * C + size_t(c)] = bfloat(ring_pre[i + 1]);
    conv_state[size_t(S - 1) * C + size_t(c)] = bfloat(nval[0]);
}

struct PleConvMultiKArgs {
    int W;
    int T_per;        // K + 1 tokens per stream (2..8), contiguous row layout r = s * T_per + t
    int C;
    int K;
    int dilation;
    int state_len;
};

// Zero-backup Multi-Stream Verify-K PLE dilated Conv1D (W streams x T_per rows <= 16).
// Row layout: [W, T_per, C]. t=0 per stream commits conv_state in-place; t=1..T_per-1 run read-only!
// Grid: ((C + 255) / 256, W, 1), TG: (256, 1, 1)
kernel void qwen4_ple_dilated_conv_add_multi_verify_k_kernel(
    device bfloat* hidden_states [[buffer(0)]],
    const device bfloat* gated_val [[buffer(1)]],
    const device bfloat* normed_conv [[buffer(2)]],
    const device bfloat* conv_w [[buffer(3)]],
    device bfloat* st0 [[buffer(4)]],
    device bfloat* st1 [[buffer(5)]],
    device bfloat* st2 [[buffer(6)]],
    device bfloat* st3 [[buffer(7)]],
    device bfloat* st4 [[buffer(8)]],
    device bfloat* st5 [[buffer(9)]],
    device bfloat* st6 [[buffer(10)]],
    device bfloat* st7 [[buffer(11)]],
    constant PleConvMultiKArgs& args [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int s = int(gid.y);
    if (c >= args.C || s >= args.W) return;

    device bfloat* conv_state = (s == 0) ? st0 : (s == 1) ? st1 : (s == 2) ? st2 : (s == 3) ? st3
                              : (s == 4) ? st4 : (s == 5) ? st5 : (s == 6) ? st6 : st7;
    const int K = args.K;
    const int D = args.dilation;
    const int S = args.state_len;
    const size_t C = size_t(args.C);

    float w[4];
    for (int k = 0; k < K; ++k) w[k] = float(conv_w[size_t(c) * size_t(K) + size_t(k)]);
    float ring[12];
    for (int i = 0; i < S; ++i) ring[i] = float(conv_state[size_t(i) * C + size_t(c)]);

    for (int t = 0; t < args.T_per; ++t) {
        const size_t idx = size_t(s * args.T_per + t) * C + size_t(c);
        const float cur = float(normed_conv[idx]);
        float acc = 0.0f;
        for (int k = 0; k < K - 1; ++k) acc += ring[k * D] * w[k];
        acc += cur * w[K - 1];
        hidden_states[idx] = bfloat(float(hidden_states[idx]) + float(gated_val[idx]) + fast_silu(float(bfloat(acc))));

        for (int i = 0; i < S - 1; ++i) ring[i] = ring[i + 1];
        ring[S - 1] = cur;
        if (t == 0) {
            for (int i = 0; i < S; ++i) conv_state[size_t(i) * C + size_t(c)] = bfloat(ring[i]);
        }
    }
}
