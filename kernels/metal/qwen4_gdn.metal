#include "qwen4_common.h"

// =============================================================================
// Gated DeltaNet (30/40 layers) Native Apple9 Metal Kernels
// =============================================================================

struct GdnConvArgs {
    int T;          // sequence length (1 for decode, chunk for prefill)
    int C;          // 8192 = 2 * key_dim (2048) + value_dim (4096)
    int K;          // 4 (linear_conv_kernel_dim)
    int in_stride;  // row stride of mixed_qkv (>= C; 12352 when reading fused in_proj_all directly!)
};

// Causal depthwise conv1d (k=4) + SiLU on mixed_qkv [T, C], updating conv_state [3, C] in-place.
// One thread per channel c -> zero races, register-resident state across T!
// Grid: ((C + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void qwen4_gdn_conv_silu_kernel(
    device bfloat* conv_out [[buffer(0)]],        // [T, C]
    device bfloat* conv_state [[buffer(1)]],      // [K-1, C] updated in-place
    const device bfloat* mixed_qkv [[buffer(2)]], // [T, C]
    const device bfloat* conv_w [[buffer(3)]],    // [C, K]
    constant GdnConvArgs& args [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= args.C) return;

    const int K = args.K;  // 4
    const int S = K - 1;   // 3
    const int C = args.C;
    const int T = args.T;

    float w0 = float(conv_w[size_t(c) * 4 + 0]);
    float w1 = float(conv_w[size_t(c) * 4 + 1]);
    float w2 = float(conv_w[size_t(c) * 4 + 2]);
    float w3 = float(conv_w[size_t(c) * 4 + 3]);

    float s0 = float(conv_state[0 * size_t(C) + size_t(c)]);
    float s1 = float(conv_state[1 * size_t(C) + size_t(c)]);
    float s2 = float(conv_state[2 * size_t(C) + size_t(c)]);

    const int in_stride = (args.in_stride > 0) ? args.in_stride : C;
    for (int t = 0; t < T; ++t) {
        const size_t src_idx = size_t(t) * size_t(in_stride) + size_t(c);
        const size_t dst_idx = size_t(t) * size_t(C) + size_t(c);
        const float cur = float(mixed_qkv[src_idx]);
        const float acc = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
        conv_out[dst_idx] = bfloat(fast_silu(float(bfloat(acc))));
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    if (S == 3) {
        conv_state[0 * size_t(C) + size_t(c)] = bfloat(s0);
        conv_state[1 * size_t(C) + size_t(c)] = bfloat(s1);
        conv_state[2 * size_t(C) + size_t(c)] = bfloat(s2);
    }
}

// Zero-Backup 1-Way Speculative Verify-K Conv1D + SiLU (T = K + 1 >= 2):
// Row 0 (anchor) updates conv_state IN-PLACE; draft rows 1..T-1 execute in registers
// read-only without mutating conv_state. Eliminates 1-way backup/restore copies!
// Grid: ((C + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void qwen4_gdn_conv_silu_verify_k_kernel(
    device bfloat* conv_out [[buffer(0)]],        // [T, C]
    device bfloat* conv_state [[buffer(1)]],      // [K-1, C] updated in-place for row 0 only
    const device bfloat* mixed_qkv [[buffer(2)]], // [T, C]
    const device bfloat* conv_w [[buffer(3)]],    // [C, K]
    constant GdnConvArgs& args [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= args.C) return;

    const int S = args.K - 1;  // 3
    const int C = args.C;
    const int T = args.T;

    const float w0 = float(conv_w[size_t(c) * 4 + 0]);
    const float w1 = float(conv_w[size_t(c) * 4 + 1]);
    const float w2 = float(conv_w[size_t(c) * 4 + 2]);
    const float w3 = float(conv_w[size_t(c) * 4 + 3]);

    float s0 = float(conv_state[0 * size_t(C) + size_t(c)]);
    float s1 = float(conv_state[1 * size_t(C) + size_t(c)]);
    float s2 = float(conv_state[2 * size_t(C) + size_t(c)]);

    for (int t = 0; t < T; ++t) {
        const size_t idx = size_t(t) * size_t(C) + size_t(c);
        const float cur = float(mixed_qkv[idx]);
        const float acc = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
        conv_out[idx] = bfloat(fast_silu(float(bfloat(acc))));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (t == 0 && S == 3) {
            conv_state[0 * size_t(C) + size_t(c)] = bfloat(s0);
            conv_state[1 * size_t(C) + size_t(c)] = bfloat(s1);
            conv_state[2 * size_t(C) + size_t(c)] = bfloat(s2);
        }
    }
}

struct GdnPrepArgs {
    int M;         // total token rows (T for single stream, ways for multi-stream)
    int Hk;        // 16
    int Dk;        // 128
    int Hv;        // 32
    int Dv;        // 128
    int C;         // 8192 = 2*Hk*Dk + Hv*Dv
    int ab_stride; // row stride of a_in/b_in (>= Hv; 12352 when reading fused in_proj_all directly!)
};

// In-place L2 normalization of Q (scaled by 1/sqrt(Dk)) and K inside conv_out [M, C],
// PLUS compute g[m, hv] = exp(-exp(A_log[hv]) * softplus(a[m, hv] + dt_bias[hv]))
// and beta[m, hv] = sigmoid(b[m, hv]).
// Grid: (2 * Hk + 1, M, 1), TG: (32, 1, 1)
//   tgid.x in [0 .. Hk-1]     -> Q head h
//   tgid.x in [Hk .. 2*Hk-1]  -> K head (h - Hk)
//   tgid.x == 2 * Hk          -> g & beta for all Hv=32 heads!
kernel void qwen4_gdn_qk_norm_gates_kernel(
    device bfloat* conv_out [[buffer(0)]],   // [M, C] Q and K normalized in-place
    device float* g_out [[buffer(1)]],       // [M, Hv] FP32
    device float* beta_out [[buffer(2)]],    // [M, Hv] FP32
    const device bfloat* a_in [[buffer(3)]], // [M, Hv] BF16
    const device bfloat* b_in [[buffer(4)]], // [M, Hv] BF16
    const device float* A_log [[buffer(5)]], // [Hv] FP32
    const device float* dt_bias [[buffer(6)]], // [Hv] FP32
    constant GdnPrepArgs& args [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int m = int(tgid.y);
    if (m >= args.M) return;

    const int block = int(tgid.x);
    const int Hk = args.Hk;
    const int Dk = args.Dk;  // 128

    if (block == 2 * Hk) {
        if (int(lane) < args.Hv) {
            const int ab_s = (args.ab_stride > 0) ? args.ab_stride : args.Hv;
            const size_t in_idx = size_t(m) * size_t(ab_s) + size_t(lane);
            const size_t out_idx = size_t(m) * size_t(args.Hv) + size_t(lane);
            const float av = float(a_in[in_idx]) + dt_bias[lane];
            const float sp = fast_softplus(av);
            g_out[out_idx] = exp(-exp(A_log[lane]) * sp);
            beta_out[out_idx] = fast_sigmoid(float(b_in[in_idx]));
        }
        return;
    }

    const bool is_q = (block < Hk);
    const int h = is_q ? block : (block - Hk);
    const int key_dim = Hk * Dk;
    device bfloat* vec = conv_out + size_t(m) * size_t(args.C) +
                         size_t(is_q ? (h * Dk) : (key_dim + h * Dk));

    // Dk = 128 -> 4 elements per lane
    float v0 = float(vec[lane * 4 + 0]);
    float v1 = float(vec[lane * 4 + 1]);
    float v2 = float(vec[lane * 4 + 2]);
    float v3 = float(vec[lane * 4 + 3]);
    const float sq = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    const float inv = rsqrt(sq + 1e-6f) * (is_q ? rsqrt(float(Dk)) : 1.0f);
    vec[lane * 4 + 0] = bfloat(v0 * inv);
    vec[lane * 4 + 1] = bfloat(v1 * inv);
    vec[lane * 4 + 2] = bfloat(v2 * inv);
    vec[lane * 4 + 3] = bfloat(v3 * inv);
}

struct GdnRecurArgs {
    int T;       // sequence length (1 for decode, chunk for prefill)
    int Hk;      // 16
    int Dk;      // 128
    int Hv;      // 32
    int Dv;      // 128
    int C;       // 8192 (stride of conv_out per timestep)
};

// Packed Apple9 Gated DeltaNet Recurrence (bit-identical reduction tree to MLX packed kernel!).
// 8 independent Dv rows per simdgroup (4 lanes per row, 32 contiguous Dk elements per lane).
// For Dv=128: 16 row-groups per head, Hv=32 heads => 512 simdgroups => saturates 20 Apple9 GPU cores!
// Grid: (1, Dv / 8, Hv) = (1, 16, 32), TG: (32, 1, 1) (or 4 simdgroups/TG: Grid=(1, 4, 32), TG=(128, 1, 1)).
kernel void qwen4_gdn_recurrence_kernel(
    device bfloat* y_out [[buffer(0)]],        // [T, Hv * Dv]
    device float* state_io [[buffer(1)]],      // [Hv, Dv, Dk] FP32 updated in-place
    const device bfloat* conv_out [[buffer(2)]], // [T, C] containing [Q(2048), K(2048), V(4096)]
    const device float* g_in [[buffer(3)]],    // [T, Hv] FP32
    const device float* beta_in [[buffer(4)]], // [T, Hv] FP32
    constant GdnRecurArgs& args [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int hv = int(tgid.z);
    if (hv >= args.Hv) return;

    const int hk = hv / (args.Hv / args.Hk);  // 32 / 16 = 2 -> hk = hv >> 1
    const int row_in_sg = int(lane >> 2);     // 0..7
    const int lane_in_row = int(lane & 3);    // 0..3
    const int dv = (int(tgid.y) * 4 + int(sg)) * 8 + row_in_sg;
    if (dv >= args.Dv) return;

    const int key_dim = args.Hk * args.Dk;    // 2048
    const int val_off = 2 * key_dim;          // 4096
    const int dk_base = lane_in_row * 32;     // 0, 32, 64, 96

    device float* st_ptr = state_io + (size_t(hv) * size_t(args.Dv) + size_t(dv)) * size_t(args.Dk) + dk_base;
    float st[32];
    for (int i = 0; i < 32; ++i) st[i] = st_ptr[i];

    for (int t = 0; t < args.T; ++t) {
        const device bfloat* row = conv_out + size_t(t) * size_t(args.C);
        const device bfloat* q_ptr = row + hk * args.Dk + dk_base;
        const device bfloat* k_ptr = row + key_dim + hk * args.Dk + dk_base;
        const float v_val = float(row[val_off + hv * args.Dv + dv]);

        const float gt = g_in[size_t(t) * size_t(args.Hv) + size_t(hv)];
        const float bt = beta_in[size_t(t) * size_t(args.Hv) + size_t(hv)];

        // Partials in 8 groups of 4 (ascending pairwise tree matches simd_sum order)
        float part[8];
        for (int pb = 0; pb < 8; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = pb * 4 + i;
                st[e] *= gt;
                acc += st[e] * float(k_ptr[e]);
            }
            part[pb] = acc;
        }
        float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) +
                       ((part[4] + part[5]) + (part[6] + part[7]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        const float delta = (v_val - kv_mem) * bt;

        for (int pb = 0; pb < 8; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = pb * 4 + i;
                st[e] = fma(float(k_ptr[e]), delta, st[e]);
                acc += st[e] * float(q_ptr[e]);
            }
            part[pb] = acc;
        }
        float out = ((part[0] + part[1]) + (part[2] + part[3])) +
                    ((part[4] + part[5]) + (part[6] + part[7]));
        out += simd_shuffle_xor(out, 1);
        out += simd_shuffle_xor(out, 2);

        if (lane_in_row == 0) {
            y_out[size_t(t) * size_t(args.Hv * args.Dv) + size_t(hv * args.Dv + dv)] = bfloat(out);
        }
    }

    for (int i = 0; i < 32; ++i) st_ptr[i] = st[i];
}

// Zero-Backup 1-Way Speculative Verify-K GDN Recurrence (T = K + 1 >= 2):
// Row 0 (anchor) commits state_io IN-PLACE; draft rows 1..T-1 evolve in registers only!
// Eliminates 62.9 MiB pre-verify backup AND 62.9 MiB post-verify restore D2D copies!
// Grid: (1, (Dv + 31) / 32, Hv), TG: (128, 1, 1)
kernel void qwen4_gdn_recurrence_verify_k_kernel(
    device bfloat* y_out [[buffer(0)]],          // [T, Hv * Dv]
    device float* state_io [[buffer(1)]],        // [Hv, Dv, Dk] FP32 updated for row 0 only
    const device bfloat* conv_out [[buffer(2)]], // [T, C]
    const device float* g_in [[buffer(3)]],      // [T, Hv]
    const device float* beta_in [[buffer(4)]],   // [T, Hv]
    constant GdnRecurArgs& args [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int hv = int(tgid.z);
    if (hv >= args.Hv) return;

    const int hk = hv / (args.Hv / args.Hk);
    const int row_in_sg = int(lane >> 2);
    const int lane_in_row = int(lane & 3);
    const int dv = (int(tgid.y) * 4 + int(sg)) * 8 + row_in_sg;
    if (dv >= args.Dv) return;

    const int key_dim = args.Hk * args.Dk;
    const int val_off = 2 * key_dim;
    const int dk_base = lane_in_row * 32;

    device float* st_ptr = state_io + (size_t(hv) * size_t(args.Dv) + size_t(dv)) * size_t(args.Dk) + dk_base;
    float st[32];
    for (int i = 0; i < 32; ++i) st[i] = st_ptr[i];

    for (int t = 0; t < args.T; ++t) {
        const device bfloat* row = conv_out + size_t(t) * size_t(args.C);
        const device bfloat* q_ptr = row + hk * args.Dk + dk_base;
        const device bfloat* k_ptr = row + key_dim + hk * args.Dk + dk_base;
        const float v_val = float(row[val_off + hv * args.Dv + dv]);

        const float gt = g_in[size_t(t) * size_t(args.Hv) + size_t(hv)];
        const float bt = beta_in[size_t(t) * size_t(args.Hv) + size_t(hv)];

        float part[8];
        for (int pb = 0; pb < 8; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = pb * 4 + i;
                st[e] *= gt;
                acc += st[e] * float(k_ptr[e]);
            }
            part[pb] = acc;
        }
        float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) +
                       ((part[4] + part[5]) + (part[6] + part[7]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        const float delta = (v_val - kv_mem) * bt;

        for (int pb = 0; pb < 8; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = pb * 4 + i;
                st[e] = fma(float(k_ptr[e]), delta, st[e]);
                if (t == 0) st_ptr[e] = st[e];
                acc += st[e] * float(q_ptr[e]);
            }
            part[pb] = acc;
        }
        float out = ((part[0] + part[1]) + (part[2] + part[3])) +
                    ((part[4] + part[5]) + (part[6] + part[7]));
        out += simd_shuffle_xor(out, 1);
        out += simd_shuffle_xor(out, 2);

        if (lane_in_row == 0) {
            y_out[size_t(t) * size_t(args.Hv * args.Dv) + size_t(hv * args.Dv + dv)] = bfloat(out);
        }
    }
}

struct GdnGatedNormArgs {
    int M;
    int Hv;            // 32
    int Dv;            // 128
    int use_sigmoid;   // 1 for Qwen4 (output_gate_type == "sigmoid")
    float eps;         // 1e-6
    int z_stride;      // row stride of z_in (>= Hv*Dv; 12352 when reading fused in_proj_all directly!)
};

// Qwen4ExpRMSNormGated: y_out[m, hv, d] = rms_norm(y_in[m, hv], norm_w, eps) * sigmoid(z[m, hv, d])
// Grid: (Hv, M, 1), TG: (32, 1, 1)
kernel void qwen4_gdn_gated_rmsnorm_kernel(
    device bfloat* y_io [[buffer(0)]],       // [M, Hv * Dv] updated in-place
    const device bfloat* z_in [[buffer(1)]], // [M, Hv * Dv]
    const device float* norm_w [[buffer(2)]],// [Dv] FP32 direct gamma
    constant GdnGatedNormArgs& args [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int hv = int(tgid.x);
    const int m = int(tgid.y);
    if (hv >= args.Hv || m >= args.M) return;

    const int Dv = args.Dv;  // 128 -> 4 elems per lane
    const int z_s = (args.z_stride > 0) ? args.z_stride : (args.Hv * Dv);
    const size_t y_base = (size_t(m) * size_t(args.Hv) + size_t(hv)) * size_t(Dv);
    const size_t z_base = size_t(m) * size_t(z_s) + size_t(hv) * size_t(Dv);
    device bfloat* y_ptr = y_io + y_base;
    const device bfloat* z_ptr = z_in + z_base;

    float v[4], z[4];
    float sq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int d = int(lane) * 4 + i;
        v[i] = float(y_ptr[d]);
        z[i] = float(z_ptr[d]);
        sq += v[i] * v[i];
    }
    const float inv_rms = rsqrt(simd_sum(sq) / float(Dv) + args.eps);
    for (int i = 0; i < 4; ++i) {
        const int d = int(lane) * 4 + i;
        const float yn = (v[i] * inv_rms) * norm_w[d];
        const float g = args.use_sigmoid ? fast_sigmoid(z[i]) : fast_silu(z[i]);
        y_ptr[d] = bfloat(yn * g);
    }
}

// =============================================================================
// Single-Dispatch Multi-Stream (W = 1..8) GDN Conv1D + Recurrence Kernels!
// =============================================================================

struct GdnMultiArgs {
    int W;
    int Hk;
    int Dk;
    int Hv;
    int Dv;
    int C;
    int K;
};

// 1 single dispatch covers ALL W=1..8 streams for T=1 GDN Conv1D + SiLU!
// Grid: ((C + 255) / 256, W, 1), TG: (256, 1, 1)
kernel void qwen4_gdn_conv_silu_multi_kernel(
    device bfloat* conv_out [[buffer(0)]],        // [W, C]
    const device bfloat* mixed_qkv [[buffer(1)]], // [W, C]
    const device bfloat* conv_w [[buffer(2)]],    // [C, K]
    device bfloat* st0 [[buffer(3)]],
    device bfloat* st1 [[buffer(4)]],
    device bfloat* st2 [[buffer(5)]],
    device bfloat* st3 [[buffer(6)]],
    device bfloat* st4 [[buffer(7)]],
    device bfloat* st5 [[buffer(8)]],
    device bfloat* st6 [[buffer(9)]],
    device bfloat* st7 [[buffer(10)]],
    constant GdnMultiArgs& args [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int s = int(gid.y);
    if (c >= args.C || s >= args.W) return;

    device bfloat* st = (s == 0) ? st0 : (s == 1) ? st1 : (s == 2) ? st2 : (s == 3) ? st3
                      : (s == 4) ? st4 : (s == 5) ? st5 : (s == 6) ? st6 : st7;
    const size_t C = size_t(args.C);
    const float w0 = float(conv_w[size_t(c) * 4 + 0]);
    const float w1 = float(conv_w[size_t(c) * 4 + 1]);
    const float w2 = float(conv_w[size_t(c) * 4 + 2]);
    const float w3 = float(conv_w[size_t(c) * 4 + 3]);

    const float s0 = float(st[0 * C + size_t(c)]);
    const float s1 = float(st[1 * C + size_t(c)]);
    const float s2 = float(st[2 * C + size_t(c)]);
    const size_t idx = size_t(s) * C + size_t(c);
    const float cur = float(mixed_qkv[idx]);
    const float acc = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
    conv_out[idx] = bfloat(fast_silu(float(bfloat(acc))));

    st[0 * C + size_t(c)] = bfloat(s1);
    st[1 * C + size_t(c)] = bfloat(s2);
    st[2 * C + size_t(c)] = bfloat(cur);
}

// 1 single dispatch covers ALL W=1..8 streams for T=1 GDN Recurrence!
// Grid: (W, Dv / 32, Hv), TG: (128, 1, 1)
kernel void qwen4_gdn_recurrence_multi_kernel(
    device bfloat* y_out [[buffer(0)]],           // [W, Hv * Dv]
    const device bfloat* conv_out [[buffer(1)]],  // [W, C]
    const device float* g_in [[buffer(2)]],       // [W, Hv]
    const device float* beta_in [[buffer(3)]],    // [W, Hv]
    device float* st0 [[buffer(4)]],
    device float* st1 [[buffer(5)]],
    device float* st2 [[buffer(6)]],
    device float* st3 [[buffer(7)]],
    device float* st4 [[buffer(8)]],
    device float* st5 [[buffer(9)]],
    device float* st6 [[buffer(10)]],
    device float* st7 [[buffer(11)]],
    constant GdnMultiArgs& args [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int s = int(tgid.x);
    const int hv = int(tgid.z);
    if (s >= args.W || hv >= args.Hv) return;

    const int hk = hv / (args.Hv / args.Hk);
    const int row_in_sg = int(lane >> 2);
    const int lane_in_row = int(lane & 3);
    const int dv = (int(tgid.y) * 4 + int(sg)) * 8 + row_in_sg;
    if (dv >= args.Dv) return;

    device float* state_io = (s == 0) ? st0 : (s == 1) ? st1 : (s == 2) ? st2 : (s == 3) ? st3
                           : (s == 4) ? st4 : (s == 5) ? st5 : (s == 6) ? st6 : st7;

    const int key_dim = args.Hk * args.Dk;
    const int val_off = 2 * key_dim;
    const int dk_base = lane_in_row * 32;

    device float* st_ptr = state_io + (size_t(hv) * size_t(args.Dv) + size_t(dv)) * size_t(args.Dk) + dk_base;
    const device bfloat* row = conv_out + size_t(s) * size_t(args.C);
    const device bfloat* q_ptr = row + hk * args.Dk + dk_base;
    const device bfloat* k_ptr = row + key_dim + hk * args.Dk + dk_base;
    const float v_val = float(row[val_off + hv * args.Dv + dv]);
    const float gt = g_in[size_t(s) * size_t(args.Hv) + size_t(hv)];
    const float bt = beta_in[size_t(s) * size_t(args.Hv) + size_t(hv)];

    float st[32];
    float part[8];
    for (int pb = 0; pb < 8; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int e = pb * 4 + i;
            st[e] = st_ptr[e] * gt;
            acc += st[e] * float(k_ptr[e]);
        }
        part[pb] = acc;
    }
    float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) +
                   ((part[4] + part[5]) + (part[6] + part[7]));
    kv_mem += simd_shuffle_xor(kv_mem, 1);
    kv_mem += simd_shuffle_xor(kv_mem, 2);

    const float delta = (v_val - kv_mem) * bt;

    for (int pb = 0; pb < 8; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int e = pb * 4 + i;
            st[e] = fma(float(k_ptr[e]), delta, st[e]);
            st_ptr[e] = st[e];
            acc += st[e] * float(q_ptr[e]);
        }
        part[pb] = acc;
    }
    float out = ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
    out += simd_shuffle_xor(out, 1);
    out += simd_shuffle_xor(out, 2);

    if (lane_in_row == 0) {
        y_out[size_t(s) * size_t(args.Hv * args.Dv) + size_t(hv * args.Dv + dv)] = bfloat(out);
    }
}

// =============================================================================
// Zero-Backup Multi-Stream (W = 1..8) MTP Verify-2 GDN Conv1D + Recurrence!
// Blocked layout [2*W, ...]: rows [0..W-1] = anchor (commits state in-place),
// rows [W..2*W-1] = draft (read-only from post-anchor register state, ZERO state mutation!).
// Eliminates 369 MiB backup slabs and all rollback copies on rejected drafts!
// =============================================================================

// Grid: ((C + 255) / 256, W, 1), TG: (256, 1, 1)
kernel void qwen4_gdn_conv_silu_multi_verify2_kernel(
    device bfloat* conv_out [[buffer(0)]],        // [2*W, C]
    const device bfloat* mixed_qkv [[buffer(1)]], // [2*W, C]
    const device bfloat* conv_w [[buffer(2)]],    // [C, K]
    device bfloat* st0 [[buffer(3)]],
    device bfloat* st1 [[buffer(4)]],
    device bfloat* st2 [[buffer(5)]],
    device bfloat* st3 [[buffer(6)]],
    device bfloat* st4 [[buffer(7)]],
    device bfloat* st5 [[buffer(8)]],
    device bfloat* st6 [[buffer(9)]],
    device bfloat* st7 [[buffer(10)]],
    constant GdnMultiArgs& args [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int s = int(gid.y);
    if (c >= args.C || s >= args.W) return;

    device bfloat* st = (s == 0) ? st0 : (s == 1) ? st1 : (s == 2) ? st2 : (s == 3) ? st3
                      : (s == 4) ? st4 : (s == 5) ? st5 : (s == 6) ? st6 : st7;
    const size_t C = size_t(args.C);
    const float w0 = float(conv_w[size_t(c) * 4 + 0]);
    const float w1 = float(conv_w[size_t(c) * 4 + 1]);
    const float w2 = float(conv_w[size_t(c) * 4 + 2]);
    const float w3 = float(conv_w[size_t(c) * 4 + 3]);

    const float s0 = float(st[0 * C + size_t(c)]);
    const float s1 = float(st[1 * C + size_t(c)]);
    const float s2 = float(st[2 * C + size_t(c)]);

    // Step 0: Anchor row s -> commit conv_state in-place!
    const size_t idx0 = size_t(s) * C + size_t(c);
    const float cur0 = float(mixed_qkv[idx0]);
    const float acc0 = s0 * w0 + s1 * w1 + s2 * w2 + cur0 * w3;
    conv_out[idx0] = bfloat(fast_silu(float(bfloat(acc0))));
    st[0 * C + size_t(c)] = bfloat(s1);
    st[1 * C + size_t(c)] = bfloat(s2);
    st[2 * C + size_t(c)] = bfloat(cur0);

    // Step 1: Draft row (W + s) -> READ-ONLY from (s1, s2, cur0), NO state write!
    const size_t idx1 = size_t(args.W + s) * C + size_t(c);
    const float cur1 = float(mixed_qkv[idx1]);
    const float acc1 = s1 * w0 + s2 * w1 + cur0 * w2 + cur1 * w3;
    conv_out[idx1] = bfloat(fast_silu(float(bfloat(acc1))));
}

// Grid: (W, Dv / 32, Hv), TG: (128, 1, 1)
kernel void qwen4_gdn_recurrence_multi_verify2_kernel(
    device bfloat* y_out [[buffer(0)]],           // [2*W, Hv * Dv]
    const device bfloat* conv_out [[buffer(1)]],  // [2*W, C]
    const device float* g_in [[buffer(2)]],       // [2*W, Hv]
    const device float* beta_in [[buffer(3)]],    // [2*W, Hv]
    device float* st0 [[buffer(4)]],
    device float* st1 [[buffer(5)]],
    device float* st2 [[buffer(6)]],
    device float* st3 [[buffer(7)]],
    device float* st4 [[buffer(8)]],
    device float* st5 [[buffer(9)]],
    device float* st6 [[buffer(10)]],
    device float* st7 [[buffer(11)]],
    constant GdnMultiArgs& args [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int s = int(tgid.x);
    const int hv = int(tgid.z);
    if (s >= args.W || hv >= args.Hv) return;

    const int hk = hv / (args.Hv / args.Hk);
    const int row_in_sg = int(lane >> 2);
    const int lane_in_row = int(lane & 3);
    const int dv = (int(tgid.y) * 4 + int(sg)) * 8 + row_in_sg;
    if (dv >= args.Dv) return;

    device float* state_io = (s == 0) ? st0 : (s == 1) ? st1 : (s == 2) ? st2 : (s == 3) ? st3
                           : (s == 4) ? st4 : (s == 5) ? st5 : (s == 6) ? st6 : st7;

    const int key_dim = args.Hk * args.Dk;
    const int val_off = 2 * key_dim;
    const int dk_base = lane_in_row * 32;
    device float* st_ptr = state_io + (size_t(hv) * size_t(args.Dv) + size_t(dv)) * size_t(args.Dk) + dk_base;

    float st[32];
    float part[8];

    // Step 0: Anchor row s -> update state_io IN-PLACE!
    {
        const device bfloat* row = conv_out + size_t(s) * size_t(args.C);
        const device bfloat* q_ptr = row + hk * args.Dk + dk_base;
        const device bfloat* k_ptr = row + key_dim + hk * args.Dk + dk_base;
        const float v_val = float(row[val_off + hv * args.Dv + dv]);
        const float gt = g_in[size_t(s) * size_t(args.Hv) + size_t(hv)];
        const float bt = beta_in[size_t(s) * size_t(args.Hv) + size_t(hv)];

        for (int pb = 0; pb < 8; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = pb * 4 + i;
                st[e] = st_ptr[e] * gt;
                acc += st[e] * float(k_ptr[e]);
            }
            part[pb] = acc;
        }
        float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) +
                       ((part[4] + part[5]) + (part[6] + part[7]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        const float delta = (v_val - kv_mem) * bt;
        for (int pb = 0; pb < 8; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = pb * 4 + i;
                st[e] = fma(float(k_ptr[e]), delta, st[e]);
                st_ptr[e] = st[e];
                acc += st[e] * float(q_ptr[e]);
            }
            part[pb] = acc;
        }
        float out0 = ((part[0] + part[1]) + (part[2] + part[3])) +
                     ((part[4] + part[5]) + (part[6] + part[7]));
        out0 += simd_shuffle_xor(out0, 1);
        out0 += simd_shuffle_xor(out0, 2);
        if (lane_in_row == 0) {
            y_out[size_t(s) * size_t(args.Hv * args.Dv) + size_t(hv * args.Dv + dv)] = bfloat(out0);
        }
    }

    // Step 1: Draft row (W + s) -> READ-ONLY in registers (NO store to st_ptr!)
    {
        const int row_idx = args.W + s;
        const device bfloat* row = conv_out + size_t(row_idx) * size_t(args.C);
        const device bfloat* q_ptr = row + hk * args.Dk + dk_base;
        const device bfloat* k_ptr = row + key_dim + hk * args.Dk + dk_base;
        const float v_val = float(row[val_off + hv * args.Dv + dv]);
        const float gt = g_in[size_t(row_idx) * size_t(args.Hv) + size_t(hv)];
        const float bt = beta_in[size_t(row_idx) * size_t(args.Hv) + size_t(hv)];

        for (int pb = 0; pb < 8; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = pb * 4 + i;
                st[e] *= gt;
                acc += st[e] * float(k_ptr[e]);
            }
            part[pb] = acc;
        }
        float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) +
                       ((part[4] + part[5]) + (part[6] + part[7]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        const float delta = (v_val - kv_mem) * bt;
        for (int pb = 0; pb < 8; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = pb * 4 + i;
                st[e] = fma(float(k_ptr[e]), delta, st[e]);
                acc += st[e] * float(q_ptr[e]);
            }
            part[pb] = acc;
        }
        float out1 = ((part[0] + part[1]) + (part[2] + part[3])) +
                     ((part[4] + part[5]) + (part[6] + part[7]));
        out1 += simd_shuffle_xor(out1, 1);
        out1 += simd_shuffle_xor(out1, 2);
        if (lane_in_row == 0) {
            y_out[size_t(row_idx) * size_t(args.Hv * args.Dv) + size_t(hv * args.Dv + dv)] = bfloat(out1);
        }
    }
}



// =============================================================================
// Pass 5 HLO Parallel bfloat4 GDN Conv1D + State Update (2D Grid over C/4 x T/16)
// =============================================================================

// Reads conv_state READ-ONLY (zero write races across T-tiles!), supports strided mixed_qkv!
// Grid: ((C / 4 + 63) / 64, (T + 15) / 16, 1), TG: (64, 1, 1)
kernel void qwen4_gdn_conv_silu_par_vec4_kernel(
    device bfloat* conv_out [[buffer(0)]],
    const device bfloat* conv_state [[buffer(1)]],
    const device bfloat* mixed_qkv [[buffer(2)]],
    const device bfloat* conv_w [[buffer(3)]],
    constant GdnConvArgs& args [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int C4 = args.C >> 2;
    const int c4 = int(gid.x);
    const int t0 = int(gid.y) * 16;
    if (c4 >= C4 || t0 >= args.T) return;

    const int c0 = c4 << 2;
    const int in_stride4 = ((args.in_stride > 0) ? args.in_stride : args.C) >> 2;
    const device bfloat4* st4 = reinterpret_cast<const device bfloat4*>(conv_state);
    const device bfloat4* in4 = reinterpret_cast<const device bfloat4*>(mixed_qkv);
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(conv_out);

    // Load 4x4 conv weights for channels [c0..c0+3] x taps [0..3]
    const device bfloat4* w_ptr = reinterpret_cast<const device bfloat4*>(conv_w + size_t(c0) * 4ULL);
    const float4 wc0 = float4(w_ptr[0]);
    const float4 wc1 = float4(w_ptr[1]);
    const float4 wc2 = float4(w_ptr[2]);
    const float4 wc3 = float4(w_ptr[3]);
    const float4 w0 = float4(wc0.x, wc1.x, wc2.x, wc3.x);
    const float4 w1 = float4(wc0.y, wc1.y, wc2.y, wc3.y);
    const float4 w2 = float4(wc0.z, wc1.z, wc2.z, wc3.z);
    const float4 w3 = float4(wc0.w, wc1.w, wc2.w, wc3.w);

    float4 s0 = (t0 < 3) ? float4(st4[size_t(t0) * size_t(C4) + size_t(c4)])
                         : float4(in4[size_t(t0 - 3) * size_t(in_stride4) + size_t(c4)]);
    float4 s1 = (t0 < 2) ? float4(st4[size_t(t0 + 1) * size_t(C4) + size_t(c4)])
                         : float4(in4[size_t(t0 - 2) * size_t(in_stride4) + size_t(c4)]);
    float4 s2 = (t0 < 1) ? float4(st4[size_t(t0 + 2) * size_t(C4) + size_t(c4)])
                         : float4(in4[size_t(t0 - 1) * size_t(in_stride4) + size_t(c4)]);

    const int t1 = min(args.T, t0 + 16);
    for (int t = t0; t < t1; ++t) {
        const float4 cur = float4(in4[size_t(t) * size_t(in_stride4) + size_t(c4)]);
        const float4 acc = fma(cur, w3, fma(s2, w2, fma(s1, w1, s0 * w0)));
        const float4 ab = float4(bfloat4(acc));
        out4[size_t(t) * size_t(C4) + size_t(c4)] = bfloat4(ab / (1.0f + exp(-ab)));
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
}

// Updates conv_state[0..2, C] from the last 3 rows of mixed_qkv (only 48 KiB, ~4 us!).
// Grid: ((C / 4 + 63) / 64, 1, 1), TG: (64, 1, 1)
kernel void qwen4_gdn_conv_state_save_vec4_kernel(
    device bfloat* conv_state [[buffer(0)]],
    const device bfloat* mixed_qkv [[buffer(1)]],
    constant GdnConvArgs& args [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    const int C4 = args.C >> 2;
    const int c4 = int(gid);
    if (c4 >= C4) return;
    const int in_stride4 = ((args.in_stride > 0) ? args.in_stride : args.C) >> 2;
    device bfloat4* st4 = reinterpret_cast<device bfloat4*>(conv_state);
    const device bfloat4* in4 = reinterpret_cast<const device bfloat4*>(mixed_qkv);
    const int T = args.T;
    // T >= 3 guaranteed when called from par_vec4 path
    st4[0 * size_t(C4) + size_t(c4)] = in4[size_t(T - 3) * size_t(in_stride4) + size_t(c4)];
    st4[1 * size_t(C4) + size_t(c4)] = in4[size_t(T - 2) * size_t(in_stride4) + size_t(c4)];
    st4[2 * size_t(C4) + size_t(c4)] = in4[size_t(T - 1) * size_t(in_stride4) + size_t(c4)];
}

// =============================================================================
// Pass 5 HLO Chunkwise Parallel WY GDN with MMA (BT = 32, Dk = Dv = 128)
// =============================================================================
// Exact mathematical equivalence to recurrent GDN:
//   S_t = g_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,  y_t = S_t q_t
// Stage 1 (qwen4_gdn_wy_prep_kernel): 100% parallel across all (chunk, head) pairs!
//   Computes L_{i,j} = beta_i G_{i,j} (k_i . k_j), exact in-place T = (I + L)^{-1},
//   P_intra = causal(G_{i,j} * (Q K^T)), W = T (diag(beta G_{.,-1}) K), U_tilde = T (diag(beta) V).
// Stage 2 (qwen4_gdn_wy_recur_kernel): Register-resident FP32 state S[128, 8]/sg across ALL chunks!
//   Pure FP32 simdgroup_float8x8 MMA (<= 4 active accs/sg -> zero 4x4 spill cliff!), <= 14 KiB SRAM!

struct GdnWyArgs {
    int T;
    int Hk;          // 16
    int Dk;          // 128
    int Hv;          // 32
    int Dv;          // 128
    int C;           // 8192
    int num_chunks;  // (T + 31) / 32
    int pad;
};

// Stage 1: Grid (num_chunks, Hv, 1), TG (128, 1, 1), SRAM = 15,872 B <= 16 KiB (2 TGs/core!)
kernel void qwen4_gdn_wy_prep_kernel(
    device bfloat* w_out [[buffer(0)]],        // [num_chunks, Hv, 32, 128] BF16
    device bfloat* u_tilde_out [[buffer(1)]],  // [num_chunks, Hv, 32, 128] BF16
    device bfloat* p_intra_out [[buffer(2)]],  // [num_chunks, Hv, 32, 32]  BF16
    const device bfloat* conv_out [[buffer(3)]], // [T, C]
    const device float* g_in [[buffer(4)]],      // [T, Hv]
    const device float* beta_in [[buffer(5)]],   // [T, Hv]
    constant GdnWyArgs& args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int c = int(tgid.x);
    const int hv = int(tgid.y);
    if (c >= args.num_chunks || hv >= args.Hv) return;

    const int hk = hv / (args.Hv / args.Hk);
    const int t_base = c * 32;
    const int L = min(32, args.T - t_base);
    const int key_dim = args.Hk * args.Dk;  // 2048
    const int val_off = 2 * key_dim;        // 4096

    threadgroup bfloat sK[32][136];   // 8,704 B
    threadgroup float  sA[32][36];    // 4,608 B
    threadgroup bfloat sTmp[32][36];  // 2,304 B
    threadgroup float  sCs[32];       //   128 B
    threadgroup float  sBeta[32];     //   128 B

    // Apple9 simdgroup_matrix 8x8 exact lane map
    const int lm_r  = int(((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const int lm_c0 = int((((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1));

    // 1. Cumulative log-decay and beta for this chunk
    if (sg == 0) {
        const bool in_l = (int(lane) < L);
        const float gt = in_l ? g_in[size_t(t_base + int(lane)) * size_t(args.Hv) + size_t(hv)] : 1.0f;
        const float lg = in_l ? log(max(gt, 1e-30f)) : 0.0f;
        sCs[lane] = simd_prefix_inclusive_sum(lg);
        sBeta[lane] = in_l ? beta_in[size_t(t_base + int(lane)) * size_t(args.Hv) + size_t(hv)] : 0.0f;
    }

    // 2. Load K[32, 128] into sK[32][136]
    const int r32 = int(tid >> 2);         // 0..31
    const int c32 = int(tid & 3u) * 32;    // 0, 32, 64, 96
    {
        threadgroup bfloat4* dK = reinterpret_cast<threadgroup bfloat4*>(&sK[r32][c32]);
        if (r32 < L) {
            const device bfloat4* srcK = reinterpret_cast<const device bfloat4*>(
                conv_out + size_t(t_base + r32) * size_t(args.C) + size_t(key_dim + hk * 128 + c32));
            #pragma unroll
            for (int i = 0; i < 8; ++i) dK[i] = srcK[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dK[i] = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Compute M_kk = K @ K^T [32, 32] via BF16 MMA (8.00 TF) -> build A = I + L in sA[32][36]
    const int sg_m16 = int(sg >> 1) * 16;
    const int sg_n16 = int(sg & 1u) * 16;
    {
        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 8) {
            simdgroup_bfloat8x8 m0, m1, n0, n1;
            simdgroup_load(m0, &sK[sg_m16 + 0][kk], 136);
            simdgroup_load(m1, &sK[sg_m16 + 8][kk], 136);
            simdgroup_load(n0, &sK[sg_n16 + 0][kk], 136, ulong2(0, 0), true);
            simdgroup_load(n1, &sK[sg_n16 + 8][kk], 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(a00, m0, n0, a00);
            simdgroup_multiply_accumulate(a01, m0, n1, a01);
            simdgroup_multiply_accumulate(a10, m1, n0, a10);
            simdgroup_multiply_accumulate(a11, m1, n1, a11);
        }
        #define WRITE_L_TILE(MAT, RM, RN) { \
            const int ri = sg_m16 + (RM) + lm_r; \
            const int cj0 = sg_n16 + (RN) + lm_c0; \
            const float cs_i = sCs[ri]; \
            const float bt_i = sBeta[ri]; \
            const float v0 = (MAT).thread_elements()[0]; \
            const float v1 = (MAT).thread_elements()[1]; \
            sA[ri][cj0 + 0] = (ri > cj0 && ri < L) ? (bt_i * exp(cs_i - sCs[cj0 + 0]) * v0) : ((ri == cj0) ? 1.0f : 0.0f); \
            sA[ri][cj0 + 1] = (ri > (cj0 + 1) && ri < L) ? (bt_i * exp(cs_i - sCs[cj0 + 1]) * v1) : ((ri == (cj0 + 1)) ? 1.0f : 0.0f); \
        }
        WRITE_L_TILE(a00, 0, 0);
        WRITE_L_TILE(a01, 0, 8);
        WRITE_L_TILE(a10, 8, 0);
        WRITE_L_TILE(a11, 8, 8);
        #undef WRITE_L_TILE
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Compute P_intra = causal(exp(cs[i] - cs[j]) * (Q @ K^T)) [32, 32] streaming Q via sTmp[32][36]
    {
        simdgroup_float8x8 p00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 p01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 p10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 p11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const int c8 = int(tid & 3u) * 8;
        #pragma unroll
        for (int d0 = 0; d0 < 128; d0 += 32) {
            threadgroup bfloat4* dQ = reinterpret_cast<threadgroup bfloat4*>(&sTmp[r32][c8]);
            if (r32 < L) {
                const device bfloat4* srcQ = reinterpret_cast<const device bfloat4*>(
                    conv_out + size_t(t_base + r32) * size_t(args.C) + size_t(hk * 128 + d0 + c8));
                dQ[0] = srcQ[0];
                dQ[1] = srcQ[1];
            } else {
                dQ[0] = bfloat4(0.0bf);
                dQ[1] = bfloat4(0.0bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_bfloat8x8 mq0, mq1, mk0, mk1;
                simdgroup_load(mq0, &sTmp[sg_m16 + 0][kk], 36);
                simdgroup_load(mq1, &sTmp[sg_m16 + 8][kk], 36);
                simdgroup_load(mk0, &sK[sg_n16 + 0][d0 + kk], 136, ulong2(0, 0), true);
                simdgroup_load(mk1, &sK[sg_n16 + 8][d0 + kk], 136, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(p00, mq0, mk0, p00);
                simdgroup_multiply_accumulate(p01, mq0, mk1, p01);
                simdgroup_multiply_accumulate(p10, mq1, mk0, p10);
                simdgroup_multiply_accumulate(p11, mq1, mk1, p11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device bfloat* p_base = p_intra_out + (size_t(c) * size_t(args.Hv) + size_t(hv)) * 1024ULL;
        #define WRITE_P_TILE(MAT, RM, RN) { \
            const int ri = sg_m16 + (RM) + lm_r; \
            const int cj0 = sg_n16 + (RN) + lm_c0; \
            const float cs_i = sCs[ri]; \
            const float v0 = (MAT).thread_elements()[0]; \
            const float v1 = (MAT).thread_elements()[1]; \
            p_base[size_t(ri) * 32ULL + size_t(cj0 + 0)] = bfloat((ri >= cj0 && ri < L) ? (exp(cs_i - sCs[cj0 + 0]) * v0) : 0.0f); \
            p_base[size_t(ri) * 32ULL + size_t(cj0 + 1)] = bfloat((ri >= (cj0 + 1) && ri < L) ? (exp(cs_i - sCs[cj0 + 1]) * v1) : 0.0f); \
        }
        WRITE_P_TILE(p00, 0, 0);
        WRITE_P_TILE(p01, 0, 8);
        WRITE_P_TILE(p10, 8, 0);
        WRITE_P_TILE(p11, 8, 8);
        #undef WRITE_P_TILE
    }

    // 5. Exact in-place unit lower-triangular inversion of sA[32][36]: A = I + L -> T = A^{-1}
    if (sg == 0) {
        for (int i = 1; i < 32; ++i) {
            float sum = 0.0f;
            if (int(lane) < i) {
                sum = sA[i][lane];
                for (int k = int(lane) + 1; k < i; ++k) {
                    sum = fma(sA[i][k], sA[k][lane], sum);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (int(lane) < i) {
                sA[i][lane] = -sum;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Cast T -> sTmp[32][36] (BF16) AND scale sK[r32, :] by beta[r32] * exp(cs[r32]) in-place
    {
        const int c8 = int(tid & 3u) * 8;
        threadgroup bfloat4* dT = reinterpret_cast<threadgroup bfloat4*>(&sTmp[r32][c8]);
        const threadgroup float4* sT4 = reinterpret_cast<const threadgroup float4*>(&sA[r32][c8]);
        dT[0] = bfloat4(sT4[0]);
        dT[1] = bfloat4(sT4[1]);

        const float scale_k = (r32 < L) ? (sBeta[r32] * exp(sCs[r32])) : 0.0f;
        threadgroup bfloat4* dK = reinterpret_cast<threadgroup bfloat4*>(&sK[r32][c32]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) dK[i] = bfloat4(float4(dK[i]) * scale_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 7. Compute W[32, 128] = T[32, 32] @ K_scaled[32, 128] (4 sgs split Dk=128 into 32 cols each -> 4x4 BF16 MMA)
    const int sg_d32 = int(sg) * 32;
    {
        simdgroup_float8x8 w00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_bfloat8x8 mk0, mk1, mk2, mk3, mt;
            simdgroup_load(mk0, &sK[kk][sg_d32 + 0],  136);
            simdgroup_load(mk1, &sK[kk][sg_d32 + 8],  136);
            simdgroup_load(mk2, &sK[kk][sg_d32 + 16], 136);
            simdgroup_load(mk3, &sK[kk][sg_d32 + 24], 136);
            if (kk == 0) {
                simdgroup_load(mt, &sTmp[0][0], 36);
                simdgroup_multiply_accumulate(w00, mt, mk0, w00); simdgroup_multiply_accumulate(w01, mt, mk1, w01);
                simdgroup_multiply_accumulate(w02, mt, mk2, w02); simdgroup_multiply_accumulate(w03, mt, mk3, w03);
            }
            if (kk <= 8) {
                simdgroup_load(mt, &sTmp[8][kk], 36);
                simdgroup_multiply_accumulate(w10, mt, mk0, w10); simdgroup_multiply_accumulate(w11, mt, mk1, w11);
                simdgroup_multiply_accumulate(w12, mt, mk2, w12); simdgroup_multiply_accumulate(w13, mt, mk3, w13);
            }
            if (kk <= 16) {
                simdgroup_load(mt, &sTmp[16][kk], 36);
                simdgroup_multiply_accumulate(w20, mt, mk0, w20); simdgroup_multiply_accumulate(w21, mt, mk1, w21);
                simdgroup_multiply_accumulate(w22, mt, mk2, w22); simdgroup_multiply_accumulate(w23, mt, mk3, w23);
            }
            simdgroup_load(mt, &sTmp[24][kk], 36);
            simdgroup_multiply_accumulate(w30, mt, mk0, w30); simdgroup_multiply_accumulate(w31, mt, mk1, w31);
            simdgroup_multiply_accumulate(w32, mt, mk2, w32); simdgroup_multiply_accumulate(w33, mt, mk3, w33);
        }

        device bfloat* wb = w_out + (size_t(c) * size_t(args.Hv) + size_t(hv)) * 4096ULL;
        #define ST_WU_TILE(DST, MAT, RM, RN) { \
            const int ri = (RM) + lm_r; \
            const int dc = sg_d32 + (RN) + lm_c0; \
            (DST)[size_t(ri) * 128ULL + size_t(dc + 0)] = bfloat((ri < L) ? (MAT).thread_elements()[0] : 0.0f); \
            (DST)[size_t(ri) * 128ULL + size_t(dc + 1)] = bfloat((ri < L) ? (MAT).thread_elements()[1] : 0.0f); \
        }
        ST_WU_TILE(wb, w00, 0,  0); ST_WU_TILE(wb, w01, 0,  8); ST_WU_TILE(wb, w02, 0,  16); ST_WU_TILE(wb, w03, 0,  24);
        ST_WU_TILE(wb, w10, 8,  0); ST_WU_TILE(wb, w11, 8,  8); ST_WU_TILE(wb, w12, 8,  16); ST_WU_TILE(wb, w13, 8,  24);
        ST_WU_TILE(wb, w20, 16, 0); ST_WU_TILE(wb, w21, 16, 8); ST_WU_TILE(wb, w22, 16, 16); ST_WU_TILE(wb, w23, 16, 24);
        ST_WU_TILE(wb, w30, 24, 0); ST_WU_TILE(wb, w31, 24, 8); ST_WU_TILE(wb, w32, 24, 16); ST_WU_TILE(wb, w33, 24, 24);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 8. Load V_scaled[32, 128] = beta[i] * V[i, :] into sK[32][136] -> compute U_tilde = T @ V_scaled
        {
            threadgroup bfloat4* dV = reinterpret_cast<threadgroup bfloat4*>(&sK[r32][c32]);
            if (r32 < L) {
                const float bt = sBeta[r32];
                const device bfloat4* srcV = reinterpret_cast<const device bfloat4*>(
                    conv_out + size_t(t_base + r32) * size_t(args.C) + size_t(val_off + hv * 128 + c32));
                #pragma unroll
                for (int i = 0; i < 8; ++i) dV[i] = bfloat4(float4(srcV[i]) * bt);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) dV[i] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        w00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); w01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        w02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); w03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        w10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); w11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        w12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); w13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        w20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); w21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        w22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); w23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        w30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); w31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        w32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); w33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_bfloat8x8 mv0, mv1, mv2, mv3, mt;
            simdgroup_load(mv0, &sK[kk][sg_d32 + 0],  136);
            simdgroup_load(mv1, &sK[kk][sg_d32 + 8],  136);
            simdgroup_load(mv2, &sK[kk][sg_d32 + 16], 136);
            simdgroup_load(mv3, &sK[kk][sg_d32 + 24], 136);
            if (kk == 0) {
                simdgroup_load(mt, &sTmp[0][0], 36);
                simdgroup_multiply_accumulate(w00, mt, mv0, w00); simdgroup_multiply_accumulate(w01, mt, mv1, w01);
                simdgroup_multiply_accumulate(w02, mt, mv2, w02); simdgroup_multiply_accumulate(w03, mt, mv3, w03);
            }
            if (kk <= 8) {
                simdgroup_load(mt, &sTmp[8][kk], 36);
                simdgroup_multiply_accumulate(w10, mt, mv0, w10); simdgroup_multiply_accumulate(w11, mt, mv1, w11);
                simdgroup_multiply_accumulate(w12, mt, mv2, w12); simdgroup_multiply_accumulate(w13, mt, mv3, w13);
            }
            if (kk <= 16) {
                simdgroup_load(mt, &sTmp[16][kk], 36);
                simdgroup_multiply_accumulate(w20, mt, mv0, w20); simdgroup_multiply_accumulate(w21, mt, mv1, w21);
                simdgroup_multiply_accumulate(w22, mt, mv2, w22); simdgroup_multiply_accumulate(w23, mt, mv3, w23);
            }
            simdgroup_load(mt, &sTmp[24][kk], 36);
            simdgroup_multiply_accumulate(w30, mt, mv0, w30); simdgroup_multiply_accumulate(w31, mt, mv1, w31);
            simdgroup_multiply_accumulate(w32, mt, mv2, w32); simdgroup_multiply_accumulate(w33, mt, mv3, w33);
        }

        device bfloat* ub = u_tilde_out + (size_t(c) * size_t(args.Hv) + size_t(hv)) * 4096ULL;
        ST_WU_TILE(ub, w00, 0,  0); ST_WU_TILE(ub, w01, 0,  8); ST_WU_TILE(ub, w02, 0,  16); ST_WU_TILE(ub, w03, 0,  24);
        ST_WU_TILE(ub, w10, 8,  0); ST_WU_TILE(ub, w11, 8,  8); ST_WU_TILE(ub, w12, 8,  16); ST_WU_TILE(ub, w13, 8,  24);
        ST_WU_TILE(ub, w20, 16, 0); ST_WU_TILE(ub, w21, 16, 8); ST_WU_TILE(ub, w22, 16, 16); ST_WU_TILE(ub, w23, 16, 24);
        ST_WU_TILE(ub, w30, 24, 0); ST_WU_TILE(ub, w31, 24, 8); ST_WU_TILE(ub, w32, 24, 16); ST_WU_TILE(ub, w33, 24, 24);
        #undef ST_WU_TILE
    }
}

// Stage 2: Register-Resident FP32 State S[128, 8]/sg across ALL chunks with BF16 MMA (8.00 TF, 6.9 KiB SRAM -> 4 TGs/core!)
// Grid: (Dv / 32 = 4, Hv = 32, 1) = 128 TGs, TG: (128, 1, 1)
kernel void qwen4_gdn_wy_recur_kernel(
    device bfloat* y_out [[buffer(0)]],            // [T, Hv * Dv]
    device float* state_io [[buffer(1)]],          // [Hv, Dv, Dk] FP32 updated in-place
    const device bfloat* conv_out [[buffer(2)]],   // [T, C]
    const device float* g_in [[buffer(3)]],        // [T, Hv]
    const device bfloat* w_in [[buffer(4)]],       // [num_chunks, Hv, 32, 128] BF16
    const device bfloat* u_tilde_in [[buffer(5)]], // [num_chunks, Hv, 32, 128] BF16
    const device bfloat* p_intra_in [[buffer(6)]], // [num_chunks, Hv, 32, 32]  BF16
    constant GdnWyArgs& args [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int dv_base = int(tgid.x) * 32;
    const int hv = int(tgid.y);
    if (dv_base >= args.Dv || hv >= args.Hv) return;

    const int hk = hv / (args.Hv / args.Hk);
    const int dv_sg = dv_base + int(sg) * 8;
    const int key_dim = args.Hk * args.Dk;

    threadgroup bfloat sMat[32][36]; // 2,304 B
    threadgroup bfloat sU[32][36];   // 2,304 B
    threadgroup bfloat sP[32][36];   // 2,304 B
    threadgroup float  sCs[32];      //   128 B  (Total = 7,040 B = 6.88 KiB -> 4 TGs/core!)

    const int lm_r  = int(((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const int lm_c0 = int((((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1));

    // Load initial S^T[128, 8] into 16 named FP32 simdgroup_float8x8 registers (ZERO spills!)
    device float* st_head = state_io + (size_t(hv) * size_t(args.Dv) + size_t(dv_sg)) * 128ULL;
    simdgroup_float8x8 s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;
    simdgroup_load(s0,  st_head + 0,   128, ulong2(0, 0), true);
    simdgroup_load(s1,  st_head + 8,   128, ulong2(0, 0), true);
    simdgroup_load(s2,  st_head + 16,  128, ulong2(0, 0), true);
    simdgroup_load(s3,  st_head + 24,  128, ulong2(0, 0), true);
    simdgroup_load(s4,  st_head + 32,  128, ulong2(0, 0), true);
    simdgroup_load(s5,  st_head + 40,  128, ulong2(0, 0), true);
    simdgroup_load(s6,  st_head + 48,  128, ulong2(0, 0), true);
    simdgroup_load(s7,  st_head + 56,  128, ulong2(0, 0), true);
    simdgroup_load(s8,  st_head + 64,  128, ulong2(0, 0), true);
    simdgroup_load(s9,  st_head + 72,  128, ulong2(0, 0), true);
    simdgroup_load(s10, st_head + 80,  128, ulong2(0, 0), true);
    simdgroup_load(s11, st_head + 88,  128, ulong2(0, 0), true);
    simdgroup_load(s12, st_head + 96,  128, ulong2(0, 0), true);
    simdgroup_load(s13, st_head + 104, 128, ulong2(0, 0), true);
    simdgroup_load(s14, st_head + 112, 128, ulong2(0, 0), true);
    simdgroup_load(s15, st_head + 120, 128, ulong2(0, 0), true);

    const int r32 = int(tid >> 2);      // 0..31
    const int c8  = int(tid & 3u) * 8;  // 0, 8, 16, 24

    // One bfloat8x8 register live at a time -> ZERO spills, FULL 8.00 TF BF16 MMA!
    #define WY_ACC_ONE_BF(SK, KOFF, A0, A1, A2, A3) { \
        simdgroup_bfloat8x8 bs, m; \
        bs.thread_elements()[0] = bfloat((SK).thread_elements()[0]); \
        bs.thread_elements()[1] = bfloat((SK).thread_elements()[1]); \
        simdgroup_load(m, &sMat[0][(KOFF)],  36); simdgroup_multiply_accumulate(A0, m, bs, A0); \
        simdgroup_load(m, &sMat[8][(KOFF)],  36); simdgroup_multiply_accumulate(A1, m, bs, A1); \
        simdgroup_load(m, &sMat[16][(KOFF)], 36); simdgroup_multiply_accumulate(A2, m, bs, A2); \
        simdgroup_load(m, &sMat[24][(KOFF)], 36); simdgroup_multiply_accumulate(A3, m, bs, A3); \
    }

    #define WY_ACC_STRIP(SK0, SK1, SK2, SK3, A0, A1, A2, A3) { \
        WY_ACC_ONE_BF(SK0, 0,  A0, A1, A2, A3); \
        WY_ACC_ONE_BF(SK1, 8,  A0, A1, A2, A3); \
        WY_ACC_ONE_BF(SK2, 16, A0, A1, A2, A3); \
        WY_ACC_ONE_BF(SK3, 24, A0, A1, A2, A3); \
    }

    #define WY_UPD_STRIP(SK0, SK1, SK2, SK3) { \
        for (int tt = 0; tt < 32; tt += 8) { \
            simdgroup_bfloat8x8 mu, mk; \
            simdgroup_load(mu, &sU[tt][sg * 8], 36); \
            simdgroup_load(mk, &sMat[tt][0],  36, ulong2(0, 0), true); simdgroup_multiply_accumulate(SK0, mk, mu, SK0); \
            simdgroup_load(mk, &sMat[tt][8],  36, ulong2(0, 0), true); simdgroup_multiply_accumulate(SK1, mk, mu, SK1); \
            simdgroup_load(mk, &sMat[tt][16], 36, ulong2(0, 0), true); simdgroup_multiply_accumulate(SK2, mk, mu, SK2); \
            simdgroup_load(mk, &sMat[tt][24], 36, ulong2(0, 0), true); simdgroup_multiply_accumulate(SK3, mk, mu, SK3); \
        } \
    }

    for (int c = 0; c < args.num_chunks; ++c) {
        const int t_base = c * 32;
        const int L = min(32, args.T - t_base);
        const size_t ch_head = size_t(c) * size_t(args.Hv) + size_t(hv);
        const device bfloat* w_ch = w_in + ch_head * 4096ULL;
        const device bfloat* ut_ch = u_tilde_in + ch_head * 4096ULL;
        const device bfloat* p_ch = p_intra_in + ch_head * 1024ULL;

        if (sg == 0) {
            const bool in_l = (int(lane) < L);
            const float gt = in_l ? g_in[size_t(t_base + int(lane)) * size_t(args.Hv) + size_t(hv)] : 1.0f;
            const float lg = in_l ? log(max(gt, 1e-30f)) : 0.0f;
            sCs[lane] = simd_prefix_inclusive_sum(lg);
        }
        // Load P_intra[32, 32] BF16 into sP[32][36] in parallel!
        {
            const device bfloat4* sp4 = reinterpret_cast<const device bfloat4*>(p_ch + size_t(r32) * 32ULL + size_t(c8));
            threadgroup bfloat4* dp4 = reinterpret_cast<threadgroup bfloat4*>(&sP[r32][c8]);
            dp4[0] = sp4[0];
            dp4[1] = sp4[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float cs_end = sCs[L - 1];
        const float g_end = exp(cs_end);

        // 2A. U = U_tilde - W @ S_sg
        {
            simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 u2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 u3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #define LOAD_W_AND_ACC(D0, SK0, SK1, SK2, SK3) { \
                const device bfloat4* sw4 = reinterpret_cast<const device bfloat4*>(w_ch + size_t(r32) * 128ULL + size_t((D0) + c8)); \
                threadgroup bfloat4* dm4 = reinterpret_cast<threadgroup bfloat4*>(&sMat[r32][c8]); \
                dm4[0] = sw4[0]; dm4[1] = sw4[1]; \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                WY_ACC_STRIP(SK0, SK1, SK2, SK3, u0, u1, u2, u3); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
            }
            LOAD_W_AND_ACC(0,  s0,  s1,  s2,  s3);
            LOAD_W_AND_ACC(32, s4,  s5,  s6,  s7);
            LOAD_W_AND_ACC(64, s8,  s9,  s10, s11);
            LOAD_W_AND_ACC(96, s12, s13, s14, s15);
            #undef LOAD_W_AND_ACC

            #define WRITE_U_TILE(MAT, RM) { \
                const int ri = (RM) + lm_r; \
                const int sc0 = int(sg) * 8 + lm_c0; \
                const int gc0 = dv_sg + lm_c0; \
                const float v0 = (ri < L) ? (float(ut_ch[size_t(ri) * 128ULL + size_t(gc0 + 0)]) - (MAT).thread_elements()[0]) : 0.0f; \
                const float v1 = (ri < L) ? (float(ut_ch[size_t(ri) * 128ULL + size_t(gc0 + 1)]) - (MAT).thread_elements()[1]) : 0.0f; \
                sU[ri][sc0 + 0] = bfloat(v0); \
                sU[ri][sc0 + 1] = bfloat(v1); \
            }
            WRITE_U_TILE(u0, 0);
            WRITE_U_TILE(u1, 8);
            WRITE_U_TILE(u2, 16);
            WRITE_U_TILE(u3, 24);
            #undef WRITE_U_TILE
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2B. Y = Q_dec @ S_sg + P_intra @ U
        {
            simdgroup_float8x8 y0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 y1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 y2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 y3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            const float g_q = (r32 < L) ? exp(sCs[r32]) : 0.0f;

            #define LOAD_Q_AND_ACC(D0, SK0, SK1, SK2, SK3) { \
                threadgroup bfloat4* dm4 = reinterpret_cast<threadgroup bfloat4*>(&sMat[r32][c8]); \
                if (r32 < L) { \
                    const device bfloat4* sq4 = reinterpret_cast<const device bfloat4*>( \
                        conv_out + size_t(t_base + r32) * size_t(args.C) + size_t(hk * 128 + (D0) + c8)); \
                    dm4[0] = bfloat4(float4(sq4[0]) * g_q); \
                    dm4[1] = bfloat4(float4(sq4[1]) * g_q); \
                } else { \
                    dm4[0] = bfloat4(0.0bf); dm4[1] = bfloat4(0.0bf); \
                } \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                WY_ACC_STRIP(SK0, SK1, SK2, SK3, y0, y1, y2, y3); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
            }
            LOAD_Q_AND_ACC(0,  s0,  s1,  s2,  s3);
            LOAD_Q_AND_ACC(32, s4,  s5,  s6,  s7);
            LOAD_Q_AND_ACC(64, s8,  s9,  s10, s11);
            LOAD_Q_AND_ACC(96, s12, s13, s14, s15);
            #undef LOAD_Q_AND_ACC

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_bfloat8x8 mu, mp;
                simdgroup_load(mu, &sU[kk][sg * 8], 36);
                simdgroup_load(mp, &sP[0][kk],  36); simdgroup_multiply_accumulate(y0, mp, mu, y0);
                simdgroup_load(mp, &sP[8][kk],  36); simdgroup_multiply_accumulate(y1, mp, mu, y1);
                simdgroup_load(mp, &sP[16][kk], 36); simdgroup_multiply_accumulate(y2, mp, mu, y2);
                simdgroup_load(mp, &sP[24][kk], 36); simdgroup_multiply_accumulate(y3, mp, mu, y3);
            }

            #define WRITE_Y_TILE(MAT, RM) { \
                const int ri = (RM) + lm_r; \
                if (ri < L) { \
                    const size_t y_off = size_t(t_base + ri) * size_t(args.Hv * args.Dv) + size_t(hv * args.Dv + dv_sg + lm_c0); \
                    y_out[y_off + 0] = bfloat((MAT).thread_elements()[0]); \
                    y_out[y_off + 1] = bfloat((MAT).thread_elements()[1]); \
                } \
            }
            WRITE_Y_TILE(y0, 0);
            WRITE_Y_TILE(y1, 8);
            WRITE_Y_TILE(y2, 16);
            WRITE_Y_TILE(y3, 24);
            #undef WRITE_Y_TILE
        }

        // 2C. S_sg = g_end * S_sg + K_dec^T @ U
        #define SCALE_S(SK) { (SK).thread_elements()[0] *= g_end; (SK).thread_elements()[1] *= g_end; }
        SCALE_S(s0);  SCALE_S(s1);  SCALE_S(s2);  SCALE_S(s3);
        SCALE_S(s4);  SCALE_S(s5);  SCALE_S(s6);  SCALE_S(s7);
        SCALE_S(s8);  SCALE_S(s9);  SCALE_S(s10); SCALE_S(s11);
        SCALE_S(s12); SCALE_S(s13); SCALE_S(s14); SCALE_S(s15);
        #undef SCALE_S

        const float g_k = (r32 < L) ? exp(cs_end - sCs[r32]) : 0.0f;
        #define LOAD_K_AND_UPD(D0, SK0, SK1, SK2, SK3) { \
            threadgroup bfloat4* dm4 = reinterpret_cast<threadgroup bfloat4*>(&sMat[r32][c8]); \
            if (r32 < L) { \
                const device bfloat4* sk4 = reinterpret_cast<const device bfloat4*>( \
                    conv_out + size_t(t_base + r32) * size_t(args.C) + size_t(key_dim + hk * 128 + (D0) + c8)); \
                dm4[0] = bfloat4(float4(sk4[0]) * g_k); \
                dm4[1] = bfloat4(float4(sk4[1]) * g_k); \
            } else { \
                dm4[0] = bfloat4(0.0bf); dm4[1] = bfloat4(0.0bf); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            WY_UPD_STRIP(SK0, SK1, SK2, SK3); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        }
        LOAD_K_AND_UPD(0,  s0,  s1,  s2,  s3);
        LOAD_K_AND_UPD(32, s4,  s5,  s6,  s7);
        LOAD_K_AND_UPD(64, s8,  s9,  s10, s11);
        LOAD_K_AND_UPD(96, s12, s13, s14, s15);
        #undef LOAD_K_AND_UPD
    }

    #undef WY_ACC_ONE_BF
    #undef WY_ACC_STRIP
    #undef WY_UPD_STRIP

    // Store final S^T[128, 8] back to state_io[hv, dv_sg..dv_sg+7, 0..127] (transposed via lane map)
    #define ST_FINAL_S(SK, D0) { \
        const int dk = (D0) + lm_r; \
        st_head[size_t(lm_c0 + 0) * 128ULL + size_t(dk)] = (SK).thread_elements()[0]; \
        st_head[size_t(lm_c0 + 1) * 128ULL + size_t(dk)] = (SK).thread_elements()[1]; \
    }
    ST_FINAL_S(s0,  0);   ST_FINAL_S(s1,  8);   ST_FINAL_S(s2,  16);  ST_FINAL_S(s3,  24);
    ST_FINAL_S(s4,  32);  ST_FINAL_S(s5,  40);  ST_FINAL_S(s6,  48);  ST_FINAL_S(s7,  56);
    ST_FINAL_S(s8,  64);  ST_FINAL_S(s9,  72);  ST_FINAL_S(s10, 80);  ST_FINAL_S(s11, 88);
    ST_FINAL_S(s12, 96);  ST_FINAL_S(s13, 104); ST_FINAL_S(s14, 112); ST_FINAL_S(s15, 120);
    #undef ST_FINAL_S
}

// =============================================================================
// Pass 5 HLO: SRAM-Broadcast Vectorized (float4) GDN Prefill Recurrence!
// Prefetches 16 tokens of Q & K into 8 KiB SRAM (shared across all 32 Dv rows in TG;
// broadcast-read with ZERO bank conflicts!) + caches g, beta in SRAM + 100% float4 FMAs!
// Zero scratch buffers, exact FP32 state, 8.25 KiB SRAM -> 3-4 TGs/core!
// Grid: (1, Dv / 32, Hv), TG: (128, 1, 1)
// =============================================================================
kernel void qwen4_gdn_recurrence_sram_vec4_kernel(
    device bfloat* y_out [[buffer(0)]],          // [T, Hv * Dv]
    device float* state_io [[buffer(1)]],        // [Hv, Dv, Dk] FP32 updated in-place
    const device bfloat* conv_out [[buffer(2)]], // [T, C]
    const device float* g_in [[buffer(3)]],      // [T, Hv]
    const device float* beta_in [[buffer(4)]],   // [T, Hv]
    constant GdnRecurArgs& args [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int hv = int(tgid.z);
    if (hv >= args.Hv) return;

    const int hk = hv / (args.Hv / args.Hk);
    const int row_in_sg = int(lane >> 2);      // 0..7
    const int lane_in_row = int(lane & 3u);    // 0..3
    const int dv = (int(tgid.y) * 4 + int(sg)) * 8 + row_in_sg;
    const bool valid_dv = (dv < args.Dv);

    const int key_dim = args.Hk * args.Dk;     // 2048
    const int val_off = 2 * key_dim;           // 4096
    const int dk_v4 = lane_in_row * 8;         // 0, 8, 16, 24 (in float4 units -> 32 floats)

    threadgroup bfloat4 sQ[16][32];  // 4,096 B (16 tokens x 128 BF16)
    threadgroup bfloat4 sK[16][32];  // 4,096 B
    threadgroup float   sG[16];      //    64 B
    threadgroup float   sB[16];      //    64 B  (Total = 8,320 B = 8.1 KiB -> 3-4 TGs/core!)

    device float4* st_ptr = reinterpret_cast<device float4*>(
        state_io + (size_t(hv) * size_t(args.Dv) + size_t(valid_dv ? dv : 0)) * 128ULL) + dk_v4;
    float4 st[8];
    if (valid_dv) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = st_ptr[i];
    }

    const int ld_t = int(tid >> 3);            // 0..15 (16 tokens)
    const int ld_c4 = int(tid & 7u) * 4;       // 0, 4, 8, ..., 28 (4 bfloat4s = 16 elems/thread -> 128 elems/row!)

    for (int t0 = 0; t0 < args.T; t0 += 16) {
        const int L = min(16, args.T - t0);
        // Coalesced prefetch of 16 tokens of Q, K, g, beta by all 128 threads!
        if (ld_t < L) {
            const device bfloat* row = conv_out + size_t(t0 + ld_t) * size_t(args.C);
            const device bfloat4* srcQ = reinterpret_cast<const device bfloat4*>(row + hk * 128) + ld_c4;
            const device bfloat4* srcK = reinterpret_cast<const device bfloat4*>(row + key_dim + hk * 128) + ld_c4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sQ[ld_t][ld_c4 + j] = srcQ[j];
                sK[ld_t][ld_c4 + j] = srcK[j];
            }
            if (ld_c4 == 0) {
                sG[ld_t] = g_in[size_t(t0 + ld_t) * size_t(args.Hv) + size_t(hv)];
                sB[ld_t] = beta_in[size_t(t0 + ld_t) * size_t(args.Hv) + size_t(hv)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_dv) {
            for (int ti = 0; ti < L; ++ti) {
                const int t = t0 + ti;
                const float gt = sG[ti];
                const float bt = sB[ti];
                const float v_val = float(conv_out[size_t(t) * size_t(args.C) + size_t(val_off + hv * 128 + dv)]);

                const threadgroup bfloat4* kp = &sK[ti][dk_v4];
                const threadgroup bfloat4* qp = &sQ[ti][dk_v4];

                float4 acc0 = float4(0.0f);
                float4 acc1 = float4(0.0f);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    st[i] *= gt;
                    acc0 = fma(st[i], float4(kp[i]), acc0);
                }
                #pragma unroll
                for (int i = 4; i < 8; ++i) {
                    st[i] *= gt;
                    acc1 = fma(st[i], float4(kp[i]), acc1);
                }
                float4 s4 = acc0 + acc1;
                float kv_mem = (s4.x + s4.y) + (s4.z + s4.w);
                kv_mem += simd_shuffle_xor(kv_mem, 1);
                kv_mem += simd_shuffle_xor(kv_mem, 2);

                const float delta = (v_val - kv_mem) * bt;

                float4 o0 = float4(0.0f);
                float4 o1 = float4(0.0f);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    st[i] = fma(float4(kp[i]), delta, st[i]);
                    o0 = fma(st[i], float4(qp[i]), o0);
                }
                #pragma unroll
                for (int i = 4; i < 8; ++i) {
                    st[i] = fma(float4(kp[i]), delta, st[i]);
                    o1 = fma(st[i], float4(qp[i]), o1);
                }
                float4 r4 = o0 + o1;
                float out = (r4.x + r4.y) + (r4.z + r4.w);
                out += simd_shuffle_xor(out, 1);
                out += simd_shuffle_xor(out, 2);

                if (lane_in_row == 0) {
                    y_out[size_t(t) * size_t(args.Hv * args.Dv) + size_t(hv * 128 + dv)] = bfloat(out);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_dv) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) st_ptr[i] = st[i];
    }
}

// Pass 5 HLO: Zero-SRAM, Zero-Barrier Vectorized (bfloat4/float4) GDN Recurrence!
// Keeps full 4 TGs/core occupancy (ZERO SRAM, ZERO barriers!), loads K ONCE via bfloat4 (8 loads vs 64 scalar)!
// Grid: (1, Dv / 32, Hv), TG: (128, 1, 1)
kernel void qwen4_gdn_recurrence_vec4_nosram_kernel(
    device bfloat* y_out [[buffer(0)]],
    device float* state_io [[buffer(1)]],
    const device bfloat* conv_out [[buffer(2)]],
    const device float* g_in [[buffer(3)]],
    const device float* beta_in [[buffer(4)]],
    constant GdnRecurArgs& args [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int hv = int(tgid.z);
    if (hv >= args.Hv) return;

    const int hk = hv / (args.Hv / args.Hk);
    const int row_in_sg = int(lane >> 2);
    const int lane_in_row = int(lane & 3u);
    const int dv = (int(tgid.y) * 4 + int(sg)) * 8 + row_in_sg;
    if (dv >= args.Dv) return;

    const int key_dim = args.Hk * args.Dk;
    const int val_off = 2 * key_dim;
    const int dk_v4 = lane_in_row * 8;

    device float4* st_ptr = reinterpret_cast<device float4*>(
        state_io + (size_t(hv) * size_t(args.Dv) + size_t(dv)) * 128ULL) + dk_v4;
    float4 st[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = st_ptr[i];

    for (int t = 0; t < args.T; ++t) {
        const device bfloat* row = conv_out + size_t(t) * size_t(args.C);
        const device bfloat4* qp = reinterpret_cast<const device bfloat4*>(row + hk * 128) + dk_v4;
        const device bfloat4* kp = reinterpret_cast<const device bfloat4*>(row + key_dim + hk * 128) + dk_v4;
        const float v_val = float(row[val_off + hv * 128 + dv]);
        const float gt = g_in[size_t(t) * size_t(args.Hv) + size_t(hv)];
        const float bt = beta_in[size_t(t) * size_t(args.Hv) + size_t(hv)];

        bfloat4 kb[8];
        float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            kb[i] = kp[i];
            st[i] *= gt;
            acc0 = fma(st[i], float4(kb[i]), acc0);
        }
        #pragma unroll
        for (int i = 4; i < 8; ++i) {
            kb[i] = kp[i];
            st[i] *= gt;
            acc1 = fma(st[i], float4(kb[i]), acc1);
        }
        float4 s4 = acc0 + acc1;
        float kv_mem = (s4.x + s4.y) + (s4.z + s4.w);
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        const float delta = (v_val - kv_mem) * bt;

        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            st[i] = fma(float4(kb[i]), delta, st[i]);
            o0 = fma(st[i], float4(qp[i]), o0);
        }
        #pragma unroll
        for (int i = 4; i < 8; ++i) {
            st[i] = fma(float4(kb[i]), delta, st[i]);
            o1 = fma(st[i], float4(qp[i]), o1);
        }
        float4 r4 = o0 + o1;
        float out = (r4.x + r4.y) + (r4.z + r4.w);
        out += simd_shuffle_xor(out, 1);
        out += simd_shuffle_xor(out, 2);

        if (lane_in_row == 0) {
            y_out[size_t(t) * size_t(args.Hv * args.Dv) + size_t(hv * 128 + dv)] = bfloat(out);
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) st_ptr[i] = st[i];
}


// =============================================================================
// Round 2: Zero-Backup Tree-Verify GDN & Multi-Stream Verify-K GDN Kernels!
// =============================================================================

struct GdnTreeArgs {
    int T;          // tree node count (1..8), DFS branch order from node 0
    int Hk;
    int Dk;
    int Hv;
    int Dv;
    int C;
    int K;          // 4
    int parent[8];  // parent[0] = -1, 0 <= parent[t] < t
};

// Zero-backup Tree-Verify GDN causal Conv1D + SiLU (T = 1..8 tree nodes).
// Node 0 commits conv_state in-place; nodes 1..T-1 gather exact ancestor taps (ZERO mutation!).
// Grid: ((C + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void qwen4_gdn_conv_silu_tree_kernel(
    device bfloat* conv_out [[buffer(0)]],        // [T, C]
    device bfloat* conv_state [[buffer(1)]],      // [3, C] updated for node 0 ONLY
    const device bfloat* mixed_qkv [[buffer(2)]], // [T, C]
    const device bfloat* conv_w [[buffer(3)]],    // [C, 4]
    constant GdnTreeArgs& args [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const int c = int(gid);
    if (c >= args.C) return;

    const size_t C = size_t(args.C);
    const float w0 = float(conv_w[size_t(c) * 4 + 0]);
    const float w1 = float(conv_w[size_t(c) * 4 + 1]);
    const float w2 = float(conv_w[size_t(c) * 4 + 2]);
    const float w3 = float(conv_w[size_t(c) * 4 + 3]);

    const float sp0 = float(conv_state[0 * C + size_t(c)]);
    const float sp1 = float(conv_state[1 * C + size_t(c)]);
    const float sp2 = float(conv_state[2 * C + size_t(c)]);

    float xval[8];
    for (int t = 0; t < args.T; ++t) xval[t] = float(mixed_qkv[size_t(t) * C + size_t(c)]);

    for (int t = 0; t < args.T; ++t) {
        const int p1 = args.parent[t];
        const int p2 = (p1 >= 0) ? args.parent[p1] : -1;
        const int p3 = (p2 >= 0) ? args.parent[p2] : -1;

        float t2 = 0.0f, t1 = 0.0f, t0 = 0.0f;
        if (p1 >= 0) {
            t2 = xval[p1];
            if (p2 >= 0) {
                t1 = xval[p2];
                t0 = (p3 >= 0) ? xval[p3] : sp2;
            } else {
                t1 = sp2;
                t0 = sp1;
            }
        } else {
            t2 = sp2;
            t1 = sp1;
            t0 = sp0;
        }
        const float acc = t0 * w0 + t1 * w1 + t2 * w2 + xval[t] * w3;
        conv_out[size_t(t) * C + size_t(c)] = bfloat(fast_silu(float(bfloat(acc))));
    }

    // Commit ONLY node 0 (anchor) into conv_state!
    conv_state[0 * C + size_t(c)] = bfloat(sp1);
    conv_state[1 * C + size_t(c)] = bfloat(sp2);
    conv_state[2 * C + size_t(c)] = bfloat(xval[0]);
}

// Zero-backup Tree-Verify GDN Recurrence (T = 1..8 nodes, multi-branch rooted at node 0!).
// Commits node 0 in-place into state_io; each branch advances st[32] in registers and reloads
// post-anchor state_io from L1 cache whenever parent[t] == 0 (ZERO extra registers / ZERO backup!).
// Note: Caller orders nodes in DFS branch order so parent[t] is either (t-1) or 0!
// Grid: (1, Dv / 32, Hv), TG: (128, 1, 1)
kernel void qwen4_gdn_recurrence_tree_kernel(
    device bfloat* y_out [[buffer(0)]],           // [T, Hv * Dv]
    device float* state_io [[buffer(1)]],         // [Hv, Dv, Dk] updated for node 0 ONLY
    const device bfloat* conv_out [[buffer(2)]],  // [T, C]
    const device float* g_in [[buffer(3)]],       // [T, Hv]
    const device float* beta_in [[buffer(4)]],    // [T, Hv]
    constant GdnTreeArgs& args [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int hv = int(tgid.z);
    if (hv >= args.Hv) return;

    const int hk = hv / (args.Hv / args.Hk);
    const int row_in_sg = int(lane >> 2);
    const int lane_in_row = int(lane & 3);
    const int dv = (int(tgid.y) * 4 + int(sg)) * 8 + row_in_sg;
    if (dv >= args.Dv) return;

    const int key_dim = args.Hk * args.Dk;
    const int val_off = 2 * key_dim;
    const int dk_base = lane_in_row * 32;
    device float* st_ptr = state_io + (size_t(hv) * size_t(args.Dv) + size_t(dv)) * size_t(args.Dk) + dk_base;

    float st[32];
    float part[8];
    for (int i = 0; i < 32; ++i) st[i] = st_ptr[i];

    int cur_node = -1;
    for (int t = 0; t < args.T; ++t) {
        if (t > 0 && args.parent[t] != cur_node) {
            // New branch starting from anchor node 0: reload post-anchor S_0 (hot in L1 cache!)
            for (int i = 0; i < 32; ++i) st[i] = st_ptr[i];
        }
        const device bfloat* row = conv_out + size_t(t) * size_t(args.C);
        const device bfloat* q_ptr = row + hk * args.Dk + dk_base;
        const device bfloat* k_ptr = row + key_dim + hk * args.Dk + dk_base;
        const float v_val = float(row[val_off + hv * args.Dv + dv]);
        const float gt = g_in[size_t(t) * size_t(args.Hv) + size_t(hv)];
        const float bt = beta_in[size_t(t) * size_t(args.Hv) + size_t(hv)];

        for (int pb = 0; pb < 8; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = pb * 4 + i;
                st[e] *= gt;
                acc += st[e] * float(k_ptr[e]);
            }
            part[pb] = acc;
        }
        float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) +
                       ((part[4] + part[5]) + (part[6] + part[7]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        const float delta = (v_val - kv_mem) * bt;
        for (int pb = 0; pb < 8; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = pb * 4 + i;
                st[e] = fma(float(k_ptr[e]), delta, st[e]);
                if (t == 0) st_ptr[e] = st[e];
                acc += st[e] * float(q_ptr[e]);
            }
            part[pb] = acc;
        }
        float out_t = ((part[0] + part[1]) + (part[2] + part[3])) +
                      ((part[4] + part[5]) + (part[6] + part[7]));
        out_t += simd_shuffle_xor(out_t, 1);
        out_t += simd_shuffle_xor(out_t, 2);
        if (lane_in_row == 0) {
            y_out[size_t(t) * size_t(args.Hv * args.Dv) + size_t(hv * args.Dv + dv)] = bfloat(out_t);
        }
        cur_node = t;
    }
}

struct GdnMultiKArgs {
    int W;
    int T_per;  // K + 1 tokens per stream (2..8), contiguous row layout r = s * T_per + t
    int Hk;
    int Dk;
    int Hv;
    int Dv;
    int C;
    int K;      // 4
};

// Zero-backup Multi-Stream Verify-K GDN Conv1D + SiLU (W streams x T_per rows <= 16).
// Row layout: [W, T_per, C]. t=0 per stream commits conv_state in-place; t=1..T_per-1 read-only!
// Grid: ((C + 255) / 256, W, 1), TG: (256, 1, 1)
kernel void qwen4_gdn_conv_silu_multi_verify_k_kernel(
    device bfloat* conv_out [[buffer(0)]],
    const device bfloat* mixed_qkv [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]],
    device bfloat* st0 [[buffer(3)]],
    device bfloat* st1 [[buffer(4)]],
    device bfloat* st2 [[buffer(5)]],
    device bfloat* st3 [[buffer(6)]],
    device bfloat* st4 [[buffer(7)]],
    device bfloat* st5 [[buffer(8)]],
    device bfloat* st6 [[buffer(9)]],
    device bfloat* st7 [[buffer(10)]],
    constant GdnMultiKArgs& args [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int s = int(gid.y);
    if (c >= args.C || s >= args.W) return;

    device bfloat* st = (s == 0) ? st0 : (s == 1) ? st1 : (s == 2) ? st2 : (s == 3) ? st3
                      : (s == 4) ? st4 : (s == 5) ? st5 : (s == 6) ? st6 : st7;
    const size_t C = size_t(args.C);
    const float w0 = float(conv_w[size_t(c) * 4 + 0]);
    const float w1 = float(conv_w[size_t(c) * 4 + 1]);
    const float w2 = float(conv_w[size_t(c) * 4 + 2]);
    const float w3 = float(conv_w[size_t(c) * 4 + 3]);

    float r0 = float(st[0 * C + size_t(c)]);
    float r1 = float(st[1 * C + size_t(c)]);
    float r2 = float(st[2 * C + size_t(c)]);

    for (int t = 0; t < args.T_per; ++t) {
        const size_t idx = size_t(s * args.T_per + t) * C + size_t(c);
        const float cur = float(mixed_qkv[idx]);
        const float acc = r0 * w0 + r1 * w1 + r2 * w2 + cur * w3;
        conv_out[idx] = bfloat(fast_silu(float(bfloat(acc))));
        r0 = r1; r1 = r2; r2 = cur;
        if (t == 0) {
            st[0 * C + size_t(c)] = bfloat(r0);
            st[1 * C + size_t(c)] = bfloat(r1);
            st[2 * C + size_t(c)] = bfloat(r2);
        }
    }
}

// Zero-backup Multi-Stream Verify-K GDN Recurrence (W streams x T_per rows <= 16).
// Row layout: [W, T_per, ...]. t=0 per stream commits state_io in-place; t=1..T_per-1 read-only!
// Grid: (W, Dv / 32, Hv), TG: (128, 1, 1)
kernel void qwen4_gdn_recurrence_multi_verify_k_kernel(
    device bfloat* y_out [[buffer(0)]],
    const device bfloat* conv_out [[buffer(1)]],
    const device float* g_in [[buffer(2)]],
    const device float* beta_in [[buffer(3)]],
    device float* st0 [[buffer(4)]],
    device float* st1 [[buffer(5)]],
    device float* st2 [[buffer(6)]],
    device float* st3 [[buffer(7)]],
    device float* st4 [[buffer(8)]],
    device float* st5 [[buffer(9)]],
    device float* st6 [[buffer(10)]],
    device float* st7 [[buffer(11)]],
    constant GdnMultiKArgs& args [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int s = int(tgid.x);
    const int hv = int(tgid.z);
    if (s >= args.W || hv >= args.Hv) return;

    const int hk = hv / (args.Hv / args.Hk);
    const int row_in_sg = int(lane >> 2);
    const int lane_in_row = int(lane & 3);
    const int dv = (int(tgid.y) * 4 + int(sg)) * 8 + row_in_sg;
    if (dv >= args.Dv) return;

    device float* state_io = (s == 0) ? st0 : (s == 1) ? st1 : (s == 2) ? st2 : (s == 3) ? st3
                           : (s == 4) ? st4 : (s == 5) ? st5 : (s == 6) ? st6 : st7;

    const int key_dim = args.Hk * args.Dk;
    const int val_off = 2 * key_dim;
    const int dk_base = lane_in_row * 32;
    device float* st_ptr = state_io + (size_t(hv) * size_t(args.Dv) + size_t(dv)) * size_t(args.Dk) + dk_base;

    float st[32];
    float part[8];
    for (int i = 0; i < 32; ++i) st[i] = st_ptr[i];

    for (int t = 0; t < args.T_per; ++t) {
        const int row_idx = s * args.T_per + t;
        const device bfloat* row = conv_out + size_t(row_idx) * size_t(args.C);
        const device bfloat* q_ptr = row + hk * args.Dk + dk_base;
        const device bfloat* k_ptr = row + key_dim + hk * args.Dk + dk_base;
        const float v_val = float(row[val_off + hv * args.Dv + dv]);
        const float gt = g_in[size_t(row_idx) * size_t(args.Hv) + size_t(hv)];
        const float bt = beta_in[size_t(row_idx) * size_t(args.Hv) + size_t(hv)];

        for (int pb = 0; pb < 8; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = pb * 4 + i;
                st[e] *= gt;
                acc += st[e] * float(k_ptr[e]);
            }
            part[pb] = acc;
        }
        float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) +
                       ((part[4] + part[5]) + (part[6] + part[7]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        const float delta = (v_val - kv_mem) * bt;
        for (int pb = 0; pb < 8; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = pb * 4 + i;
                st[e] = fma(float(k_ptr[e]), delta, st[e]);
                if (t == 0) st_ptr[e] = st[e];
                acc += st[e] * float(q_ptr[e]);
            }
            part[pb] = acc;
        }
        float out_t = ((part[0] + part[1]) + (part[2] + part[3])) +
                      ((part[4] + part[5]) + (part[6] + part[7]));
        out_t += simd_shuffle_xor(out_t, 1);
        out_t += simd_shuffle_xor(out_t, 2);
        if (lane_in_row == 0) {
            y_out[size_t(row_idx) * size_t(args.Hv * args.Dv) + size_t(hv * args.Dv + dv)] = bfloat(out_t);
        }
    }
}
