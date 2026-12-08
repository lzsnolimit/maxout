#include "qwen4_common.h"

// =============================================================================
// Gated DeltaNet (30/40 layers) Native Apple9 Metal Kernels
// =============================================================================

struct GdnConvArgs {
    int T;        // sequence length (1 for decode, chunk for prefill)
    int C;        // 8192 = 2 * key_dim (2048) + value_dim (4096)
    int K;        // 4 (linear_conv_kernel_dim)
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

    for (int t = 0; t < T; ++t) {
        const size_t idx = size_t(t) * size_t(C) + size_t(c);
        const float cur = float(mixed_qkv[idx]);
        const float acc = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
        conv_out[idx] = bfloat(fast_silu(float(bfloat(acc))));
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
    int M;       // total token rows (T for single stream, ways for multi-stream)
    int Hk;      // 16
    int Dk;      // 128
    int Hv;      // 32
    int Dv;      // 128
    int C;       // 8192 = 2*Hk*Dk + Hv*Dv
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
            const size_t idx = size_t(m) * size_t(args.Hv) + size_t(lane);
            const float av = float(a_in[idx]) + dt_bias[lane];
            const float sp = fast_softplus(av);
            g_out[idx] = exp(-exp(A_log[lane]) * sp);
            beta_out[idx] = fast_sigmoid(float(b_in[idx]));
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
    const size_t base = (size_t(m) * size_t(args.Hv) + size_t(hv)) * size_t(Dv);
    device bfloat* y_ptr = y_io + base;
    const device bfloat* z_ptr = z_in + base;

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
