#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// =============================================================================
// Shared Types & Constants (100% ASCII, strict IEEE-754 -fno-fast-math)
// =============================================================================
constant int kAttnMaxSplits = 16;
constant int kDsparkBlockTokens = 16;

struct DecodeStepMeta {
    int pos;
    int seq_len;
};

// Exact BF16 helpers (Apple9 M4 Pro native hardware bfloat)
inline float bf_f(bfloat v) { return float(v); }
inline bfloat to_bf(float f) { return bfloat(f); }
inline float bf_round(float f) { return float(bfloat(f)); }
inline float bf_u16(ushort u) { return as_type<float>(uint(u) << 16); }

// Apple9 constant-cache LUT IEEE-754 decoders (2.1x-2.2x faster than fcsel -> 246-260 GB/s!)
constant float kE2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
constant half kE2M1HalfLut[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};
constant float kNF3Lut[8] = {
    -1.0000000f, -0.6197732f, -0.3489056f, -0.1128678f,
    0.1128678f,  0.3489056f,  0.6197732f,  1.0000000f
};
constant half kNF3HalfLut[8] = {
    -1.0000000h, -0.6197732h, -0.3489056h, -0.1128678h,
    0.1128678h,  0.3489056h,  0.6197732h,  1.0000000h
};

inline float e2m1_dev(uint n) {
    return kE2M1Lut[n & 15u];
}

// Exact FP16 e2m1 (all 16 e2m1 values are exact in IEEE-754 half)
inline half e2m1_half(uint n) {
    return kE2M1HalfLut[n & 15u];
}

inline half nf3_decode_half(uint q) {
    return kNF3HalfLut[q & 7u];
}

constant float kE4M3Lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, NAN,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, -NAN
};

inline float e4m3_dev(uint n) {
    return kE4M3Lut[n & 255u];
}

inline float e8m0_dev(uint n) {
    return (n == 0u) ? as_type<float>(0x00400000u) : as_type<float>(n << 23);
}

inline float nf3_decode_reg(uint q) {
    return kNF3Lut[q & 7u];
}

inline float make_nf3_lut(uint lane) { return nf3_decode_reg(lane & 7u); }

// Deterministic SIMD-group (width 32 on Apple GPUs) reductions
inline float warp_sum(float v) {
    v += simd_shuffle_xor(v, 16);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float warp_max(float v) {
    v = fmax(v, simd_shuffle_xor(v, 16));
    v = fmax(v, simd_shuffle_xor(v, 8));
    v = fmax(v, simd_shuffle_xor(v, 4));
    v = fmax(v, simd_shuffle_xor(v, 2));
    v = fmax(v, simd_shuffle_xor(v, 1));
    return v;
}

inline float subwarp_sum_16(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float subwarp_sum_8(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float subwarp_sum_4(float v) {
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float block_sum_1(float v, threadgroup float* sh, uint tid, uint tg_size) {
    const uint lane = tid & 31u;
    const uint w = tid >> 5;
    const uint nw = tg_size >> 5;
    v = warp_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) sh[w] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float t = (lane < nw) ? sh[lane] : 0.0f;
    return simd_shuffle(warp_sum(t), 0);
}

inline float query_scale_c(int C) {
    return (C == 2304) ? (1.0f / 48.0f) : rsqrt(float(C));
}

inline void softmax2_f(float l0, float l1, threadgroup float* w) {
    const float m = fmax(l0, l1);
    const float e0 = exp(l0 - m);
    const float e1 = exp(l1 - m);
    const float d = e0 + e1;
    w[0] = e0 / d;
    w[1] = e1 / d;
}

// =============================================================================
// KV Cache Helpers: k8v4 / k4v4 / Global Rotated k3v3 (k4v4-g3) / Local BF16 (bit 2 = 4)
// =============================================================================
inline ulong kv_tok_bytes(int code, bool is_global, int kv_heads) {
    if (!is_global && ((code & 4) != 0)) return ulong(kv_heads) * 512ul;
    if (is_global && ((code & 2) != 0)) return ulong(kv_heads) * 104ul;
    return ulong(kv_heads) * (((code & 1) != 0) ? 144ul : 208ul);
}

inline float kv_rot_sign(int d) {
    return ((uint(d) * 0x9E3779B1u) & 0x80000000u) ? -1.0f : 1.0f;
}

inline void wht128_lane(thread float& a0, thread float& a1, thread float& a2, thread float& a3, int lane) {
    const float s0 = a0 + a1, d0 = a0 - a1, s1 = a2 + a3, d1 = a2 - a3;
    a0 = s0 + s1; a1 = d0 + d1; a2 = s0 - s1; a3 = d0 - d1;
    for (int m = 1; m < 32; m <<= 1) {
        const float p0 = simd_shuffle_xor(a0, ushort(m));
        const float p1 = simd_shuffle_xor(a1, ushort(m));
        const float p2 = simd_shuffle_xor(a2, ushort(m));
        const float p3 = simd_shuffle_xor(a3, ushort(m));
        const bool hi = (lane & m) != 0;
        a0 = hi ? (p0 - a0) : (a0 + p0);
        a1 = hi ? (p1 - a1) : (a1 + p1);
        a2 = hi ? (p2 - a2) : (a2 + p2);
        a3 = hi ? (p3 - a3) : (a3 + p3);
    }
    const float r = 0.08838834764831845f;  // 1 / sqrt(128)
    a0 *= r; a1 *= r; a2 *= r; a3 *= r;
}

inline void kv_rotate_fwd(thread float* x, int lane) {
    for (int i = 0; i < 4; ++i) x[i] *= kv_rot_sign(lane * 4 + i);
    wht128_lane(x[0], x[1], x[2], x[3], lane);
}

inline void kv_rotate_inv(thread float& a0, thread float& a1, thread float& a2, thread float& a3, int lane) {
    wht128_lane(a0, a1, a2, a3, lane);
    a0 *= kv_rot_sign(lane * 4 + 0);
    a1 *= kv_rot_sign(lane * 4 + 1);
    a2 *= kv_rot_sign(lane * 4 + 2);
    a3 *= kv_rot_sign(lane * 4 + 3);
}

inline float e4m3_pos_decode(uint b) {
    return kE4M3Lut[b & 127u];
}

inline uint e4m3_pos_encode_up(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x <= 0.013671875f) {
        const float m = ceil(x * 512.0f);
        return (m >= 8.0f) ? 8u : uint(m);
    }
    int ex = 0;
    const float f = frexp(x, ex);
    int e = ex - 1;
    int m = int(ceil((2.0f * f - 1.0f) * 8.0f));
    if (m >= 8) { m = 0; e += 1; }
    int eb = e + 7;
    if (eb < 1) { eb = 1; m = 0; }
    if (eb > 15 || (eb == 15 && m > 6)) return 0x7Eu;
    return (uint(eb) << 3) | uint(m);
}

inline void quant3_store(float x0, float x1, float x2, float x3, float amax,
                         device uchar* lo_dst, device uchar* hi_dst, device uchar* sc_dst, int lane) {
    const uint sc_code = e4m3_pos_encode_up(amax * (1.0f / 3.5f));
    const float sc = e4m3_pos_decode(sc_code);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const int c0 = clamp(int(rint(x0 * inv + 3.5f)), 0, 7);
    const int c1 = clamp(int(rint(x1 * inv + 3.5f)), 0, 7);
    const int c2 = clamp(int(rint(x2 * inv + 3.5f)), 0, 7);
    const int c3 = clamp(int(rint(x3 * inv + 3.5f)), 0, 7);
    lo_dst[lane] = uchar((c0 & 3) | ((c1 & 3) << 2) | ((c2 & 3) << 4) | ((c3 & 3) << 6));
    const uint hi = uint((c0 >> 2) | ((c1 >> 2) << 1) | ((c2 >> 2) << 2) | ((c3 >> 2) << 3));
    const uint hi_odd = simd_shuffle_xor(hi, 1);
    if ((lane & 1) == 0) hi_dst[lane >> 1] = uchar(hi | (hi_odd << 4));
    if ((lane & 7) == 0) sc_dst[lane >> 3] = uchar(sc_code);
}

inline void write_k3v3_token_head(
    device const bfloat* k_raw_row,
    device const bfloat* v_raw_row,
    device uchar* tok_ptr,
    int h, int kv_heads, float qk_clip, float eps, int lane) {
    const ulong H = ulong(kv_heads);

    float kv[4];
    float k_ss = 0.0f;
    for (int i = 0; i < 4; ++i) {
        kv[i] = bf_f(k_raw_row[h * 128 + lane * 4 + i]);
        k_ss = fma(kv[i], kv[i], k_ss);
    }
    const float k_norm = sqrt(warp_sum(k_ss));
    const float k_fac = fmin(qk_clip / (k_norm + 1e-6f), 1.0f);
    for (int i = 0; i < 4; ++i) kv[i] *= k_fac;
    kv_rotate_fwd(kv, lane);
    float k_amax = fmax(fmax(fabs(kv[0]), fabs(kv[1])), fmax(fabs(kv[2]), fabs(kv[3])));
    k_amax = fmax(k_amax, simd_shuffle_xor(k_amax, 4));
    k_amax = fmax(k_amax, simd_shuffle_xor(k_amax, 2));
    k_amax = fmax(k_amax, simd_shuffle_xor(k_amax, 1));
    quant3_store(kv[0], kv[1], kv[2], kv[3], k_amax,
                 tok_ptr + h * 32, tok_ptr + H * 32 + h * 16, tok_ptr + H * 96 + h * 4, lane);

    float vv[4];
    float v_ss = 0.0f;
    for (int i = 0; i < 4; ++i) {
        vv[i] = bf_f(v_raw_row[h * 128 + lane * 4 + i]);
        v_ss = fma(vv[i], vv[i], v_ss);
    }
    const float v_r = rsqrt(warp_sum(v_ss) * (1.0f / 128.0f) + eps);
    for (int i = 0; i < 4; ++i) vv[i] *= v_r;
    kv_rotate_fwd(vv, lane);
    float v_amax = fmax(fmax(fabs(vv[0]), fabs(vv[1])), fmax(fabs(vv[2]), fabs(vv[3])));
    v_amax = fmax(v_amax, simd_shuffle_xor(v_amax, 4));
    v_amax = fmax(v_amax, simd_shuffle_xor(v_amax, 2));
    v_amax = fmax(v_amax, simd_shuffle_xor(v_amax, 1));
    quant3_store(vv[0], vv[1], vv[2], vv[3], v_amax,
                 tok_ptr + H * 48 + h * 32, tok_ptr + H * 80 + h * 16, tok_ptr + H * 100 + h * 4, lane);
}

inline void write_bf16_token_head(
    device const bfloat* k_raw_row,
    device const bfloat* v_raw_row,
    device uchar* tok_ptr,
    int h, int kv_heads, float qk_clip, float eps, int lane) {
    const float4 kv4 = float4(*(reinterpret_cast<device const bfloat4*>(k_raw_row + h * 128 + lane * 4)));
    const float k_norm = sqrt(warp_sum(dot(kv4, kv4)));
    const float k_fac = fmin(qk_clip / (k_norm + 1e-6f), 1.0f);
    device bfloat* tok_bf = reinterpret_cast<device bfloat*>(tok_ptr);
    *(reinterpret_cast<device bfloat4*>(tok_bf + h * 128 + lane * 4)) = bfloat4(kv4 * k_fac);

    const float4 vv4 = float4(*(reinterpret_cast<device const bfloat4*>(v_raw_row + h * 128 + lane * 4)));
    const float v_r = rsqrt(warp_sum(dot(vv4, vv4)) * (1.0f / 128.0f) + eps);
    *(reinterpret_cast<device bfloat4*>(tok_bf + kv_heads * 128 + h * 128 + lane * 4)) = bfloat4(vv4 * v_r);
}

inline void write_k8v4_token_head(
    device const bfloat* k_raw_row,
    device const bfloat* v_raw_row,
    device uchar* tok_ptr,
    int h, int kv_heads, float qk_clip, float eps, int k4v4, int lane) {
    const ulong k_scales_off = ulong(kv_heads) * ((k4v4 & 1) ? 64ul : 128ul);
    const ulong v_codes_off = ulong(kv_heads) * ((k4v4 & 1) ? 72ul : 136ul);
    const ulong v_scales_off = ulong(kv_heads) * ((k4v4 & 1) ? 136ul : 200ul);

    float kv[4];
    float k_ss = 0.0f;
    for (int i = 0; i < 4; ++i) {
        kv[i] = bf_f(k_raw_row[h * 128 + lane * 4 + i]);
        k_ss = fma(kv[i], kv[i], k_ss);
    }
    const float k_norm = sqrt(warp_sum(k_ss));
    const float k_fac = fmin(qk_clip / (k_norm + 1e-6f), 1.0f);
    for (int i = 0; i < 4; ++i) kv[i] *= k_fac;

    float k_amax = fmax(fmax(fabs(kv[0]), fabs(kv[1])), fmax(fabs(kv[2]), fabs(kv[3])));
    k_amax = fmax(k_amax, simd_shuffle_xor(k_amax, 4));
    k_amax = fmax(k_amax, simd_shuffle_xor(k_amax, 2));
    k_amax = fmax(k_amax, simd_shuffle_xor(k_amax, 1));

    if ((k4v4 & 1) != 0) {
        const half k_sc_h = half(k_amax / 7.0f);
        const float k_sc = float(k_sc_h);
        const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
        device uchar* k_dst = tok_ptr + h * 64 + lane * 2;
        const int q0 = clamp(int(rint(kv[0] * k_inv)), -7, 7) + 8;
        const int q1 = clamp(int(rint(kv[1] * k_inv)), -7, 7) + 8;
        const int q2 = clamp(int(rint(kv[2] * k_inv)), -7, 7) + 8;
        const int q3 = clamp(int(rint(kv[3] * k_inv)), -7, 7) + 8;
        k_dst[0] = uchar((q0 & 0xf) | ((q1 & 0xf) << 4));
        k_dst[1] = uchar((q2 & 0xf) | ((q3 & 0xf) << 4));
        if ((lane & 7) == 0) {
            (reinterpret_cast<device half*>(tok_ptr + k_scales_off))[h * 4 + (lane >> 3)] = k_sc_h;
        }
    } else {
        const half k_sc_h = half(k_amax / 127.0f);
        const float k_sc = float(k_sc_h);
        const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
        device char* k_dst = reinterpret_cast<device char*>(tok_ptr) + h * 128 + lane * 4;
        for (int i = 0; i < 4; ++i) {
            k_dst[i] = char(clamp(int(rint(kv[i] * k_inv)), -127, 127));
        }
        if ((lane & 7) == 0) {
            (reinterpret_cast<device half*>(tok_ptr + k_scales_off))[h * 4 + (lane >> 3)] = k_sc_h;
        }
    }

    float vv[4];
    float v_ss = 0.0f;
    for (int i = 0; i < 4; ++i) {
        vv[i] = bf_f(v_raw_row[h * 128 + lane * 4 + i]);
        v_ss = fma(vv[i], vv[i], v_ss);
    }
    const float v_r = rsqrt(warp_sum(v_ss) * (1.0f / 128.0f) + eps);
    for (int i = 0; i < 4; ++i) vv[i] *= v_r;

    float v_amax = fmax(fmax(fabs(vv[0]), fabs(vv[1])), fmax(fabs(vv[2]), fabs(vv[3])));
    v_amax = fmax(v_amax, simd_shuffle_xor(v_amax, 4));
    v_amax = fmax(v_amax, simd_shuffle_xor(v_amax, 2));
    v_amax = fmax(v_amax, simd_shuffle_xor(v_amax, 1));
    const half v_sc_h = half(v_amax / 7.0f);
    const float v_sc = float(v_sc_h);
    const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;

    device uchar* v_dst = tok_ptr + v_codes_off + h * 64 + lane * 2;
    const int q0 = clamp(int(rint(vv[0] * v_inv)), -7, 7) + 8;
    const int q1 = clamp(int(rint(vv[1] * v_inv)), -7, 7) + 8;
    const int q2 = clamp(int(rint(vv[2] * v_inv)), -7, 7) + 8;
    const int q3 = clamp(int(rint(vv[3] * v_inv)), -7, 7) + 8;
    v_dst[0] = uchar((q0 & 0xf) | ((q1 & 0xf) << 4));
    v_dst[1] = uchar((q2 & 0xf) | ((q3 & 0xf) << 4));
    if ((lane & 7) == 0) {
        (reinterpret_cast<device half*>(tok_ptr + v_scales_off))[h * 4 + (lane >> 3)] = v_sc_h;
    }
}

inline void dequant_kv4_lane(
    device const uchar* tok_ptr, int kvh, int lane, int g_idx, int kv_heads, int k4v4,
    thread float& k0, thread float& k1, thread float& k2, thread float& k3,
    thread float& v0, thread float& v1, thread float& v2, thread float& v3) {
    if ((k4v4 & 1) != 0) {
        const ulong k_scales_off = ulong(kv_heads) * 64ul;
        const ulong v_codes_off = ulong(kv_heads) * 72ul;
        const ulong v_scales_off = ulong(kv_heads) * 136ul;
        const float k_sc = float((reinterpret_cast<device const half*>(tok_ptr + k_scales_off))[kvh * 4 + g_idx]);
        const ushort k_pack = *(reinterpret_cast<device const ushort*>(tok_ptr + kvh * 64 + lane * 2));
        k0 = float(int(k_pack & 0xfu) - 8) * k_sc;
        k1 = float(int((k_pack >> 4) & 0xfu) - 8) * k_sc;
        k2 = float(int((k_pack >> 8) & 0xfu) - 8) * k_sc;
        k3 = float(int((k_pack >> 12) & 0xfu) - 8) * k_sc;

        const float v_sc = float((reinterpret_cast<device const half*>(tok_ptr + v_scales_off))[kvh * 4 + g_idx]);
        const ushort v_pack = *(reinterpret_cast<device const ushort*>(tok_ptr + v_codes_off + kvh * 64 + lane * 2));
        v0 = float(int(v_pack & 0xfu) - 8) * v_sc;
        v1 = float(int((v_pack >> 4) & 0xfu) - 8) * v_sc;
        v2 = float(int((v_pack >> 8) & 0xfu) - 8) * v_sc;
        v3 = float(int((v_pack >> 12) & 0xfu) - 8) * v_sc;
    } else {
        const ulong k_scales_off = ulong(kv_heads) * 128ul;
        const ulong v_codes_off = ulong(kv_heads) * 136ul;
        const ulong v_scales_off = ulong(kv_heads) * 200ul;
        const float k_sc = float((reinterpret_cast<device const half*>(tok_ptr + k_scales_off))[kvh * 4 + g_idx]);
        const uint k_pack = *(reinterpret_cast<device const uint*>(tok_ptr + kvh * 128 + lane * 4));
        k0 = float(char(k_pack & 0xffu)) * k_sc;
        k1 = float(char((k_pack >> 8) & 0xffu)) * k_sc;
        k2 = float(char((k_pack >> 16) & 0xffu)) * k_sc;
        k3 = float(char((k_pack >> 24) & 0xffu)) * k_sc;

        const float v_sc = float((reinterpret_cast<device const half*>(tok_ptr + v_scales_off))[kvh * 4 + g_idx]);
        const ushort v_pack = *(reinterpret_cast<device const ushort*>(tok_ptr + v_codes_off + kvh * 64 + lane * 2));
        v0 = float(int(v_pack & 0xfu) - 8) * v_sc;
        v1 = float(int((v_pack >> 4) & 0xfu) - 8) * v_sc;
        v2 = float(int((v_pack >> 8) & 0xfu) - 8) * v_sc;
        v3 = float(int((v_pack >> 12) & 0xfu) - 8) * v_sc;
    }
}

// Pass 16: Split K-only and V-only decoders for k4v4/k8v4 so long-context multi-stream
// decode keeps only 4 live V floats instead of 16 across the 4-token softmax block.
inline float4 dequant_kv4_k_lane(
    device const uchar* tok_ptr, int kvh, int lane, int g_idx, int kv_heads, int k4v4) {
    if ((k4v4 & 1) != 0) {
        const ulong k_scales_off = ulong(kv_heads) * 64ul;
        const float k_sc = float((reinterpret_cast<device const half*>(tok_ptr + k_scales_off))[kvh * 4 + g_idx]);
        const ushort k_pack = *(reinterpret_cast<device const ushort*>(tok_ptr + kvh * 64 + lane * 2));
        return float4(float(int(k_pack & 0xfu) - 8),
                      float(int((k_pack >> 4) & 0xfu) - 8),
                      float(int((k_pack >> 8) & 0xfu) - 8),
                      float(int((k_pack >> 12) & 0xfu) - 8)) * k_sc;
    } else {
        const ulong k_scales_off = ulong(kv_heads) * 128ul;
        const float k_sc = float((reinterpret_cast<device const half*>(tok_ptr + k_scales_off))[kvh * 4 + g_idx]);
        const uint k_pack = *(reinterpret_cast<device const uint*>(tok_ptr + kvh * 128 + lane * 4));
        return float4(float(char(k_pack & 0xffu)),
                      float(char((k_pack >> 8) & 0xffu)),
                      float(char((k_pack >> 16) & 0xffu)),
                      float(char((k_pack >> 24) & 0xffu))) * k_sc;
    }
}

inline float4 dequant_kv4_v_raw_sc(
    device const uchar* tok_ptr, int kvh, int lane, int g_idx, int kv_heads, int k4v4,
    thread float& v_sc_out) {
    const ulong v_codes_off = ((k4v4 & 1) != 0) ? (ulong(kv_heads) * 72ul) : (ulong(kv_heads) * 136ul);
    const ulong v_scales_off = ((k4v4 & 1) != 0) ? (ulong(kv_heads) * 136ul) : (ulong(kv_heads) * 200ul);
    v_sc_out = float((reinterpret_cast<device const half*>(tok_ptr + v_scales_off))[kvh * 4 + g_idx]);
    const ushort v_pack = *(reinterpret_cast<device const ushort*>(tok_ptr + v_codes_off + kvh * 64 + lane * 2));
    return float4(float(int(v_pack & 0xfu) - 8),
                  float(int((v_pack >> 4) & 0xfu) - 8),
                  float(int((v_pack >> 8) & 0xfu) - 8),
                  float(int((v_pack >> 12) & 0xfu) - 8));
}

inline void dequant_k3v3_lane(
    device const uchar* tok_ptr, int kvh, int lane, int g_idx, int kv_heads, bool rot_domain,
    thread float& k0, thread float& k1, thread float& k2, thread float& k3,
    thread float& v0, thread float& v1, thread float& v2, thread float& v3) {
    const ulong H = ulong(kv_heads);
    const float k_sc = e4m3_pos_decode(uint(tok_ptr[H * 96 + kvh * 4 + g_idx]));
    const uint k_lo = uint(tok_ptr[kvh * 32 + lane]);
    const uint k_hi = (uint(tok_ptr[H * 32 + kvh * 16 + (lane >> 1)]) >> ((lane & 1) * 4)) & 0xfu;
    k0 = (float((k_lo & 3u) | ((k_hi & 1u) << 2)) - 3.5f) * k_sc;
    k1 = (float(((k_lo >> 2) & 3u) | (((k_hi >> 1) & 1u) << 2)) - 3.5f) * k_sc;
    k2 = (float(((k_lo >> 4) & 3u) | (((k_hi >> 2) & 1u) << 2)) - 3.5f) * k_sc;
    k3 = (float(((k_lo >> 6) & 3u) | (((k_hi >> 3) & 1u) << 2)) - 3.5f) * k_sc;

    const float v_sc = e4m3_pos_decode(uint(tok_ptr[H * 100 + kvh * 4 + g_idx]));
    const uint v_lo = uint(tok_ptr[H * 48 + kvh * 32 + lane]);
    const uint v_hi = (uint(tok_ptr[H * 80 + kvh * 16 + (lane >> 1)]) >> ((lane & 1) * 4)) & 0xfu;
    v0 = (float((v_lo & 3u) | ((v_hi & 1u) << 2)) - 3.5f) * v_sc;
    v1 = (float(((v_lo >> 2) & 3u) | (((v_hi >> 1) & 1u) << 2)) - 3.5f) * v_sc;
    v2 = (float(((v_lo >> 4) & 3u) | (((v_hi >> 2) & 1u) << 2)) - 3.5f) * v_sc;
    v3 = (float(((v_lo >> 6) & 3u) | (((v_hi >> 3) & 1u) << 2)) - 3.5f) * v_sc;

    if (!rot_domain) {
        kv_rotate_inv(k0, k1, k2, k3, lane);
        kv_rotate_inv(v0, v1, v2, v3, lane);
    }
}

inline void dequant_kv_any(
    device const uchar* tok_ptr, int kvh, int lane, int g_idx, int kv_heads, int code,
    bool is_global, bool rot_domain,
    thread float& k0, thread float& k1, thread float& k2, thread float& k3,
    thread float& v0, thread float& v1, thread float& v2, thread float& v3) {
    if (!is_global && ((code & 4) != 0)) {
        device const bfloat* tok_bf = reinterpret_cast<device const bfloat*>(tok_ptr);
        const float4 kv4 = float4(*(reinterpret_cast<device const bfloat4*>(tok_bf + kvh * 128 + lane * 4)));
        const float4 vv4 = float4(*(reinterpret_cast<device const bfloat4*>(tok_bf + kv_heads * 128 + kvh * 128 + lane * 4)));
        k0 = kv4.x; k1 = kv4.y; k2 = kv4.z; k3 = kv4.w;
        v0 = vv4.x; v1 = vv4.y; v2 = vv4.z; v3 = vv4.w;
    } else if (is_global && ((code & 2) != 0)) {
        dequant_k3v3_lane(tok_ptr, kvh, lane, g_idx, kv_heads, rot_domain, k0, k1, k2, k3, v0, v1, v2, v3);
    } else {
        dequant_kv4_lane(tok_ptr, kvh, lane, g_idx, kv_heads, code, k0, k1, k2, k3, v0, v1, v2, v3);
    }
}

inline device const uchar* global_kv_tok_ptr_ro(
    device const uchar* vram_slab, device const uchar* host_slab, int has_host, int vram_blocks,
    int phys_blk, int visit_sub_idx, int num_global_visits,
    int tok_in_blk, ulong visit_stride, ulong tok_bytes) {
    const bool in_host = (has_host != 0) && (phys_blk >= vram_blocks);
    device const uchar* base = in_host ? host_slab : vram_slab;
    const ulong local_blk = ulong(in_host ? (phys_blk - vram_blocks) : phys_blk);
    return base + (local_blk * ulong(num_global_visits) + ulong(visit_sub_idx)) * visit_stride +
           ulong(tok_in_blk) * tok_bytes;
}

inline device uchar* global_kv_tok_ptr_rw(
    device uchar* vram_slab, device uchar* host_slab, int has_host, int vram_blocks,
    int phys_blk, int visit_sub_idx, int num_global_visits,
    int tok_in_blk, ulong visit_stride, ulong tok_bytes) {
    const bool in_host = (has_host != 0) && (phys_blk >= vram_blocks);
    device uchar* base = in_host ? host_slab : vram_slab;
    const ulong local_blk = ulong(in_host ? (phys_blk - vram_blocks) : phys_blk);
    return base + (local_blk * ulong(num_global_visits) + ulong(visit_sub_idx)) * visit_stride +
           ulong(tok_in_blk) * tok_bytes;
}
