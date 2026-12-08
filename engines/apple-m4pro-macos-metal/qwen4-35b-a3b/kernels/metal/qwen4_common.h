#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// =============================================================================
// Shared Apple9 (M4 Pro) Qwen4-35B-A3B Metal Helpers
// =============================================================================

inline float bf16_to_f32(bfloat x) { return float(x); }
inline bfloat f32_to_bf16(float x) { return bfloat(x); }

inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float fast_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// Unpack 8 x 4-bit unsigned codes from 1 uint32 (MLX affine little-endian).
inline void unpack_q4_u32(uint word, float s, float b, thread float out[8]) {
    out[0] = float( word        & 0xFu) * s + b;
    out[1] = float((word >>  4) & 0xFu) * s + b;
    out[2] = float((word >>  8) & 0xFu) * s + b;
    out[3] = float((word >> 12) & 0xFu) * s + b;
    out[4] = float((word >> 16) & 0xFu) * s + b;
    out[5] = float((word >> 20) & 0xFu) * s + b;
    out[6] = float((word >> 24) & 0xFu) * s + b;
    out[7] = float((word >> 28) & 0xFu) * s + b;
}

// Unpack 4 x 8-bit unsigned codes from 1 uint32 (MLX affine little-endian).
inline void unpack_q8_u32(uint word, float s, float b, thread float out[4]) {
    out[0] = float( word        & 0xFFu) * s + b;
    out[1] = float((word >>  8) & 0xFFu) * s + b;
    out[2] = float((word >> 16) & 0xFFu) * s + b;
    out[3] = float((word >> 24) & 0xFFu) * s + b;
}

// Unpack 16 x 6-bit unsigned codes from 3 uint32s (96 bits = 16 * 6, MLX affine).
inline void unpack_q6_u32x3(uint w0, uint w1, uint w2, float s, float b, thread float out[16]) {
    out[ 0] = float(  w0         & 0x3Fu) * s + b;
    out[ 1] = float( (w0 >>  6)  & 0x3Fu) * s + b;
    out[ 2] = float( (w0 >> 12)  & 0x3Fu) * s + b;
    out[ 3] = float( (w0 >> 18)  & 0x3Fu) * s + b;
    out[ 4] = float( (w0 >> 24)  & 0x3Fu) * s + b;
    out[ 5] = float(((w0 >> 30) | (w1 << 2)) & 0x3Fu) * s + b;
    out[ 6] = float( (w1 >>  4)  & 0x3Fu) * s + b;
    out[ 7] = float( (w1 >> 10)  & 0x3Fu) * s + b;
    out[ 8] = float( (w1 >> 16)  & 0x3Fu) * s + b;
    out[ 9] = float( (w1 >> 22)  & 0x3Fu) * s + b;
    out[10] = float(((w1 >> 28) | (w2 << 4)) & 0x3Fu) * s + b;
    out[11] = float( (w2 >>  2)  & 0x3Fu) * s + b;
    out[12] = float( (w2 >>  8)  & 0x3Fu) * s + b;
    out[13] = float( (w2 >> 14)  & 0x3Fu) * s + b;
    out[14] = float( (w2 >> 20)  & 0x3Fu) * s + b;
    out[15] = float( (w2 >> 26)  & 0x3Fu) * s + b;
}

// Compute dot product of 8 x 4-bit weights with 8 float activations without materializing array.
inline float dot_q4_u32(uint word, float s, float b,
                        float x0, float x1, float x2, float x3,
                        float x4, float x5, float x6, float x7) {
    float sum_qx =
        float( word        & 0xFu) * x0 +
        float((word >>  4) & 0xFu) * x1 +
        float((word >>  8) & 0xFu) * x2 +
        float((word >> 12) & 0xFu) * x3 +
        float((word >> 16) & 0xFu) * x4 +
        float((word >> 20) & 0xFu) * x5 +
        float((word >> 24) & 0xFu) * x6 +
        float((word >> 28) & 0xFu) * x7;
    float sum_x = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    return fma(sum_qx, s, sum_x * b);
}

inline float dot_q8_u32(uint word, float s, float b,
                        float x0, float x1, float x2, float x3) {
    float sum_qx =
        float( word        & 0xFFu) * x0 +
        float((word >>  8) & 0xFFu) * x1 +
        float((word >> 16) & 0xFFu) * x2 +
        float((word >> 24) & 0xFFu) * x3;
    float sum_x = (x0 + x1) + (x2 + x3);
    return fma(sum_qx, s, sum_x * b);
}
