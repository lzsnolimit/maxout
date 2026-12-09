// Number formats of the official checkpoint. Host and device code use the same functions.
// Sources of the rules: docs/ARCHITECTURE.md section "Stored formats".
#pragma once
#include <cstdint>
#include <cstring>

#include "core/hd.hpp"

namespace mx {

MX_HD inline float bits_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
MX_HD inline uint32_t f32_to_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

// BF16 is the upper half of an IEEE FP32.
MX_HD inline float bf16_to_f32(uint16_t h) { return bits_to_f32(static_cast<uint32_t>(h) << 16); }

// FP32 to BF16, round to nearest, ties to even. A value above the BF16 range becomes infinity.
MX_HD inline uint16_t f32_to_bf16(float f) {
    uint32_t u = f32_to_bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);  // NaN stays NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// True when the FP32 value has an exact BF16 form.
MX_HD inline bool f32_is_bf16_exact(float f) { return (f32_to_bits(f) & 0xffffu) == 0u; }

// E2M1 (4 bits): bit 3 sign, bits 2..1 exponent, bit 0 mantissa. Values 0, 0.5, 1, 1.5, 2, 3, 4, 6.
MX_HD inline float e2m1_to_f32(uint32_t nibble) {
    const uint32_t code = nibble & 7u;
    const uint32_t e = code >> 1, m = code & 1u;
    float v;
    if (e == 0) v = 0.5f * static_cast<float>(m);
    else if (e == 1) v = 1.0f + 0.5f * static_cast<float>(m);
    else if (e == 2) v = 2.0f + static_cast<float>(m);
    else v = 4.0f + 2.0f * static_cast<float>(m);
    return (nibble & 8u) ? -v : v;
}

// E4M3 (float8_e4m3fn): 1 sign, 4 exponent (bias 7), 3 mantissa. No infinity. 0x7f and 0xff are NaN.
MX_HD inline float e4m3_to_f32(uint32_t code) {
    const uint32_t s = (code >> 7) & 1u, e = (code >> 3) & 15u, m = code & 7u;
    uint32_t bits;
    if (e == 15u && m == 7u) {
        bits = 0x7fc00000u;
    } else if (e == 0u) {
        // subnormal: m * 2^-9. m < 8, so the FP32 conversion is exact.
        float v = static_cast<float>(m) * (1.0f / 512.0f);
        bits = f32_to_bits(v);
    } else {
        bits = ((e - 7u + 127u) << 23) | (m << 20);
    }
    return bits_to_f32(bits | (s << 31));
}

// UE8M0: the value 2^(code - 127). Code 255 is NaN. Code 0 is 2^-127 (an FP32 subnormal).
MX_HD inline float e8m0_to_f32(uint32_t code) {
    if (code == 255u) return bits_to_f32(0x7fc00000u);
    if (code == 0u) return bits_to_f32(0x00400000u);
    return bits_to_f32(code << 23);
}

// One NVFP4 byte holds two values. The low nibble is the value with the lower index.
MX_HD inline uint32_t nvfp4_nibble(uint8_t byte, uint32_t index_in_pair) {
    return (static_cast<uint32_t>(byte) >> (4u * (index_in_pair & 1u))) & 15u;
}

// NVFP4 weight without the outer scale: E2M1 value times the E4M3 scale of its block of 16.
// The product has at most 6 significant bits, so it is exact in FP32 and in BF16.
MX_HD inline float nvfp4_inner(uint8_t byte, uint32_t index_in_pair, uint8_t block_scale) {
    return e2m1_to_f32(nvfp4_nibble(byte, index_in_pair)) * e4m3_to_f32(block_scale);
}

// MXFP8 weight: E4M3 value times a power of two. Exact in FP32. Exact in BF16 when the result is a BF16 normal.
MX_HD inline float mxfp8_value(uint8_t value, uint8_t block_scale) {
    return e4m3_to_f32(value) * e8m0_to_f32(block_scale);
}

}  // namespace mx
