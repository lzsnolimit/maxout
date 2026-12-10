// Host tests of the stored number formats (src/core/numeric.hpp).
#include <cfloat>
#include <cmath>

#include "core/numeric.hpp"
#include "mini_test.hpp"

using namespace mx;

int main(int, char**) {
    // BF16: every non-NaN code survives a round trip.
    for (uint32_t h = 0; h < 65536; ++h) {
        const float f = bf16_to_f32(static_cast<uint16_t>(h));
        if (f != f) continue;
        CHECK(f32_to_bf16(f) == h);
        CHECK(f32_is_bf16_exact(f));
    }
    // BF16 rounding: nearest, ties to even. One unit of BF16 at 1.0 is 2^-7.
    const float ulp = std::ldexp(1.0f, -7);
    CHECK(bf16_to_f32(f32_to_bf16(1.0f + 0.5f * ulp)) == 1.0f);                    // tie, even is below
    CHECK(bf16_to_f32(f32_to_bf16(1.0f + 1.5f * ulp)) == 1.0f + 2.0f * ulp);        // tie, even is above
    CHECK(bf16_to_f32(f32_to_bf16(1.0f + 0.5f * ulp + std::ldexp(1.0f, -20))) == 1.0f + ulp);
    CHECK(bf16_to_f32(f32_to_bf16(1.0f + 0.5f * ulp - std::ldexp(1.0f, -20))) == 1.0f);
    CHECK(bf16_to_f32(f32_to_bf16(-(1.0f + 1.5f * ulp))) == -(1.0f + 2.0f * ulp));
    CHECK(f32_to_bf16(FLT_MAX) == 0x7f80);                                           // above the range: infinity
    CHECK(f32_to_bf16(0.0f) == 0 && f32_to_bf16(-0.0f) == 0x8000);
    const float nan_out = bf16_to_f32(f32_to_bf16(std::nanf("")));
    CHECK(nan_out != nan_out);
    CHECK(!f32_is_bf16_exact(1.0f + std::ldexp(1.0f, -10)));

    // E2M1: the 8 magnitudes and the sign bit.
    const float mags[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (uint32_t n = 0; n < 16; ++n) {
        const float want = (n & 8u) ? -mags[n & 7u] : mags[n & 7u];
        CHECK(e2m1_to_f32(n) == want);
    }
    CHECK(std::signbit(e2m1_to_f32(8)));   // negative zero keeps its sign

    // E4M3: against the definition with ldexp, and known codes.
    for (uint32_t c = 0; c < 256; ++c) {
        const uint32_t s = c >> 7, e = (c >> 3) & 15u, m = c & 7u;
        const float got = e4m3_to_f32(c);
        if (e == 15u && m == 7u) {
            CHECK(got != got);
            continue;
        }
        double want = e == 0 ? std::ldexp(static_cast<double>(m), -9) : std::ldexp(1.0 + m / 8.0, static_cast<int>(e) - 7);
        if (s) want = -want;
        CHECK(static_cast<double>(got) == want);
    }
    CHECK(e4m3_to_f32(0x38) == 1.0f);
    CHECK(e4m3_to_f32(0x7e) == 448.0f);
    CHECK(e4m3_to_f32(0x01) == std::ldexp(1.0f, -9));
    CHECK(e4m3_to_f32(0x08) == std::ldexp(1.0f, -6));
    CHECK(e4m3_to_f32(0xb8) == -1.0f);
    for (uint32_t c = 1; c < 0x7f; ++c) CHECK(e4m3_to_f32(c) > e4m3_to_f32(c - 1));   // positive codes are ordered

    // UE8M0.
    CHECK(e8m0_to_f32(127) == 1.0f);
    CHECK(e8m0_to_f32(128) == 2.0f);
    CHECK(e8m0_to_f32(126) == 0.5f);
    CHECK(e8m0_to_f32(254) == std::ldexp(1.0f, 127));
    CHECK(e8m0_to_f32(0) == std::ldexp(1.0f, -127));
    CHECK(e8m0_to_f32(1) == std::ldexp(1.0f, -126));
    const float e255 = e8m0_to_f32(255);
    CHECK(e255 != e255);

    // NVFP4: the low nibble is the first value of the pair.
    CHECK(nvfp4_nibble(0x21, 0) == 1u && nvfp4_nibble(0x21, 1) == 2u);
    CHECK(nvfp4_inner(0x21, 0, 0x38) == 0.5f && nvfp4_inner(0x21, 1, 0x38) == 1.0f);
    CHECK(nvfp4_inner(0xf7, 0, 0x40) == 12.0f && nvfp4_inner(0xf7, 1, 0x40) == -12.0f);   // 6 * 2 and -6 * 2
    // NVFP4 inner value: exact in FP32 and in BF16 for each byte and each finite positive scale code.
    for (uint32_t sc = 0; sc < 0x7f; ++sc)
        for (uint32_t b = 0; b < 256; ++b)
            for (uint32_t i = 0; i < 2; ++i) {
                const float v = nvfp4_inner(static_cast<uint8_t>(b), i, static_cast<uint8_t>(sc));
                const double want = static_cast<double>(e2m1_to_f32((b >> (4 * i)) & 15u)) * static_cast<double>(e4m3_to_f32(sc));
                CHECK(static_cast<double>(v) == want);
                CHECK(f32_is_bf16_exact(v));
            }

    // MXFP8: exact in FP32 and in BF16 when the result is a normal BF16 number (scale codes 40..210 keep it normal).
    CHECK(mxfp8_value(0x38, 127) == 1.0f);
    CHECK(mxfp8_value(0x7e, 120) == 448.0f / 128.0f);
    for (uint32_t sc = 40; sc <= 210; ++sc)
        for (uint32_t c = 0; c < 256; ++c) {
            if ((c & 0x7f) == 0x7f) continue;
            const float v = mxfp8_value(static_cast<uint8_t>(c), static_cast<uint8_t>(sc));
            const double want = std::ldexp(static_cast<double>(e4m3_to_f32(c)), static_cast<int>(sc) - 127);
            CHECK(static_cast<double>(v) == want);
            CHECK(f32_is_bf16_exact(v));
        }
    return test_result("test_numeric");
}
