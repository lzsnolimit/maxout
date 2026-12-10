// Native path of the expert GEMMs (node X1): activation quantisation to the formats of the checkpoint (NVFP4 and
// MXFP8), the tile plan of the native kernels and the floor arithmetic. Host and device code use the same
// functions. Numeric definition and its differences from the generic engine: docs/NATIVE_PATH.md.
// The native path CHANGES the output against the BF16 path. Its switch (MX_NATIVE) is off by default.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "core/hd.hpp"
#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"

namespace mxn {

inline constexpr float kFp32Max = 3.4028234663852886e38f;
inline constexpr float kNvEncoder = 1536.0f;            // the row scale of NVFP4 activations is amax / 1536
inline constexpr float kNvInvEncoder = 1.0f / 1536.0f;
inline constexpr float kE4m3Max = 448.0f;

MX_HD inline float absf(float x) { return mx::bits_to_f32(mx::f32_to_bits(x) & 0x7fffffffu); }
MX_HD inline float minf(float a, float b) { return a < b ? a : b; }
MX_HD inline float maxf(float a, float b) { return a > b ? a : b; }

// E2M1 code (bit 3 = sign) of an FP32 value: round to nearest, ties to the even code, saturation at 6.
// The thresholds are those of the software path of the generic engine (ops/nvfp4.py, _e2m1).
MX_HD inline uint32_t e2m1_code(float x) {
    const float a = absf(x);
    const uint32_t c = a <= 0.25f ? 0u : (a < 0.75f ? 1u : (a <= 1.25f ? 2u : (a < 1.75f ? 3u : (a <= 2.5f ? 4u : (a < 3.5f ? 5u : (a <= 5.0f ? 6u : 7u))))));
    return c | ((mx::f32_to_bits(x) >> 31) << 3);
}

// E4M3 code of an FP32 value: round to nearest, ties to even, saturation at 448 (code 0x7e). NaN gives 0x7f.
MX_HD inline uint32_t f32_to_e4m3(float v) {
    const uint32_t bits = mx::f32_to_bits(v), sign = (bits >> 31) << 7;
    const uint32_t ab = bits & 0x7fffffffu;
    if (ab > 0x7f800000u) return 0x7fu | sign;
    const float a = mx::bits_to_f32(ab);
    if (a >= kE4m3Max) return 0x7eu | sign;
    if (a < 0.015625f) {
        // Below the least normal value 2^-6: steps of 2^-9. The product with 512 is exact.
        const float q = a * 512.0f;
        uint32_t m = static_cast<uint32_t>(q);
        const float frac = q - static_cast<float>(m);
        if (frac > 0.5f || (frac == 0.5f && (m & 1u))) ++m;
        return m | sign;   // m = 8 is the code of 2^-6
    }
    int32_t e = static_cast<int32_t>(ab >> 23) - 127;
    uint32_t m = (ab >> 20) & 7u;
    const uint32_t rem = ab & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) ++m;
    if (m == 8u) {
        m = 0u;
        ++e;
    }
    uint32_t code = (static_cast<uint32_t>(e + 7) << 3) | m;
    if (code > 0x7eu) code = 0x7eu;
    return code | sign;
}

// Row values of the NVFP4 activation quantisation ("four over six" rule of the generic engine).
struct NvRow {
    float encoder, decoder, outer;
};
MX_HD inline NvRow nv_row(float amax) {
    NvRow r;
    r.encoder = minf(kNvEncoder / amax, kFp32Max);
    r.decoder = 1.0f / r.encoder;
    r.outer = amax * kNvInvEncoder;
    return r;
}

// One candidate of a block of 16 values: the 8 packed bytes (value 2 j in the low nibble of byte j) and the sum of
// the absolute errors |(value * scale) * outer - x|, added in pairs (a tree over neighbours).
MX_HD inline float nv_candidate(const float* x, float inverse, float scale, float outer, uint8_t* bytes) {
    float err[16];
    for (int j = 0; j < 8; ++j) bytes[j] = 0;
    for (int j = 0; j < 16; ++j) {
        const uint32_t c = e2m1_code(x[j] * inverse);
        const float v = mx::e2m1_to_f32(c);
        err[j] = absf((v * scale) * outer - x[j]);
        bytes[j >> 1] = static_cast<uint8_t>(bytes[j >> 1] | (c << (4 * (j & 1))));
    }
    for (int w = 8; w >= 1; w >>= 1)
        for (int i = 0; i < w; ++i) err[i] = err[2 * i] + err[2 * i + 1];
    return err[0];
}

// Quantises one block of 16 FP32 values (the FP32 values of BF16 activations). Two block scales are tried: the
// block maximum mapped to 6 and to 4; the one with the smaller error sum is kept (6 on a tie). Returns the E4M3
// code of the block scale; bytes: the 8 packed bytes.
MX_HD inline uint32_t nv_quant_block(const float* x, const NvRow& r, uint8_t* bytes) {
    float bmax = 0.0f;
    for (int j = 0; j < 16; ++j) bmax = maxf(bmax, absf(x[j]));
    const uint32_t c6 = f32_to_e4m3(minf(bmax * (r.encoder * (1.0f / 6.0f)), kE4m3Max));
    const uint32_t c4 = f32_to_e4m3(minf(bmax * (r.encoder * 0.25f), kE4m3Max));
    const float s6 = mx::e4m3_to_f32(c6), s4 = mx::e4m3_to_f32(c4);
    const float i6 = minf(1.0f / (s6 * r.decoder), kFp32Max), i4 = minf(1.0f / (s4 * r.decoder), kFp32Max);
    uint8_t b6[8], b4[8];
    const float e6 = nv_candidate(x, i6, s6, r.outer, b6);
    const float e4 = nv_candidate(x, i4, s4, r.outer, b4);
    const bool four = e4 < e6;
    for (int j = 0; j < 8; ++j) bytes[j] = four ? b4[j] : b6[j];
    return four ? c4 : c6;
}

// The value that the native instruction uses for value j of a quantised block (without the row scale amax / 1536).
MX_HD inline float nv_block_value(const uint8_t* bytes, uint32_t scale_code, int j) {
    return mx::nvfp4_inner(bytes[j >> 1], static_cast<uint32_t>(j & 1), static_cast<uint8_t>(scale_code));
}

// MXFP8 activation quantisation of one block of 32 FP32 values: a power-of-two scale (the least power of two that
// is not below amax / 448), E4M3 values. out: the 32 quantised values as FP32 (E4M3 value times the scale; each is
// exact in BF16 when it is a BF16 normal). Returns the scale exponent byte.
MX_HD inline uint32_t mx_quant_block(const float* x, float* out) {
    float amax = 0.0f;
    bool nan = false;
    for (int j = 0; j < 32; ++j) {
        amax = maxf(amax, absf(x[j]));
        nan = nan || x[j] != x[j];
    }
    const float raw = amax * (1.0f / kE4m3Max);
    uint32_t exponent = ((mx::f32_to_bits(raw) + 0x007fffffu) & 0x7f800000u) >> 23;
    const float tiny = mx::bits_to_f32(0x00400000u);        // 2^-127
    if (raw <= tiny) exponent = 0u;
    else if (exponent > 254u) exponent = 254u;
    if (nan) exponent = 255u;
    float scale = maxf(mx::bits_to_f32(exponent << 23), tiny);
    float inverse = exponent == 0u ? mx::bits_to_f32(0x7e800000u) /* 2^127 */ : 1.0f / scale;
    if (exponent == 255u) inverse = 0.0f;
    for (int j = 0; j < 32; ++j) {
        float v = x[j] * inverse;
        v = minf(maxf(v, -kE4m3Max), kE4m3Max);
        const uint32_t code = (exponent == 255u || x[j] != x[j]) ? 0x7fu : f32_to_e4m3(v);
        out[j] = mx::e4m3_to_f32(code) * scale;
    }
    return exponent;
}

// Host model of one instruction mma ... kind::mxf4nvf4 ... scale_vec::4X.m16n8k64 on the registers of the 32
// lanes (operand map: kernels/native_nvfp4.cuh). c: [32][4], read and written. The sum of one output value is
// made in FP64 and added to c in FP32: the card can round in another way, so compare with a tolerance.
// tid_a0, tid_a1, tid_b: the lane of each group of 4 that gives the scale register (rows g, rows g + 8, columns).
inline void nvf4_mma_model(const uint32_t (*a)[4], const uint32_t (*b)[2], const uint32_t* sfa, const uint32_t* sfb, float (*c)[4], int tid_a0 = 0,
                           int tid_a1 = 1, int tid_b = 0) {
    float d[32][4];
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 8; ++j) {
            const int g = i % 8;
            double acc = 0.0;
            for (int k = 0; k < 64; ++k) {
                const int tid = (k % 32) / 8, q = k / 16, sh = 4 * (k % 8);
                const uint32_t na = (a[4 * g + tid][(i < 8 ? 0 : 1) + (k < 32 ? 0 : 2)] >> sh) & 15u;
                const uint32_t nb = (b[4 * j + tid][k < 32 ? 0 : 1] >> sh) & 15u;
                const uint32_t ca = (sfa[4 * g + (i < 8 ? tid_a0 : tid_a1)] >> (8 * q)) & 0xffu;
                const uint32_t cb = (sfb[4 * j + tid_b] >> (8 * q)) & 0xffu;
                acc += static_cast<double>(mx::e2m1_to_f32(na) * mx::e4m3_to_f32(ca)) * static_cast<double>(mx::e2m1_to_f32(nb) * mx::e4m3_to_f32(cb));
            }
            const int lc = 4 * g + j / 2, slot = (i < 8 ? 0 : 2) + (j & 1);
            d[lc][slot] = static_cast<float>(static_cast<double>(c[lc][slot]) + acc);
        }
    }
    for (int l = 0; l < 32; ++l)
        for (int x = 0; x < 4; ++x) c[l][x] = d[l][x];
}

// Row tiles of the native kernel: up to max_rows rows of one expert in one tile. GemmTile::slot is the EXPERT ID,
// scale is the outer scale of the expert (amax / denominator). Returns the number of experts with rows.
inline int make_native_tiles(const std::vector<int32_t>& offs, const float* scale, int max_rows, std::vector<mx::GemmTile>& out) {
    if (max_rows < 16 || max_rows % 16 != 0) throw std::invalid_argument("make_native_tiles: max_rows");
    out.clear();
    int used = 0;
    for (size_t e = 0; e + 1 < offs.size(); ++e) {
        const int32_t first = offs[e], n = offs[e + 1] - first;
        if (n < 0) throw std::invalid_argument("make_native_tiles: offsets are not ascending");
        if (n == 0) continue;
        ++used;
        for (int32_t r = 0; r < n; r += max_rows)
            out.push_back({static_cast<int32_t>(e), first + r, std::min<int32_t>(max_rows, n - r), scale ? scale[e] : 1.0f});
    }
    return used;
}

// Variants of the native NVFP4 kernels (kernels/native_nvfp4.cuh): warps of a CTA, column tiles (8 columns) of a
// warp, row tiles (16 rows) of a warp. staged = 0: k_nvn, each lane loads its operand words from device memory
// (u: K steps of 64 values whose loads come before their instructions). staged = 1: k_nvs, a load instruction of
// a warp reads a full line of 128 stored bytes of each of 4 weight rows into shared memory (u is not used).
// staged = 2: k_nvp, the packed activations of the row tiles are in the shared memory of the CTA (prefill).
// staged = 3: k_nvsp, as k_nvs for K % 256 == 128 and an even N (full lines of row pairs; the down GEMM).
struct NvnVariant {
    const char* name;
    int wc, ct, mt, u, staged;
};
inline constexpr NvnVariant kNvn[] = {
    {"x4c4m1u2", 4, 4, 1, 2, 0},   // 0
    {"x8c2m1u2", 8, 2, 1, 2, 0},   // 1
    {"x4c2m1u3", 4, 2, 1, 3, 0},   // 2
    {"x8c4m1u1", 8, 4, 1, 1, 0},   // 3
    {"x4c2m2u2", 4, 2, 2, 2, 0},   // 4
    {"x4c2m4u1", 4, 2, 4, 1, 0},   // 5
    {"x8c2m4u1", 8, 2, 4, 1, 0},   // 6
    {"x4c4m2u1", 4, 4, 2, 1, 0},   // 7
    {"x4c1m8u1", 4, 1, 8, 1, 0},   // 8
    {"x8c1m4u2", 8, 1, 4, 2, 0},   // 9
    {"s8c2m1", 8, 2, 1, 0, 1},     // 10
    {"s4c4m1", 4, 4, 1, 0, 1},     // 11
    {"s8c2m4", 8, 2, 4, 0, 1},     // 12
    {"s4c2m4", 4, 2, 4, 0, 1},     // 13
    {"s8c1m4", 8, 1, 4, 0, 1},     // 14
    {"s4c2m8", 4, 2, 8, 0, 1},     // 15
    {"s8c2m2", 8, 2, 2, 0, 1},     // 16
    {"s4c4m4", 4, 4, 4, 0, 1},     // 17
    {"p8c2m4", 8, 2, 4, 0, 2},     // 18
    {"p8c2m2", 8, 2, 2, 0, 2},     // 19
    {"p4c4m4", 4, 4, 4, 0, 2},     // 20
    {"p8c4m4", 8, 4, 4, 0, 2},     // 21
    {"p8c2m8", 8, 2, 8, 0, 2},     // 22
    {"p4c2m4", 4, 2, 4, 0, 2},     // 23
    {"p8c4m2", 8, 4, 2, 0, 2},     // 24
    {"q8c2m1", 8, 2, 1, 0, 3},     // 25
    {"q8c2m2", 8, 2, 2, 0, 3},     // 26
    {"q8c2m4", 8, 2, 4, 0, 3},     // 27
    {"q4c4m1", 4, 4, 1, 0, 3},     // 28
};
// True when variant v can run a GEMM with N columns and K values for each row.
inline constexpr bool nvn_shape_ok(int v, int64_t N, int64_t K);
inline constexpr int kNvnCount = static_cast<int>(sizeof(kNvn) / sizeof(kNvn[0]));
inline constexpr bool nvn_shape_ok(int v, int64_t N, int64_t K) {
    if (v < 0 || v >= kNvnCount || K < 64 || K % 64 != 0 || K > 2304 || N < 1) return false;
    if (kNvn[v].staged == 3) return K % 256 == 128 && N % 2 == 0;
    return true;
}
// Rule (card batches; docs/idea-log-X1.md). Class of a call: 0 = few rows for each expert (decode rounds), down
// (K = 1152); 1 = few rows, gate/up (K = 2304: the weight rows are whole lines of 128 bytes); 2 = many rows for
// each expert (prefill), down; 3 = many rows, gate/up. kNvnRule: the variant of each class.
inline constexpr int kNvnClasses = 4;
// Measured (batch b5, 2 repeats, us of one GEMM with its quantisation, BF16 `hf` kernel -> this variant):
// class 0: 77.4 -> 81.6 (16 rows), 131.7 -> 125.4 (128 rows); class 1: 170.2 -> 150.8, 292.1 -> 237.3;
// class 2 (2,048 rows): 542.5 -> 434.9; class 3: 1,035.5 -> 642.4.
inline constexpr int kNvnRule[kNvnClasses] = {5, 16, 5, 24};
inline constexpr int kNvnFallback = 5;   // runs each shape
inline constexpr int nvn_class(int64_t rows, int64_t experts_used, int64_t K) {
    return (experts_used > 0 && rows > 24 * experts_used ? 2 : 0) + (K == 2304 ? 1 : 0);
}
inline constexpr int nvn_rule(int64_t rows, int64_t experts_used, int64_t K) { return kNvnRule[nvn_class(rows, experts_used, K)]; }
// Reads "a,b,c,d" (variants of the 4 classes) into rule. Returns false and leaves rule as it is when the text is
// not 4 variants of kNvn.
inline bool parse_nvn_rule(const char* text, int* rule) {
    int v[kNvnClasses] = {}, n = 0;
    bool digit = false;
    for (const char* c = text; text; ++c) {
        if (*c >= '0' && *c <= '9') {
            if (n >= kNvnClasses) return false;
            v[n] = v[n] * 10 + (*c - '0');
            if (v[n] >= kNvnCount) return false;
            digit = true;
        } else if ((*c == ',' || *c == 0) && digit) {
            ++n;
            digit = false;
            if (*c == 0) break;
        } else {
            return false;
        }
    }
    if (n != kNvnClasses) return false;
    for (int i = 0; i < kNvnClasses; ++i) rule[i] = v[i];
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Floor arithmetic of one layer application (gate/up and down GEMM of the experts with rows), microseconds.
inline constexpr double kPeakRead = 1536.0e9;      // device memory read, bytes/s [M, hardware README]
inline constexpr double kPeakBf16 = 467.6e12;      // BF16 tensor core, FLOP/s [M]
inline constexpr double kPeakFp8 = 935.2e12;       // FP8 tensor core [M]
inline constexpr double kPeakFp4 = 1870.0e12;      // FP4 block-scaled tensor core [M]
struct NativeBound {
    double weight_bytes, act_bytes_bf16, act_bytes_native, flops;
    double bytes_us, bf16_compute_us, native_compute_us;
    double bf16_floor_us, native_floor_us;   // the larger of bytes and compute (full overlap)
};
// rows: token rows of the application (each has 8 expert rows). experts: experts with rows.
inline constexpr NativeBound native_bound(int64_t rows, int64_t experts, bool mxfp8) {
    const int64_t D = 2304, J = 1152, R = rows * 8;
    const double wvals = static_cast<double>(2 * J * D + D * J);
    NativeBound b{};
    b.weight_bytes = static_cast<double>(experts) * wvals * (mxfp8 ? 8.25 : 4.5) / 8.0;
    b.act_bytes_bf16 = static_cast<double>(rows * D * 2 + R * J * 2);
    // Native: the BF16 rows are read one time for the quantisation, the packed rows and their scales are written
    // and read again by the GEMM.
    const double packed = mxfp8 ? static_cast<double>(rows * D + R * J) * (1.0 + 1.0 / 32.0) : static_cast<double>(rows * D + R * J) * (0.5 + 1.0 / 16.0);
    b.act_bytes_native = b.act_bytes_bf16 + 2.0 * packed;
    b.flops = 2.0 * static_cast<double>(R) * wvals;
    b.bytes_us = b.weight_bytes / kPeakRead * 1e6;
    b.bf16_compute_us = b.flops / kPeakBf16 * 1e6;
    b.native_compute_us = b.flops / (mxfp8 ? kPeakFp8 : kPeakFp4) * 1e6;
    b.bf16_floor_us = b.bytes_us > b.bf16_compute_us ? b.bytes_us : b.bf16_compute_us;
    b.native_floor_us = b.bytes_us > b.native_compute_us ? b.bytes_us : b.native_compute_us;
    return b;
}

// ---------------------------------------------------------------------------------------------------------------
// Distance of two BF16 arrays (unit deviation of the native path against the BF16 path).
struct Deviation {
    double rel_l2 = 0;        // sqrt(sum (got - ref)^2 / sum ref^2)
    double changed = 0;       // share of the values whose BF16 bits differ
    double max_abs = 0;       // largest |got - ref|
    double max_in_rms = 0;    // the same in units of the RMS of ref
};
inline Deviation deviation(const uint16_t* ref, const uint16_t* got, size_t n) {
    double num = 0, den = 0, mabs = 0;
    size_t ch = 0;
    for (size_t i = 0; i < n; ++i) {
        const double r = mx::bf16_to_f32(ref[i]), g = mx::bf16_to_f32(got[i]), d = g > r ? g - r : r - g;
        num += d * d;
        den += r * r;
        mabs = d > mabs ? d : mabs;
        ch += ref[i] != got[i] ? 1 : 0;
    }
    Deviation o;
    if (n == 0) return o;
    double rms = den / static_cast<double>(n), lo = 0, hi = rms > 1 ? rms : 1;
    for (int i = 0; i < 200; ++i) {   // square root without <cmath> (this header is also device code)
        const double mid = 0.5 * (lo + hi);
        (mid * mid > rms ? hi : lo) = mid;
    }
    rms = lo;
    double q = den > 0 ? num / den : 0, l2 = 0, h2 = q > 1 ? q : 1;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (l2 + h2);
        (mid * mid > q ? h2 : l2) = mid;
    }
    o.rel_l2 = l2;
    o.changed = static_cast<double>(ch) / static_cast<double>(n);
    o.max_abs = mabs;
    o.max_in_rms = rms > 0 ? mabs / rms : 0;
    return o;
}
// The sum of the 8 expert rows of each token (the statements of the kernel k_combine): out [T][D] BF16.
inline void combine_host(const uint16_t* down, const int32_t* src2dst, int T, int D, std::vector<uint16_t>& out) {
    out.resize(static_cast<size_t>(T) * D);
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int s = 0; s < 8; ++s) acc += mx::bf16_to_f32(down[static_cast<size_t>(src2dst[t * 8 + s]) * D + d]);
            out[static_cast<size_t>(t) * D + d] = mx::f32_to_bf16(acc);
        }
}

}  // namespace mxn
