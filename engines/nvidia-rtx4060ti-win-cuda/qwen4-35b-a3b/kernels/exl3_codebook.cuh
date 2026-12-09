#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace qwen4 {
namespace exl3 {

// =============================================================================
// EXL3 mul1 Codebook + Trellis Bitstream Decoders (Ada sm_89)
// =============================================================================
// Bit-exact with ExLlamaV3 `mul1` (codebook 2):
//   prod = (uint32_t)state * 0x83DCD12Du
//   sum  = __dp4a(prod, 0x01010101u, 0x6400u)   // exact fp16 bit pattern for (1024 + byte_sum)
//   val  = __hfma(half_from_bits(sum), 0x1eee, 0xc931)
__device__ __forceinline__ half decode_mul1_1(uint32_t s) {
    uint32_t prod = (s & 0xffffu) * 0x83DCD12Du;
    uint32_t sum = __dp4a(prod, 0x01010101u, 0x6400u);
    const half k_inv = __ushort_as_half(0x1eeeu);
    const half k_bias = __ushort_as_half(0xc931u);
    return __hfma(__ushort_as_half(static_cast<uint16_t>(sum)), k_inv, k_bias);
}

__device__ __forceinline__ half2 decode_mul1_2(uint32_t s0, uint32_t s1) {
    uint32_t p0 = (s0 & 0xffffu) * 0x83DCD12Du;
    uint32_t p1 = (s1 & 0xffffu) * 0x83DCD12Du;
    uint32_t sum0 = __dp4a(p0, 0x01010101u, 0x6400u);
    uint32_t sum1 = __dp4a(p1, 0x01010101u, 0x6400u);
    uint32_t packed = __byte_perm(sum0, sum1, 0x5410u);
    half2 h01 = *reinterpret_cast<const half2*>(&packed);
    const uint32_t inv_u = 0x1eee1eeeu;
    const uint32_t bias_u = 0xc931c931u;
    const half2 k_inv = *reinterpret_cast<const half2*>(&inv_u);
    const half2 k_bias = *reinterpret_cast<const half2*>(&bias_u);
    return __hfma2(h01, k_inv, k_bias);
}

// =============================================================================
// Tensor-Core 16x16 Tile Permutation
// =============================================================================
// Maps ring index i in [0, 256) to (row, col) in a 16x16 weight tile:
//   lane t = i >> 3 (0..31), elem j = i & 7 (0..7)
//   row = (t & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0)
//   col = (t >> 2) + ((j & 4) ? 8 : 0)
__device__ __forceinline__ void tile_ring_to_rc(int i, int& row, int& col) {
    const int t = i >> 3;
    const int j = i & 7;
    row = ((t & 3) << 1) + (j & 1) + ((j & 2) ? 8 : 0);
    col = (t >> 2) + ((j & 4) ? 8 : 0);
}

__device__ __forceinline__ uint32_t fshift64(uint32_t lo_word, uint32_t hi_word, int shift) {
    uint64_t merged = (static_cast<uint64_t>(hi_word) << 32) | static_cast<uint64_t>(lo_word);
    return static_cast<uint32_t>(merged >> shift);
}

template <int WORDS>
__device__ __forceinline__ int wrap_word(int i) {
    return (i >= WORDS) ? (i - WORDS) : ((i < 0) ? (i + WORDS) : i);
}

// Decode 8 consecutive ring elements (lane t owns ring indices [8*t, 8*t + 7])
// into 4 half2 values for integer bitrates K in {2, 4, 6}.
template <int K>
__device__ __forceinline__ void dq8_int_mul1(const uint32_t* tile_u32, int lane, half2 out[4]) {
    constexpr int WORDS = K * 8;  // 256 * K / 32
    const int t_offset = lane * 8;
    if constexpr (K == 2) {
        // 8 windows span 16 + 7*2 = 30 bits -> fits in 2 uint32 words!
        const int b1 = (t_offset + 257) * 2;
        const int b0 = b1 - 16;
        const int b2 = b1 + 14;
        const int i0 = b0 >> 5;
        const int i2 = (b2 - 1) >> 5;
        const int s2 = (-b2) & 31;
        uint32_t a = tile_u32[wrap_word<WORDS>(i0)];
        uint32_t b = tile_u32[wrap_word<WORDS>(i2)];
        uint32_t w7 = __funnelshift_r(b, a, s2);
        uint32_t w6 = w7 >> 2;
        uint32_t w5 = w6 >> 2;
        uint32_t w4 = w5 >> 2;
        uint32_t w3 = fshift64(b, a, s2 + 8);
        uint32_t w2 = w3 >> 2;
        uint32_t w1 = w2 >> 2;
        uint32_t w0 = w1 >> 2;
        out[0] = decode_mul1_2(w0, w1);
        out[1] = decode_mul1_2(w2, w3);
        out[2] = decode_mul1_2(w4, w5);
        out[3] = decode_mul1_2(w6, w7);
    } else if constexpr (K == 4) {
        // 2 groups of 4 windows (each spans 16 + 3*4 = 28 bits <= 32 bits)
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int b0 = (t_offset + g * 4 + 257) * 4 - 16;
            const int b2 = b0 + 28;
            const int i0 = b0 >> 5;
            const int i2 = (b2 - 1) >> 5;
            const int s2 = (-b2) & 31;
            uint32_t a = tile_u32[wrap_word<WORDS>(i0)];
            uint32_t b = tile_u32[wrap_word<WORDS>(i2)];
            uint32_t w3 = __funnelshift_r(b, a, s2);
            uint32_t w2 = w3 >> 4;
            uint32_t w1 = w2 >> 4;
            uint32_t w0 = w1 >> 4;
            out[g * 2 + 0] = decode_mul1_2(w0, w1);
            out[g * 2 + 1] = decode_mul1_2(w2, w3);
        }
    } else if constexpr (K == 6) {
        // 4 pairs of 2 windows (each spans 16 + 6 = 22 bits <= 32 bits)
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int b0 = (t_offset + g * 2 + 257) * 6 - 16;
            const int b2 = b0 + 22;
            const int i0 = b0 >> 5;
            const int i2 = (b2 - 1) >> 5;
            const int s2 = (-b2) & 31;
            uint32_t a = tile_u32[wrap_word<WORDS>(i0)];
            uint32_t b = tile_u32[wrap_word<WORDS>(i2)];
            uint32_t w1 = __funnelshift_r(b, a, s2);
            uint32_t w0 = w1 >> 6;
            out[g] = decode_mul1_2(w0, w1);
        }
    }
}

// Half-integer bitrate K = 2.5 (KA=2, alternating 2 and 3 bits per position -> 20 uint32 words/tile).
// Exact match to ExLlamaV3 `dq8_half<2, 2>`.
__device__ __forceinline__ void dq8_k25_mul1(const uint32_t* tile_u32, int lane, half2 out[4]) {
    constexpr int KA = 2;
    constexpr int bits2 = 5;   // 2 * KA + 1
    constexpr int WORDS = 20;  // 4 * bits2
    constexpr int gspan = 24;  // 18 + 3 * KA
    const int t_offset = lane * 8;
    const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
    const int e3 = e7 - 2 * bits2;

    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    {
        int hi = (e7 - 1) >> 5;
        int lo = (e7 - gspan) >> 5;
        int s = (-e7) & 31;
        uint32_t a = tile_u32[wrap_word<WORDS>(lo)];
        uint32_t b = tile_u32[wrap_word<WORDS>(hi)];
        uint32_t t = __funnelshift_r(b, a, s);
        w7 = t & 0xffffu;
        w6 = (t >> 3) & 0xffffu;
        w5 = (t >> 5) & 0xffffu;
        w4 = (t >> 8) & 0xffffu;
    }
    {
        int hi = (e3 - 1) >> 5;
        int lo = (e3 - gspan) >> 5;
        int s = (-e3) & 31;
        uint32_t a = tile_u32[wrap_word<WORDS>(lo)];
        uint32_t b = tile_u32[wrap_word<WORDS>(hi)];
        uint32_t t = __funnelshift_r(b, a, s);
        w3 = t & 0xffffu;
        w2 = (t >> 3) & 0xffffu;
        w1 = (t >> 5) & 0xffffu;
        w0 = (t >> 8) & 0xffffu;
    }
    out[0] = decode_mul1_2(w0, w1);
    out[1] = decode_mul1_2(w2, w3);
    out[2] = decode_mul1_2(w4, w5);
    out[3] = decode_mul1_2(w6, w7);
}

// Runtime dispatcher for k_x2 in {4 (K=2), 5 (K=2.5), 8 (K=4), 12 (K=6)}.
__device__ __forceinline__ void dq8_mul1_dispatch(int k_x2, const uint32_t* tile_u32, int lane, half2 out[4]) {
    if (k_x2 == 5) {
        dq8_k25_mul1(tile_u32, lane, out);
    } else if (k_x2 == 12) {
        dq8_int_mul1<6>(tile_u32, lane, out);
    } else if (k_x2 == 8) {
        dq8_int_mul1<4>(tile_u32, lane, out);
    } else {
        dq8_int_mul1<2>(tile_u32, lane, out);
    }
}

// =============================================================================
// Orthonormal Walsh-Hadamard Transform (Block-256 or Power-of-Two)
// =============================================================================
// In-place 32-wide warp-shuffle WHT (unscaled; caller multiplies by 1/sqrt(N)).
__device__ __forceinline__ float wht32_warp(float v) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float peer = __shfl_xor_sync(0xffffffffu, v, stride);
        v = (lane & stride) ? (peer - v) : (v + peer);
    }
    return v;
}

}  // namespace exl3
}  // namespace qwen4
