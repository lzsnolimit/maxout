#include "ink4060_kernels.cuh"
#include "format/ik4060_format.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <type_traits>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace ink4060 {

namespace {

__device__ __forceinline__ float bf_u16(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float bf_f(const __nv_bfloat16& v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 to_bf(float f) {
    return __float2bfloat16_rn(f);
}

__device__ __forceinline__ float bf_round(float f) {
    return __bfloat162float(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int N>
__device__ __forceinline__ void block_sums(float (&v)[N], float* sh) {
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int nw = blockDim.x >> 5;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
    __syncthreads();
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float t = (lane < nw) ? sh[i * 32 + lane] : 0.0f;
        v[i] = __shfl_sync(0xffffffffu, warp_sum(t), 0);
    }
}

template <int WIDTH>
__device__ __forceinline__ float subwarp_sum(float v, unsigned sub_mask) {
#pragma unroll
    for (int o = WIDTH >> 1; o > 0; o >>= 1) v += __shfl_xor_sync(sub_mask, v, o, WIDTH);
    return v;
}

__device__ __forceinline__ float query_scale(int C) {
    return (C == 2304) ? (1.0f / 48.0f) : rsqrtf(static_cast<float>(C));
}

__device__ __forceinline__ void softmax2(float l0, float l1, float* w) {
    const float m = fmaxf(l0, l1);
    const float e0 = expf(l0 - m);
    const float e1 = expf(l1 - m);
    const float d = __fadd_rn(e0, e1);
    w[0] = __fdiv_rn(e0, d);
    w[1] = __fdiv_rn(e1, d);
}

__device__ __forceinline__ float e2m1_dev(uint32_t n) {
    const uint32_t s = (n & 8u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 1) & 3u;
    const uint32_t m = n & 1u;
    if (!e) return __uint_as_float(s | (m ? 0x3f000000u : 0u));
    return __uint_as_float(s | ((e + 126u) << 23) | (m << 22));
}

__device__ __forceinline__ float e4m3_dev(uint32_t n) {
    const uint32_t s = (n & 128u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 3) & 15u;
    const uint32_t m = n & 7u;
    if (e == 15u && m == 7u) return __uint_as_float(s | 0x7fc00000u);
    if (!e) return (s ? -1.0f : 1.0f) * static_cast<float>(m) * 0.001953125f;
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float e8m0_dev(uint32_t n) {
    if (n == 0u) return 0x1p-127f;
    return __uint_as_float(n << 23);
}

__device__ __forceinline__ float nf3_decode_reg(uint32_t q) {
    const uint32_t neg = (q & 4u) ? 0u : 1u;
    const uint32_t m = (q & 3u) ^ (neg ? 3u : 0u);
    const float lo = (m & 1u) ? 0.3489056f : 0.1128678f;
    const float hi = (m & 1u) ? 1.0000000f : 0.6197732f;
    const float mag = (m & 2u) ? hi : lo;
    return neg ? -mag : mag;
}

__device__ __forceinline__ uint32_t pack_bf16_pair(float lo, float hi) {
    const uint32_t u0 = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(lo)));
    const uint32_t u1 = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(hi)));
    return u0 | (u1 << 16);
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix4t(uint32_t (&r)[4], uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
}

// =============================================================================
// 1. RMSNorm (BF16 or FP32 input -> BF16 output, vectorized uint4/float4)
// =============================================================================
__global__ void __launch_bounds__(256) rms_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_bf16,
    const float* __restrict__ in_fp32,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int C, float eps) {
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    float s[1] = {0.0f};
    if ((C & 7) == 0) {
        const int n8 = C >> 3;
        if (in_bf16) {
            const uint4* x8 = reinterpret_cast<const uint4*>(in_bf16 + row * C);
            for (int i = threadIdx.x; i < n8; i += blockDim.x) {
                const uint4 v = __ldg(x8 + i);
                const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float a = bf_u16(static_cast<uint16_t>(ws[k] & 0xffffu));
                    const float b = bf_u16(static_cast<uint16_t>(ws[k] >> 16));
                    s[0] = __fmaf_rn(a, a, s[0]);
                    s[0] = __fmaf_rn(b, b, s[0]);
                }
            }
        } else {
            const float4* x4 = reinterpret_cast<const float4*>(in_fp32 + row * C);
            const int n4 = C >> 2;
            for (int i = threadIdx.x; i < n4; i += blockDim.x) {
                const float4 v = __ldg(x4 + i);
                s[0] = __fmaf_rn(v.x, v.x, s[0]);
                s[0] = __fmaf_rn(v.y, v.y, s[0]);
                s[0] = __fmaf_rn(v.z, v.z, s[0]);
                s[0] = __fmaf_rn(v.w, v.w, s[0]);
            }
        }
        block_sums<1>(s, sh);
        const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), eps));
        const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16);
        uint4* o8 = reinterpret_cast<uint4*>(out_bf16 + row * C);
        if (in_bf16) {
            const uint4* x8 = reinterpret_cast<const uint4*>(in_bf16 + row * C);
            for (int i = threadIdx.x; i < n8; i += blockDim.x) {
                const uint4 xv = __ldg(x8 + i);
                const uint4 wv = __ldg(w8 + i);
                const uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
                uint32_t os[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float o0 = __fmul_rn(bf_u16(static_cast<uint16_t>(ws[k] & 0xffffu)),
                                               __fmul_rn(bf_u16(static_cast<uint16_t>(xs[k] & 0xffffu)), r));
                    const float o1 = __fmul_rn(bf_u16(static_cast<uint16_t>(ws[k] >> 16)),
                                               __fmul_rn(bf_u16(static_cast<uint16_t>(xs[k] >> 16)), r));
                    os[k] = pack_bf16_pair(o0, o1);
                }
                o8[i] = make_uint4(os[0], os[1], os[2], os[3]);
            }
        } else {
            const float4* x4 = reinterpret_cast<const float4*>(in_fp32 + row * C);
            for (int i = threadIdx.x; i < n8; i += blockDim.x) {
                const float4 a = __ldg(x4 + 2 * i);
                const float4 b = __ldg(x4 + 2 * i + 1);
                const uint4 wv = __ldg(w8 + i);
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
                const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                uint32_t os[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float o0 = __fmul_rn(bf_u16(static_cast<uint16_t>(ws[k] & 0xffffu)), __fmul_rn(xv[2 * k], r));
                    const float o1 = __fmul_rn(bf_u16(static_cast<uint16_t>(ws[k] >> 16)), __fmul_rn(xv[2 * k + 1], r));
                    os[k] = pack_bf16_pair(o0, o1);
                }
                o8[i] = make_uint4(os[0], os[1], os[2], os[3]);
            }
        }
        return;
    }

    if (in_bf16) {
        const __nv_bfloat16* x = in_bf16 + row * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            const float v = bf_f(x[c]);
            s[0] = __fmaf_rn(v, v, s[0]);
        }
    } else {
        const float* x = in_fp32 + row * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            const float v = x[c];
            s[0] = __fmaf_rn(v, v, s[0]);
        }
    }
    block_sums<1>(s, sh);
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], static_cast<float>(C)), eps));
    __nv_bfloat16* o = out_bf16 + row * C;
    if (in_bf16) {
        const __nv_bfloat16* x = in_bf16 + row * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            o[c] = to_bf(__fmul_rn(bf_f(w_bf16[c]), __fmul_rn(bf_f(x[c]), r)));
        }
    } else {
        const float* x = in_fp32 + row * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            o[c] = to_bf(__fmul_rn(bf_f(w_bf16[c]), __fmul_rn(x[c], r)));
        }
    }
}

// Single-pass register-cached AttnRes `ar` for any rows (n_blocks<=4, C<=2304):
// Reads each source block ONCE instead of 3 times!
__global__ void __launch_bounds__(256) attn_res_ar_decode_fast_kernel(
    AttnResBlocks blocks, int n_blocks,
    const void* __restrict__ partial, int partial_bf16,
    const float* __restrict__ query,
    float* __restrict__ out,
    int nq, int rows, int C, float eps) {
    constexpr int kMaxSrc = 5;
    constexpr int kMaxCol = 9;  // 256 * 9 = 2304
    __shared__ float sh[32 * (kMaxSrc * 3)];
    __shared__ float wts[3][kMaxSrc];
    __shared__ float rr[kMaxSrc];

    const size_t row = blockIdx.x;
    const size_t row_off = row * static_cast<size_t>(C);
    const int n = n_blocks + 1;
    if (!query) {
        float* dst = out + row_off;
        for (int c = threadIdx.x; c < C; c += 256) {
            dst[c] = partial_bf16 ? bf_f(static_cast<const __nv_bfloat16*>(partial)[row_off + c])
                                  : static_cast<const float*>(partial)[row_off + c];
        }
        return;
    }

    float vals[kMaxSrc][kMaxCol];
    float ss[kMaxSrc] = {};
#pragma unroll
    for (int k = 0; k < kMaxCol; ++k) {
        const int c = threadIdx.x + k * 256;
        if (c < C) {
#pragma unroll
            for (int j = 0; j < kMaxSrc; ++j) {
                if (j < n) {
                    const float x = (j < n_blocks)
                                        ? bf_f(__ldg(blocks.ptr[j] + row_off + c))
                                        : (partial_bf16 ? bf_f(__ldg(static_cast<const __nv_bfloat16*>(partial) + row_off + c))
                                                        : __ldg(static_cast<const float*>(partial) + row_off + c));
                    vals[j][k] = x;
                    ss[j] = __fmaf_rn(x, x, ss[j]);
                }
            }
        }
    }
    block_sums<kMaxSrc>(ss, sh);
    if (threadIdx.x < n) {
        rr[threadIdx.x] = rsqrtf(__fadd_rn(__fdiv_rn(ss[threadIdx.x], static_cast<float>(C)), eps));
    }
    __syncthreads();

    float dots[kMaxSrc * 3] = {};
#pragma unroll
    for (int k = 0; k < kMaxCol; ++k) {
        const int c = threadIdx.x + k * 256;
        if (c < C) {
            float qc[3];
#pragma unroll
            for (int q = 0; q < 3; ++q) qc[q] = (q < nq) ? __ldg(query + static_cast<size_t>(q) * C + c) : 0.0f;
#pragma unroll
            for (int j = 0; j < kMaxSrc; ++j) {
                if (j < n) {
                    const float z = __fmul_rn(vals[j][k], rr[j]);
                    vals[j][k] = z;
#pragma unroll
                    for (int q = 0; q < 3; ++q) {
                        if (q < nq) dots[q * kMaxSrc + j] = __fmaf_rn(qc[q], z, dots[q * kMaxSrc + j]);
                    }
                }
            }
        }
    }
    block_sums<kMaxSrc * 3>(dots, sh);
    const float qsc = query_scale(C);
    if (threadIdx.x < nq) {
        const int q = threadIdx.x;
        float m = -INFINITY;
        float l[kMaxSrc];
        for (int j = 0; j < n; ++j) {
            l[j] = __fmul_rn(dots[q * kMaxSrc + j], qsc);
            m = fmaxf(m, l[j]);
        }
        float d = 0.0f;
        for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
        for (int j = 0; j < n; ++j) wts[q][j] = __fdiv_rn(expf(l[j] - m), d);
    }
    __syncthreads();

#pragma unroll
    for (int q = 0; q < 3; ++q) {
        if (q >= nq) break;
        float* dst = out + (static_cast<size_t>(q) * rows + row) * C;
#pragma unroll
        for (int k = 0; k < kMaxCol; ++k) {
            const int c = threadIdx.x + k * 256;
            if (c < C) {
                float h = 0.0f;
#pragma unroll
                for (int j = 0; j < kMaxSrc; ++j) {
                    if (j < n) h = __fmaf_rn(wts[q][j], vals[j][k], h);
                }
                dst[c] = h;
            }
        }
    }
}

// =============================================================================
// 2. Block AttnRes `ar` (Inkling-2-Mini loop architecture)
// =============================================================================
__global__ void __launch_bounds__(256) attn_res_ar_kernel(
    AttnResBlocks blocks, int n_blocks,
    const void* __restrict__ partial, int partial_bf16,
    const float* __restrict__ query,
    float* __restrict__ out,
    int nq, int rows, int C, float eps) {
    constexpr int kMaxBlocks = 8;
    constexpr int kMaxQueries = 3;
    __shared__ float sh[32 * (1 + kMaxQueries)];
    __shared__ float wts[kMaxQueries][kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];

    const size_t row = blockIdx.x;
    auto entry = [&](int j, int c) -> float {
        if (j < n_blocks) return bf_f(blocks.ptr[j][row * C + c]);
        return partial_bf16 ? bf_f(static_cast<const __nv_bfloat16*>(partial)[row * C + c])
                            : static_cast<const float*>(partial)[row * C + c];
    };

    if (!query) {
        float* dst = out + row * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            dst[c] = entry(n_blocks, c);
        }
        return;
    }

    const int n = n_blocks + 1;
    for (int j = 0; j < n; ++j) {
        float ss[1] = {0.0f};
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            const float x = entry(j, c);
            ss[0] = __fmaf_rn(x, x, ss[0]);
        }
        block_sums<1>(ss, sh);
        if (threadIdx.x == 0) {
            rr[j] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(C)), eps));
        }
    }
    __syncthreads();

    const float qsc = query_scale(C);
    for (int j = 0; j < n; ++j) {
        float dots[kMaxQueries] = {0.0f, 0.0f, 0.0f};
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            const float normalized = __fmul_rn(entry(j, c), rr[j]);
            for (int q = 0; q < nq; ++q) {
                dots[q] = __fmaf_rn(query[static_cast<size_t>(q) * C + c], normalized, dots[q]);
            }
        }
        block_sums<kMaxQueries>(dots, sh);
        if (threadIdx.x == 0) {
            for (int q = 0; q < nq; ++q) {
                wts[q][j] = __fmul_rn(dots[q], qsc);
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < nq) {
        float* l = wts[threadIdx.x];
        float m = -INFINITY;
        float d = 0.0f;
        for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
        for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
        for (int j = 0; j < n; ++j) l[j] = __fdiv_rn(expf(l[j] - m), d);
    }
    __syncthreads();

    for (int q = 0; q < nq; ++q) {
        float* dst = out + (static_cast<size_t>(q) * rows + row) * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            float h = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float z = __fmul_rn(entry(j, c), rr[j]);
                h = __fmaf_rn(wts[q][j], z, h);
            }
            dst[c] = h;
        }
    }
}

// =============================================================================
// 3. Two-Bank Cross-Pass `messages` (Inkling-2-Mini loop architecture)
// =============================================================================
__global__ void __launch_bounds__(256) loop_messages_kernel(
    const __nv_bfloat16* __restrict__ bank0,
    const __nv_bfloat16* __restrict__ bank1,
    const float* __restrict__ qm,
    const float* __restrict__ qkv,
    float* __restrict__ out,
    int rows, int core_layers, int C, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv[2], w[2];
    const size_t row = blockIdx.x;
    const int role = static_cast<int>(blockIdx.y);  // 0=q/attn, 1=k, 2=v, 3=mlp
    const __nv_bfloat16* b0_ptr = bank0 + row * C;
    const __nv_bfloat16* b1_ptr = bank1 + row * C;
    const float* role_queries = (role == 0 || role == 3) ? qm : qkv;
    const int odd = (role == 3 || role == 2) ? 1 : 0;

    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        const float x0 = bf_f(b0_ptr[i]);
        const float x1 = bf_f(b1_ptr[i]);
        ss[0] = __fmaf_rn(x0, x0, ss[0]);
        ss[1] = __fmaf_rn(x1, x1, ss[1]);
    }
    block_sums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(C)), eps));
        inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(C)), eps));
    }
    __syncthreads();

    const float qsc = query_scale(C);
    for (int j = 0; j < core_layers; ++j) {
        const float* query = role_queries + static_cast<size_t>(2 * j + odd) * C;
        float dots[2] = {0.0f, 0.0f};
        for (int i = threadIdx.x; i < C; i += blockDim.x) {
            const float q = query[i];
            const float v0 = __fmul_rn(bf_f(b0_ptr[i]), inv[0]);
            const float v1 = __fmul_rn(bf_f(b1_ptr[i]), inv[1]);
            dots[0] = __fmaf_rn(q, v0, dots[0]);
            dots[1] = __fmaf_rn(q, v1, dots[1]);
        }
        block_sums<2>(dots, sh);
        if (threadIdx.x == 0) {
            softmax2(__fmul_rn(dots[0], qsc), __fmul_rn(dots[1], qsc), w);
        }
        __syncthreads();

        float* dst = out + ((static_cast<size_t>(j) * 4 + role) * rows + row) * static_cast<size_t>(C);
        for (int i = threadIdx.x; i < C; i += blockDim.x) {
            const float v0 = __fmul_rn(bf_f(b0_ptr[i]), inv[0]);
            const float v1 = __fmul_rn(bf_f(b1_ptr[i]), inv[1]);
            dst[i] = __fadd_rn(__fmul_rn(w[0], v0), __fmul_rn(w[1], v1));
        }
    }
}

// Single-pass register-cached single-role cross-pass message (eliminates 432 MiB d_msg_buf_!)
__global__ void __launch_bounds__(256) loop_messages_role_kernel(
    const __nv_bfloat16* __restrict__ bank0,
    const __nv_bfloat16* __restrict__ bank1,
    const float* __restrict__ query,
    float* __restrict__ out,
    int C, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv[2], w[2];
    const size_t row = blockIdx.x;
    const __nv_bfloat16* b0_ptr = bank0 + row * C;
    const __nv_bfloat16* b1_ptr = bank1 + row * C;
    float* dst = out + row * C;

    if (C <= 2304) {
        constexpr int kMaxCol = 9;
        float x0[kMaxCol], x1[kMaxCol];
        float ss[2] = {0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < kMaxCol; ++k) {
            const int i = threadIdx.x + k * 256;
            if (i < C) {
                const float v0 = bf_f(__ldg(b0_ptr + i));
                const float v1 = bf_f(__ldg(b1_ptr + i));
                x0[k] = v0;
                x1[k] = v1;
                ss[0] = __fmaf_rn(v0, v0, ss[0]);
                ss[1] = __fmaf_rn(v1, v1, ss[1]);
            }
        }
        block_sums<2>(ss, sh);
        if (threadIdx.x == 0) {
            inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(C)), eps));
            inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(C)), eps));
        }
        __syncthreads();
        const float i0 = inv[0], i1 = inv[1];
        float dots[2] = {0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < kMaxCol; ++k) {
            const int i = threadIdx.x + k * 256;
            if (i < C) {
                const float q = __ldg(query + i);
                x0[k] = __fmul_rn(x0[k], i0);
                x1[k] = __fmul_rn(x1[k], i1);
                dots[0] = __fmaf_rn(q, x0[k], dots[0]);
                dots[1] = __fmaf_rn(q, x1[k], dots[1]);
            }
        }
        block_sums<2>(dots, sh);
        if (threadIdx.x == 0) {
            const float qsc = query_scale(C);
            softmax2(__fmul_rn(dots[0], qsc), __fmul_rn(dots[1], qsc), w);
        }
        __syncthreads();
        const float w0 = w[0], w1 = w[1];
#pragma unroll
        for (int k = 0; k < kMaxCol; ++k) {
            const int i = threadIdx.x + k * 256;
            if (i < C) {
                dst[i] = __fadd_rn(__fmul_rn(w0, x0[k]), __fmul_rn(w1, x1[k]));
            }
        }
        return;
    }

    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        const float v0 = bf_f(b0_ptr[i]);
        const float v1 = bf_f(b1_ptr[i]);
        ss[0] = __fmaf_rn(v0, v0, ss[0]);
        ss[1] = __fmaf_rn(v1, v1, ss[1]);
    }
    block_sums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(C)), eps));
        inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(C)), eps));
    }
    __syncthreads();
    float dots[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        const float q = query[i];
        dots[0] = __fmaf_rn(q, __fmul_rn(bf_f(b0_ptr[i]), inv[0]), dots[0]);
        dots[1] = __fmaf_rn(q, __fmul_rn(bf_f(b1_ptr[i]), inv[1]), dots[1]);
    }
    block_sums<2>(dots, sh);
    if (threadIdx.x == 0) {
        const float qsc = query_scale(C);
        softmax2(__fmul_rn(dots[0], qsc), __fmul_rn(dots[1], qsc), w);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        const float v0 = __fmul_rn(bf_f(b0_ptr[i]), inv[0]);
        const float v1 = __fmul_rn(bf_f(b1_ptr[i]), inv[1]);
        dst[i] = __fadd_rn(__fmul_rn(w[0], v0), __fmul_rn(w[1], v1));
    }
}

// =============================================================================
// 4. Rank-R Loop Controller `gate_down` + `gate_up` (vectorized + TC prefill)
// =============================================================================
// Normalizes h & m (FP32) into contiguous BF16 [rows, 2*C] for batched Tensor Core gate_down!
__global__ void __launch_bounds__(256) loop_gate_norm_concat_kernel(
    const float* __restrict__ h,
    const float* __restrict__ m,
    __nv_bfloat16* __restrict__ out_2c,
    int C, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv_h, inv_m;
    const size_t row = blockIdx.x;
    const float* hr = h + row * C;
    const float* mr = m + row * C;

    float ss[2] = {0.0f, 0.0f};
    if ((C & 3) == 0) {
        const float4* h4 = reinterpret_cast<const float4*>(hr);
        const float4* m4 = reinterpret_cast<const float4*>(mr);
        const int n4 = C >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 hv = __ldg(h4 + i);
            const float4 mv = __ldg(m4 + i);
            ss[0] = __fmaf_rn(hv.x, hv.x, __fmaf_rn(hv.y, hv.y, __fmaf_rn(hv.z, hv.z, __fmaf_rn(hv.w, hv.w, ss[0]))));
            ss[1] = __fmaf_rn(mv.x, mv.x, __fmaf_rn(mv.y, mv.y, __fmaf_rn(mv.z, mv.z, __fmaf_rn(mv.w, mv.w, ss[1]))));
        }
    } else {
        for (int i = threadIdx.x; i < C; i += blockDim.x) {
            ss[0] = __fmaf_rn(hr[i], hr[i], ss[0]);
            ss[1] = __fmaf_rn(mr[i], mr[i], ss[1]);
        }
    }
    block_sums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(C)), eps));
        inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(C)), eps));
    }
    __syncthreads();

    __nv_bfloat16* dst_h = out_2c + row * (2 * C);
    __nv_bfloat16* dst_m = dst_h + C;
    const float ih = inv_h, im = inv_m;
    if ((C & 3) == 0) {
        const float4* h4 = reinterpret_cast<const float4*>(hr);
        const float4* m4 = reinterpret_cast<const float4*>(mr);
        uint2* dh = reinterpret_cast<uint2*>(dst_h);
        uint2* dm = reinterpret_cast<uint2*>(dst_m);
        const int n4 = C >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 hv = __ldg(h4 + i);
            const float4 mv = __ldg(m4 + i);
            dh[i] = make_uint2(pack_bf16_pair(__fmul_rn(hv.x, ih), __fmul_rn(hv.y, ih)),
                               pack_bf16_pair(__fmul_rn(hv.z, ih), __fmul_rn(hv.w, ih)));
            dm[i] = make_uint2(pack_bf16_pair(__fmul_rn(mv.x, im), __fmul_rn(mv.y, im)),
                               pack_bf16_pair(__fmul_rn(mv.z, im), __fmul_rn(mv.w, im)));
        }
    } else {
        for (int i = threadIdx.x; i < C; i += blockDim.x) {
            dst_h[i] = to_bf(__fmul_rn(hr[i], ih));
            dst_m[i] = to_bf(__fmul_rn(mr[i], im));
        }
    }
}

__global__ void __launch_bounds__(256) loop_gate_down_kernel(
    const float* __restrict__ h,
    const float* __restrict__ m,
    const __nv_bfloat16* __restrict__ down,
    __nv_bfloat16* __restrict__ zeta,
    int C, int rank, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv_h, inv_m;
    const size_t row = blockIdx.x;
    const int r = 2 * static_cast<int>(blockIdx.y);
    const float* hr = h + row * C;
    const float* mr = m + row * C;

    float ss[2] = {0.0f, 0.0f};
    if ((C & 3) == 0) {
        const float4* h4 = reinterpret_cast<const float4*>(hr);
        const float4* m4 = reinterpret_cast<const float4*>(mr);
        const int n4 = C >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 hv = __ldg(h4 + i);
            const float4 mv = __ldg(m4 + i);
            ss[0] = __fmaf_rn(hv.x, hv.x, __fmaf_rn(hv.y, hv.y, __fmaf_rn(hv.z, hv.z, __fmaf_rn(hv.w, hv.w, ss[0]))));
            ss[1] = __fmaf_rn(mv.x, mv.x, __fmaf_rn(mv.y, mv.y, __fmaf_rn(mv.z, mv.z, __fmaf_rn(mv.w, mv.w, ss[1]))));
        }
    } else {
        for (int i = threadIdx.x; i < C; i += blockDim.x) {
            ss[0] = __fmaf_rn(hr[i], hr[i], ss[0]);
            ss[1] = __fmaf_rn(mr[i], mr[i], ss[1]);
        }
    }
    block_sums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(C)), eps));
        inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(C)), eps));
    }
    __syncthreads();

    float acc[2] = {0.0f, 0.0f};
    const __nv_bfloat16* d0 = down + static_cast<size_t>(r) * (2 * C);
    const __nv_bfloat16* d1 = (r + 1 < rank) ? (d0 + 2 * C) : d0;
    const bool has1 = (r + 1 < rank);
    if ((C & 7) == 0) {
        const int n8 = (2 * C) >> 3;
        const int half8 = C >> 3;
        const uint4* d0_8 = reinterpret_cast<const uint4*>(d0);
        const uint4* d1_8 = reinterpret_cast<const uint4*>(d1);
        const float4* h4 = reinterpret_cast<const float4*>(hr);
        const float4* m4 = reinterpret_cast<const float4*>(mr);
        const float ih = inv_h, im = inv_m;
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            const bool is_msg = (i >= half8);
            const int j = is_msg ? (i - half8) : i;
            const float scale = is_msg ? im : ih;
            const float4 xa = __ldg((is_msg ? m4 : h4) + 2 * j);
            const float4 xb = __ldg((is_msg ? m4 : h4) + 2 * j + 1);
            const float nv[8] = {
                bf_round(__fmul_rn(xa.x, scale)), bf_round(__fmul_rn(xa.y, scale)),
                bf_round(__fmul_rn(xa.z, scale)), bf_round(__fmul_rn(xa.w, scale)),
                bf_round(__fmul_rn(xb.x, scale)), bf_round(__fmul_rn(xb.y, scale)),
                bf_round(__fmul_rn(xb.z, scale)), bf_round(__fmul_rn(xb.w, scale))
            };
            const uint4 w0 = __ldg(d0_8 + i);
            const uint32_t w0u[4] = {w0.x, w0.y, w0.z, w0.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc[0] = __fmaf_rn(bf_u16(static_cast<uint16_t>(w0u[k] & 0xffffu)), nv[2 * k], acc[0]);
                acc[0] = __fmaf_rn(bf_u16(static_cast<uint16_t>(w0u[k] >> 16)), nv[2 * k + 1], acc[0]);
            }
            if (has1) {
                const uint4 w1 = __ldg(d1_8 + i);
                const uint32_t w1u[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[1] = __fmaf_rn(bf_u16(static_cast<uint16_t>(w1u[k] & 0xffffu)), nv[2 * k], acc[1]);
                    acc[1] = __fmaf_rn(bf_u16(static_cast<uint16_t>(w1u[k] >> 16)), nv[2 * k + 1], acc[1]);
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < 2 * C; i += blockDim.x) {
            const bool is_msg = (i >= C);
            const float x = is_msg ? mr[i - C] : hr[i];
            const float n = bf_round(__fmul_rn(x, is_msg ? inv_m : inv_h));
            acc[0] = __fmaf_rn(bf_f(d0[i]), n, acc[0]);
            if (has1) acc[1] = __fmaf_rn(bf_f(d1[i]), n, acc[1]);
        }
    }
    block_sums<2>(acc, sh);
    if (threadIdx.x == 0) {
        zeta[row * rank + r] = to_bf(acc[0]);
        if (has1) zeta[row * rank + r + 1] = to_bf(acc[1]);
    }
}

__global__ void __launch_bounds__(64) loop_gate_up_kernel(
    const float* h,
    const float* __restrict__ m,
    const __nv_bfloat16* __restrict__ zeta,
    const __nv_bfloat16* __restrict__ forget,
    const __nv_bfloat16* __restrict__ gain,
    float* out,
    int C, int rank) {
    __shared__ float z[128];
    const size_t row = blockIdx.x;
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        z[r] = bf_f(zeta[row * rank + r]);
    }
    __syncthreads();

    const int i = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (i >= C) return;
    const __nv_bfloat16* f = forget + static_cast<size_t>(i) * rank;
    const __nv_bfloat16* g = gain + static_cast<size_t>(i) * rank;
    float sf = 0.0f, sg = 0.0f;
    if ((rank & 7) == 0) {
        const uint4* f8 = reinterpret_cast<const uint4*>(f);
        const uint4* g8 = reinterpret_cast<const uint4*>(g);
        const int n8 = rank >> 3;
        for (int q = 0; q < n8; ++q) {
            const uint4 fq = __ldg(f8 + q);
            const uint4 gq = __ldg(g8 + q);
            const uint32_t fw[4] = {fq.x, fq.y, fq.z, fq.w};
            const uint32_t gw[4] = {gq.x, gq.y, gq.z, gq.w};
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float zr = z[8 * q + t];
                const uint16_t fb = static_cast<uint16_t>(fw[t >> 1] >> (16 * (t & 1)));
                const uint16_t gb = static_cast<uint16_t>(gw[t >> 1] >> (16 * (t & 1)));
                sf = __fmaf_rn(bf_u16(fb), zr, sf);
                sg = __fmaf_rn(bf_u16(gb), zr, sg);
            }
        }
    } else {
        for (int r = 0; r < rank; ++r) {
            const float zr = z[r];
            sf = __fmaf_rn(bf_f(__ldg(f + r)), zr, sf);
            sg = __fmaf_rn(bf_f(__ldg(g + r)), zr, sg);
        }
    }
    const float fg = tanhf(sf);
    const float gg = tanhf(sg);
    const float keep = __fsub_rn(1.0f, fg);
    const float old_v = __fmul_rn(keep, h[row * C + i]);
    const float add_v = __fmul_rn(gg, m[row * C + i]);
    out[row * C + i] = __fadd_rn(old_v, add_v);
}

// Fast multi-row FP32 loop_gate_down for 2 <= rows <= 8: 1 block per rank row (64 blocks on 34 SMs!),
// reads `down` ONCE across all rows while `norm_concat_2c` (<= 72 KB) stays 100% L2-resident!
template <int ROWS>
__global__ void __launch_bounds__(128) loop_gate_down_batch_kernel(
    const __nv_bfloat16* __restrict__ x_2c,
    const __nv_bfloat16* __restrict__ down,
    __nv_bfloat16* __restrict__ zeta,
    int C, int rank) {
    const int r_out = static_cast<int>(blockIdx.x);
    if (r_out >= rank) return;
    const int K = 2 * C;
    const int n8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(down + static_cast<size_t>(r_out) * K);

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        const uint4 wv = __ldg(w8 + i);
        const float wf0 = bf_u16(static_cast<uint16_t>(wv.x & 0xffffu));
        const float wf1 = bf_u16(static_cast<uint16_t>(wv.x >> 16));
        const float wf2 = bf_u16(static_cast<uint16_t>(wv.y & 0xffffu));
        const float wf3 = bf_u16(static_cast<uint16_t>(wv.y >> 16));
        const float wf4 = bf_u16(static_cast<uint16_t>(wv.z & 0xffffu));
        const float wf5 = bf_u16(static_cast<uint16_t>(wv.z >> 16));
        const float wf6 = bf_u16(static_cast<uint16_t>(wv.w & 0xffffu));
        const float wf7 = bf_u16(static_cast<uint16_t>(wv.w >> 16));
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_2c + static_cast<size_t>(r) * K) + i);
            float a = acc[r];
            a = __fmaf_rn(wf0, bf_u16(static_cast<uint16_t>(xv.x & 0xffffu)), a);
            a = __fmaf_rn(wf1, bf_u16(static_cast<uint16_t>(xv.x >> 16)), a);
            a = __fmaf_rn(wf2, bf_u16(static_cast<uint16_t>(xv.y & 0xffffu)), a);
            a = __fmaf_rn(wf3, bf_u16(static_cast<uint16_t>(xv.y >> 16)), a);
            a = __fmaf_rn(wf4, bf_u16(static_cast<uint16_t>(xv.z & 0xffffu)), a);
            a = __fmaf_rn(wf5, bf_u16(static_cast<uint16_t>(xv.z >> 16)), a);
            a = __fmaf_rn(wf6, bf_u16(static_cast<uint16_t>(xv.w & 0xffffu)), a);
            a = __fmaf_rn(wf7, bf_u16(static_cast<uint16_t>(xv.w >> 16)), a);
            acc[r] = a;
        }
    }

    __shared__ float sh[ROWS][4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float ws = warp_sum(acc[r]);
        if (lane == 0) sh[r][warp] = ws;
    }
    __syncthreads();
    if (threadIdx.x < ROWS) {
        const int r = threadIdx.x;
        const float s = sh[r][0] + sh[r][1] + sh[r][2] + sh[r][3];
        zeta[static_cast<size_t>(r) * rank + r_out] = to_bf(s);
    }
}

// Fast multi-row loop_gate_up for 2 <= rows <= 8: reads `forget` & `gain` ONCE across all rows!
template <int ROWS>
__global__ void __launch_bounds__(64) loop_gate_up_batch_kernel(
    const float* __restrict__ h,
    const float* __restrict__ m,
    const __nv_bfloat16* __restrict__ zeta,
    const __nv_bfloat16* __restrict__ forget,
    const __nv_bfloat16* __restrict__ gain,
    float* __restrict__ out,
    int C, int rank) {
    __shared__ float z[ROWS][128];
    const int tot_z = ROWS * rank;
    for (int idx = threadIdx.x; idx < tot_z; idx += blockDim.x) {
        const int r = idx / rank;
        const int rk = idx - r * rank;
        z[r][rk] = bf_f(zeta[static_cast<size_t>(r) * rank + rk]);
    }
    __syncthreads();

    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= C) return;
    const uint4* f8 = reinterpret_cast<const uint4*>(forget + static_cast<size_t>(i) * rank);
    const uint4* g8 = reinterpret_cast<const uint4*>(gain + static_cast<size_t>(i) * rank);
    const int n8 = rank >> 3;

    float sf[ROWS], sg[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) { sf[r] = 0.0f; sg[r] = 0.0f; }

    for (int q = 0; q < n8; ++q) {
        const uint4 fq = __ldg(f8 + q);
        const uint4 gq = __ldg(g8 + q);
        const float fv[8] = {
            bf_u16(static_cast<uint16_t>(fq.x & 0xffffu)), bf_u16(static_cast<uint16_t>(fq.x >> 16)),
            bf_u16(static_cast<uint16_t>(fq.y & 0xffffu)), bf_u16(static_cast<uint16_t>(fq.y >> 16)),
            bf_u16(static_cast<uint16_t>(fq.z & 0xffffu)), bf_u16(static_cast<uint16_t>(fq.z >> 16)),
            bf_u16(static_cast<uint16_t>(fq.w & 0xffffu)), bf_u16(static_cast<uint16_t>(fq.w >> 16))
        };
        const float gv[8] = {
            bf_u16(static_cast<uint16_t>(gq.x & 0xffffu)), bf_u16(static_cast<uint16_t>(gq.x >> 16)),
            bf_u16(static_cast<uint16_t>(gq.y & 0xffffu)), bf_u16(static_cast<uint16_t>(gq.y >> 16)),
            bf_u16(static_cast<uint16_t>(gq.z & 0xffffu)), bf_u16(static_cast<uint16_t>(gq.z >> 16)),
            bf_u16(static_cast<uint16_t>(gq.w & 0xffffu)), bf_u16(static_cast<uint16_t>(gq.w >> 16))
        };
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float zr = z[r][8 * q + t];
                sf[r] = __fmaf_rn(fv[t], zr, sf[r]);
                sg[r] = __fmaf_rn(gv[t], zr, sg[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float fg = tanhf(sf[r]);
        const float gg = tanhf(sg[r]);
        const float keep = __fsub_rn(1.0f, fg);
        const float old_v = __fmul_rn(keep, h[static_cast<size_t>(r) * C + i]);
        const float add_v = __fmul_rn(gg, m[static_cast<size_t>(r) * C + i]);
        out[static_cast<size_t>(r) * C + i] = __fadd_rn(old_v, add_v);
    }
}

// High-throughput Tensor Core loop_gate_up for prefill (rows > 8, rank % 32 == 0):
// BM=64, BN=64, BK=32 — reads forget & gain ONCE per 64 rows instead of once per row!
__global__ void __launch_bounds__(128) loop_gate_up_tc_kernel(
    const float* __restrict__ h,
    const float* __restrict__ m,
    const __nv_bfloat16* __restrict__ zeta,
    const __nv_bfloat16* __restrict__ forget,
    const __nv_bfloat16* __restrict__ gain,
    float* __restrict__ out,
    int rows, int C, int rank) {
    __shared__ __align__(16) uint16_t sz[64][40];
    __shared__ __align__(16) uint16_t sw_f[64][40];
    __shared__ __align__(16) uint16_t sw_g[64][40];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (t0 >= rows || n_blk_base >= C) return;
    const int n_warp_base = n_blk_base + warp * 16;

    float acc_f[4][2][4];
    float acc_g[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc_f[mt][nt][0] = acc_f[mt][nt][1] = acc_f[mt][nt][2] = acc_f[mt][nt][3] = 0.0f;
            acc_g[mt][nt][0] = acc_g[mt][nt][1] = acc_g[mt][nt][2] = acc_g[mt][nt][3] = 0.0f;
        }

    for (int k0 = 0; k0 < rank; k0 += 32) {
        // Coalesced uint4 loads: 64 rows x 32 BF16 = 256 uint4s -> 2 per thread
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = threadIdx.x + pass * 128;
            const int lr = idx >> 2;       // 0..63
            const int lk = (idx & 3) * 8;  // 0, 8, 16, 24
            uint4 zv = make_uint4(0u, 0u, 0u, 0u);
            if (t0 + lr < rows && k0 + lk < rank) {
                zv = __ldg(reinterpret_cast<const uint4*>(zeta + static_cast<size_t>(t0 + lr) * rank + k0 + lk));
            }
            *reinterpret_cast<uint4*>(&sz[lr][lk]) = zv;

            uint4 fv = make_uint4(0u, 0u, 0u, 0u);
            uint4 gv = make_uint4(0u, 0u, 0u, 0u);
            if (n_blk_base + lr < C && k0 + lk < rank) {
                const size_t woff = static_cast<size_t>(n_blk_base + lr) * rank + k0 + lk;
                fv = __ldg(reinterpret_cast<const uint4*>(forget + woff));
                gv = __ldg(reinterpret_cast<const uint4*>(gain + woff));
            }
            *reinterpret_cast<uint4*>(&sw_f[lr][lk]) = fv;
            *reinterpret_cast<uint4*>(&sw_g[lr][lk]) = gv;
        }
        __syncthreads();

        uint32_t bf_lo[2][2], bf_hi[2][2], bg_lo[2][2], bg_hi[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int wr = warp * 16 + nt * 8 + g;
            bf_lo[nt][0] = *reinterpret_cast<const uint32_t*>(&sw_f[wr][2 * t]);
            bf_lo[nt][1] = *reinterpret_cast<const uint32_t*>(&sw_f[wr][2 * t + 8]);
            bf_hi[nt][0] = *reinterpret_cast<const uint32_t*>(&sw_f[wr][16 + 2 * t]);
            bf_hi[nt][1] = *reinterpret_cast<const uint32_t*>(&sw_f[wr][16 + 2 * t + 8]);
            bg_lo[nt][0] = *reinterpret_cast<const uint32_t*>(&sw_g[wr][2 * t]);
            bg_lo[nt][1] = *reinterpret_cast<const uint32_t*>(&sw_g[wr][2 * t + 8]);
            bg_hi[nt][0] = *reinterpret_cast<const uint32_t*>(&sw_g[wr][16 + 2 * t]);
            bg_hi[nt][1] = *reinterpret_cast<const uint32_t*>(&sw_g[wr][16 + 2 * t + 8]);
        }

#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (t0 + mt * 16 >= rows) break;
            const int r0 = mt * 16 + g;
            const int r1 = r0 + 8;
            const uint32_t a_lo0 = *reinterpret_cast<const uint32_t*>(&sz[r0][2 * t]);
            const uint32_t a_lo1 = *reinterpret_cast<const uint32_t*>(&sz[r1][2 * t]);
            const uint32_t a_lo2 = *reinterpret_cast<const uint32_t*>(&sz[r0][2 * t + 8]);
            const uint32_t a_lo3 = *reinterpret_cast<const uint32_t*>(&sz[r1][2 * t + 8]);
            const uint32_t a_hi0 = *reinterpret_cast<const uint32_t*>(&sz[r0][16 + 2 * t]);
            const uint32_t a_hi1 = *reinterpret_cast<const uint32_t*>(&sz[r1][16 + 2 * t]);
            const uint32_t a_hi2 = *reinterpret_cast<const uint32_t*>(&sz[r0][16 + 2 * t + 8]);
            const uint32_t a_hi3 = *reinterpret_cast<const uint32_t*>(&sz[r1][16 + 2 * t + 8]);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                mma_bf16_m16n8k16(acc_f[mt][nt], a_lo0, a_lo1, a_lo2, a_lo3, bf_lo[nt][0], bf_lo[nt][1]);
                mma_bf16_m16n8k16(acc_f[mt][nt], a_hi0, a_hi1, a_hi2, a_hi3, bf_hi[nt][0], bf_hi[nt][1]);
                mma_bf16_m16n8k16(acc_g[mt][nt], a_lo0, a_lo1, a_lo2, a_lo3, bg_lo[nt][0], bg_lo[nt][1]);
                mma_bf16_m16n8k16(acc_g[mt][nt], a_hi0, a_hi1, a_hi2, a_hi3, bg_hi[nt][0], bg_hi[nt][1]);
            }
        }
        __syncthreads();
    }

    auto apply_pair = [&](int r, int c0, float sf0, float sf1, float sg0, float sg1) {
        if (r >= rows) return;
        const size_t base = static_cast<size_t>(r) * C + c0;
        if (c0 < C) {
            const float fg0 = tanhf(sf0);
            const float gg0 = tanhf(sg0);
            out[base] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fg0), h[base]), __fmul_rn(gg0, m[base]));
        }
        if (c0 + 1 < C) {
            const float fg1 = tanhf(sf1);
            const float gg1 = tanhf(sg1);
            out[base + 1] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fg1), h[base + 1]), __fmul_rn(gg1, m[base + 1]));
        }
    };

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int r0 = t0 + mt * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = n_warp_base + nt * 8 + 2 * t;
            apply_pair(r0, c0, acc_f[mt][nt][0], acc_f[mt][nt][1], acc_g[mt][nt][0], acc_g[mt][nt][1]);
            apply_pair(r1, c0, acc_f[mt][nt][2], acc_f[mt][nt][3], acc_g[mt][nt][2], acc_g[mt][nt][3]);
        }
    }
}

// =============================================================================
// 5. RowDot BF16 + MoE Top-K Router (vectorized uint4 loads)
// =============================================================================
__global__ void __launch_bounds__(256) rowdot_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int J, int C, int act_mode) {
    const int lane = threadIdx.x & 31;
    const int j = static_cast<int>(blockIdx.y) * 8 + (threadIdx.x >> 5);
    if (j >= J) return;
    const size_t row = blockIdx.x;
    const __nv_bfloat16* xr = x + row * C;
    const __nv_bfloat16* wr = W + static_cast<size_t>(j) * C;
    float s = 0.0f;
    if ((C & 7) == 0) {
        const uint4* x8 = reinterpret_cast<const uint4*>(xr);
        const uint4* w8 = reinterpret_cast<const uint4*>(wr);
        const int n8 = C >> 3;
        for (int c = lane; c < n8; c += 32) {
            const uint4 xv = __ldg(x8 + c);
            const uint4 wv = __ldg(w8 + c);
            const uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                s = __fmaf_rn(bf_u16(static_cast<uint16_t>(xs[k] & 0xffffu)),
                              bf_u16(static_cast<uint16_t>(ws[k] & 0xffffu)), s);
                s = __fmaf_rn(bf_u16(static_cast<uint16_t>(xs[k] >> 16)),
                              bf_u16(static_cast<uint16_t>(ws[k] >> 16)), s);
            }
        }
    } else {
        for (int c = lane; c < C; c += 32) {
            s = __fmaf_rn(bf_f(__ldg(xr + c)), bf_f(__ldg(wr + c)), s);
        }
    }
    s = warp_sum(s);
    if (lane != 0) return;
    if (act_mode == 1) s = 1.0f / (1.0f + expf(-s));
    else if (act_mode == 2) s = bf_round(s);
    if (out_bf16) out_bf16[row * J + j] = to_bf(s);
    if (out_fp32) out_fp32[row * J + j] = s;
}

// Fast Tensor Core rowdot_bf16 for prefill (rows >= 16, C % 32 == 0): Router J=128, Sink J=24, DynSconv J=32
__global__ void __launch_bounds__(128) rowdot_bf16_tc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int rows, int J, int C, int act_mode) {
    __shared__ __align__(16) uint16_t sx[64][40];
    __shared__ __align__(16) uint16_t sw[64][40];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (t0 >= rows || n_blk_base >= J) return;
    const int n_warp_base = n_blk_base + warp * 16;

    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    for (int k0 = 0; k0 < C; k0 += 32) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = threadIdx.x + pass * 128;
            const int lr = idx >> 2;
            const int lk = (idx & 3) * 8;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (t0 + lr < rows && k0 + lk < C) {
                xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(t0 + lr) * C + k0 + lk));
            }
            *reinterpret_cast<uint4*>(&sx[lr][lk]) = xv;
            uint4 wv = make_uint4(0u, 0u, 0u, 0u);
            if (n_blk_base + lr < J && k0 + lk < C) {
                wv = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(n_blk_base + lr) * C + k0 + lk));
            }
            *reinterpret_cast<uint4*>(&sw[lr][lk]) = wv;
        }
        __syncthreads();

        uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int wr = warp * 16 + nt * 8 + g;
            b_lo[nt][0] = *reinterpret_cast<const uint32_t*>(&sw[wr][2 * t]);
            b_lo[nt][1] = *reinterpret_cast<const uint32_t*>(&sw[wr][2 * t + 8]);
            b_hi[nt][0] = *reinterpret_cast<const uint32_t*>(&sw[wr][16 + 2 * t]);
            b_hi[nt][1] = *reinterpret_cast<const uint32_t*>(&sw[wr][16 + 2 * t + 8]);
        }

#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (t0 + mt * 16 >= rows) break;
            const int r0 = mt * 16 + g;
            const int r1 = r0 + 8;
            const uint32_t a_lo0 = *reinterpret_cast<const uint32_t*>(&sx[r0][2 * t]);
            const uint32_t a_lo1 = *reinterpret_cast<const uint32_t*>(&sx[r1][2 * t]);
            const uint32_t a_lo2 = *reinterpret_cast<const uint32_t*>(&sx[r0][2 * t + 8]);
            const uint32_t a_lo3 = *reinterpret_cast<const uint32_t*>(&sx[r1][2 * t + 8]);
            const uint32_t a_hi0 = *reinterpret_cast<const uint32_t*>(&sx[r0][16 + 2 * t]);
            const uint32_t a_hi1 = *reinterpret_cast<const uint32_t*>(&sx[r1][16 + 2 * t]);
            const uint32_t a_hi2 = *reinterpret_cast<const uint32_t*>(&sx[r0][16 + 2 * t + 8]);
            const uint32_t a_hi3 = *reinterpret_cast<const uint32_t*>(&sx[r1][16 + 2 * t + 8]);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                mma_bf16_m16n8k16(acc[mt][nt], a_lo0, a_lo1, a_lo2, a_lo3, b_lo[nt][0], b_lo[nt][1]);
                mma_bf16_m16n8k16(acc[mt][nt], a_hi0, a_hi1, a_hi2, a_hi3, b_hi[nt][0], b_hi[nt][1]);
            }
        }
        __syncthreads();
    }

    auto act = [act_mode](float s) -> float {
        if (act_mode == 1) return 1.0f / (1.0f + expf(-s));
        if (act_mode == 2) return bf_round(s);
        return s;
    };
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int r0 = t0 + mt * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = n_warp_base + nt * 8 + 2 * t;
            if (r0 < rows) {
                const size_t base = static_cast<size_t>(r0) * J + c0;
                if (c0 < J) {
                    const float v0 = act(acc[mt][nt][0]);
                    if (out_bf16) out_bf16[base] = to_bf(v0);
                    if (out_fp32) out_fp32[base] = v0;
                }
                if (c0 + 1 < J) {
                    const float v1 = act(acc[mt][nt][1]);
                    if (out_bf16) out_bf16[base + 1] = to_bf(v1);
                    if (out_fp32) out_fp32[base + 1] = v1;
                }
            }
            if (r1 < rows) {
                const size_t base = static_cast<size_t>(r1) * J + c0;
                if (c0 < J) {
                    const float v2 = act(acc[mt][nt][2]);
                    if (out_bf16) out_bf16[base] = to_bf(v2);
                    if (out_fp32) out_fp32[base] = v2;
                }
                if (c0 + 1 < J) {
                    const float v3 = act(acc[mt][nt][3]);
                    if (out_bf16) out_bf16[base + 1] = to_bf(v3);
                    if (out_fp32) out_fp32[base + 1] = v3;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) moe_topk_kernel(
    const float* __restrict__ scores,
    const float* __restrict__ bias,
    int32_t* __restrict__ pick,
    float* __restrict__ wts,
    int E, int K, float route_scale) {
    __shared__ float bv[8];
    __shared__ int bi[8];
    __shared__ float chosen[32];
    __shared__ int chosen_id[32];
    const size_t row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int nw = blockDim.x >> 5;

    float sel[4];
    const int per = (E + blockDim.x - 1) / blockDim.x;
    for (int i = 0; i < per && i < 4; ++i) {
        const int e = threadIdx.x + i * blockDim.x;
        sel[i] = (e < E) ? (scores[row * E + e] + (bias ? bias[e] : 0.0f)) : -INFINITY;
    }

    for (int k = 0; k < K; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
        for (int i = 0; i < per && i < 4; ++i) {
            const int e = threadIdx.x + i * blockDim.x;
            if (e < E && (sel[i] > v || (sel[i] == v && e < id))) {
                v = sel[i];
                id = e;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0) {
            bv[w] = v;
            bi[w] = id;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = bv[0];
            int mi = bi[0];
            for (int i = 1; i < nw; ++i) {
                if (bv[i] > m || (bv[i] == m && bi[i] < mi)) {
                    m = bv[i];
                    mi = bi[i];
                }
            }
            chosen_id[k] = mi;
            chosen[k] = scores[row * E + mi];
        }
        __syncthreads();
        const int got = chosen_id[k];
        if (got % blockDim.x == static_cast<int>(threadIdx.x)) {
            sel[got / blockDim.x] = -INFINITY;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int k = 0; k < K; ++k) t += chosen[k];
        for (int k = 0; k < K; ++k) {
            pick[row * K + k] = chosen_id[k];
            wts[row * K + k] = chosen[k] / (t + 1e-20f) * route_scale;
        }
    }
}

// =============================================================================
// 6. ShortConv 4-tap Batched + Residual Modes (Inkling-2-Mini causal ShortConv)
// =============================================================================
__device__ __forceinline__ void sconv_batch_body(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ state,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ dyn_taps,
    const __nv_bfloat16* __restrict__ base,
    float* __restrict__ resid,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ save,
    int rows, int heads, int C, int mode, int c) {

    float h0 = state[c];
    float h1 = state[C + c];
    float h2 = state[2 * C + c];
    const int hd = dyn_taps ? (c / (C / heads)) : 0;

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    if (dyn_taps) {
        w0 = bf_f(w[c]);
        w1 = bf_f(w[C + c]);
        w2 = bf_f(w[2 * C + c]);
        w3 = bf_f(w[3 * C + c]);
    } else {
        const __nv_bfloat16* wc = w + static_cast<size_t>(c) * 4;
        w0 = bf_f(wc[0]);
        w1 = bf_f(wc[1]);
        w2 = bf_f(wc[2]);
        w3 = bf_f(wc[3]);
    }

    for (int t = 0; t < rows; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        if (save) save[at] = x[at];
        const float xv = bf_f(x[at]);
        float y;
        if (dyn_taps) {
            const float* d = dyn_taps + (static_cast<size_t>(t) * heads + hd) * 4;
            y = (w0 + d[0]) * xv + (w1 + d[1]) * h2;
            y += (w2 + d[2]) * h1;
            y += (w3 + d[3]) * h0;
            y = (y + xv) / 3.0f;
        } else {
            y = w0 * h0 + w1 * h1;
            y += w2 * h2;
            y += w3 * xv;
            y = (y + xv) / 2.2360679774997896f;
        }

        if (mode == 0) {
            out[at] = to_bf(y);
        } else if (mode == 1) {
            resid[at] = (base ? bf_f(base[at]) : 0.0f) + bf_round(y);
        } else {
            out[at] = to_bf(resid[at] + bf_round(y));
        }

        h0 = h1;
        h1 = h2;
        h2 = xv;
    }

    state[c] = h0;
    state[C + c] = h1;
    state[2 * C + c] = h2;
}


__global__ void __launch_bounds__(128) sconv_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ state,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ dyn_taps,
    const __nv_bfloat16* __restrict__ base,
    float* __restrict__ resid,
    __nv_bfloat16* __restrict__ out,
    int rows, int heads, int C, int mode) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    sconv_batch_body(x, state, w, dyn_taps, base, resid, out, nullptr, rows, heads, C, mode, c);
}

// One launch for the per-stream ShortConv of up to 4 streams (blockIdx.y) and up to 2 tensors (blockIdx.z, e.g. K
// and V), each also saving its raw input rows (the verify rewind history). Per-channel math is sconv_batch_kernel's.
__global__ void __launch_bounds__(128) sconv_multi_kernel(SconvMultiArgs a0, SconvMultiArgs a1,
                                                          const __nv_bfloat16* __restrict__ w0,
                                                          const __nv_bfloat16* __restrict__ w1,
                                                          int heads, int C, int mode) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int s = static_cast<int>(blockIdx.y);
    const SconvMultiArgs& a = (blockIdx.z == 0) ? a0 : a1;
    const __nv_bfloat16* w = (blockIdx.z == 0) ? w0 : w1;
    sconv_batch_body(a.x[s], a.state[s], w, a.dyn[s], a.base[s], a.resid[s], a.out[s], a.save[s],
                     a.rows[s], heads, C, mode, c);
}


// 2D Parallel 4-tap causal FIR ShortConv for prefill (rows > 16): bit-exact to sconv_batch_kernel!
// Each block processes 128 channels x 16 time steps, keeping h0..h2 in registers across the 16 steps.
__global__ void __launch_bounds__(128) sconv_batch_parallel_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ state,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ dyn_taps,
    const __nv_bfloat16* __restrict__ base,
    float* __restrict__ resid,
    __nv_bfloat16* __restrict__ out,
    int rows, int heads, int C, int mode) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int t0 = static_cast<int>(blockIdx.y) * 16;
    if (t0 >= rows) return;
    const int t1 = min(rows, t0 + 16);

    const int hd = dyn_taps ? (c / (C / heads)) : 0;
    float w0, w1, w2, w3;
    if (dyn_taps) {
        w0 = bf_f(__ldg(w + c));
        w1 = bf_f(__ldg(w + C + c));
        w2 = bf_f(__ldg(w + 2 * C + c));
        w3 = bf_f(__ldg(w + 3 * C + c));
    } else {
        const __nv_bfloat16* wc = w + static_cast<size_t>(c) * 4;
        w0 = bf_f(__ldg(wc + 0));
        w1 = bf_f(__ldg(wc + 1));
        w2 = bf_f(__ldg(wc + 2));
        w3 = bf_f(__ldg(wc + 3));
    }

    // Seed exact 3-tap history (h0 = x[t0-3], h1 = x[t0-2], h2 = x[t0-1])
    float h0 = (t0 >= 3) ? bf_f(__ldg(x + static_cast<size_t>(t0 - 3) * C + c)) : __ldg(state + static_cast<size_t>(t0) * C + c);
    float h1 = (t0 >= 2) ? bf_f(__ldg(x + static_cast<size_t>(t0 - 2) * C + c)) : __ldg(state + static_cast<size_t>(t0 + 1) * C + c);
    float h2 = (t0 >= 1) ? bf_f(__ldg(x + static_cast<size_t>(t0 - 1) * C + c)) : __ldg(state + static_cast<size_t>(t0 + 2) * C + c);

    for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float xv = bf_f(__ldg(x + at));
        float y;
        if (dyn_taps) {
            const float* d = dyn_taps + (static_cast<size_t>(t) * heads + hd) * 4;
            y = (w0 + __ldg(d + 0)) * xv + (w1 + __ldg(d + 1)) * h2;
            y += (w2 + __ldg(d + 2)) * h1;
            y += (w3 + __ldg(d + 3)) * h0;
            y = (y + xv) / 3.0f;
        } else {
            y = w0 * h0 + w1 * h1;
            y += w2 * h2;
            y += w3 * xv;
            y = (y + xv) / 2.2360679774997896f;
        }

        if (mode == 0) {
            out[at] = to_bf(y);
        } else if (mode == 1) {
            resid[at] = (base ? bf_f(__ldg(base + at)) : 0.0f) + bf_round(y);
        } else {
            out[at] = to_bf(resid[at] + bf_round(y));
        }

        h0 = h1;
        h1 = h2;
        h2 = xv;
    }
}

__global__ void __launch_bounds__(128) sconv_state_update_kernel(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ state,
    int rows, int C) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    state[c] = bf_f(__ldg(x + static_cast<size_t>(rows - 3) * C + c));
    state[C + c] = bf_f(__ldg(x + static_cast<size_t>(rows - 2) * C + c));
    state[2 * C + c] = bf_f(__ldg(x + static_cast<size_t>(rows - 1) * C + c));
}

// =============================================================================
// 7. Rel-Table Prep (Decode Meta + Prefill)
// =============================================================================
__device__ __forceinline__ void rel_table_body(
    const __nv_bfloat16* __restrict__ rel_raw,
    const __nv_bfloat16* __restrict__ rel_scale,
    const __nv_bfloat16* __restrict__ rel_proj,
    __nv_bfloat16* __restrict__ rel_tab,
    int heads, int d_rel, int rel_extent,
    int is_global, float rel_clip, float floor_pos, float alpha,
    size_t rh, int pos, float* r_sh) {
    const int h = static_cast<int>(rh % heads);

    // Warp 0 clips & scales rel_raw[row, h, 0..d_rel-1]
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        float r = (lane < d_rel)
                      ? (bf_f(rel_raw[rh * d_rel + lane]) * bf_f(rel_scale[h * d_rel + lane]))
                      : 0.0f;
        const float norm = sqrtf(warp_sum(r * r));
        r *= fminf(rel_clip / (norm + 1e-6f), 1.0f);
        if (lane < d_rel) {
            const float tau = is_global
                                  ? (1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)))
                                  : 1.0f;
            const float rf = is_global ? bf_round(bf_round(r) * tau) : bf_round(r);
            r_sh[lane] = rf;
        }
    }
    __syncthreads();

    __nv_bfloat16* dst = rel_tab + rh * rel_extent;
    const int max_d = min(rel_extent, pos + 1);
    for (int d = threadIdx.x; d < max_d; d += blockDim.x) {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < d_rel) acc = __fmaf_rn(r_sh[j], bf_f(__ldg(rel_proj + j * rel_extent + d)), acc);
        }
        dst[d] = to_bf(acc);
    }
}

__global__ void __launch_bounds__(256) rel_table_kernel(
    const __nv_bfloat16* __restrict__ rel_raw,
    const __nv_bfloat16* __restrict__ rel_scale,
    const __nv_bfloat16* __restrict__ rel_proj,
    const DecodeStepMeta* __restrict__ d_meta,
    int pos0,
    __nv_bfloat16* __restrict__ rel_tab,
    int heads, int d_rel, int rel_extent,
    int is_global, float rel_clip, float floor_pos, float alpha) {
    __shared__ float r_sh[32];
    const size_t rh = blockIdx.x;
    const int row = static_cast<int>(rh / heads);
    const int pos = (d_meta ? d_meta->pos : pos0) + row;
    rel_table_body(rel_raw, rel_scale, rel_proj, rel_tab, heads, d_rel, rel_extent, is_global, rel_clip, floor_pos,
                   alpha, rh, pos, r_sh);
}

// Rel tables of all verify streams in one launch: rows are stacked per stream; each stream has its own position.
__global__ void __launch_bounds__(256) rel_table_multi_kernel(
    const __nv_bfloat16* __restrict__ rel_raw,
    const __nv_bfloat16* __restrict__ rel_scale,
    const __nv_bfloat16* __restrict__ rel_proj,
    RelMultiArgs a,
    __nv_bfloat16* __restrict__ rel_tab,
    int heads, int d_rel, int rel_extent,
    int is_global, float rel_clip, float floor_pos, float alpha) {
    __shared__ float r_sh[32];
    const size_t rh = blockIdx.x;
    const int row = static_cast<int>(rh / heads);
    int s = 0;
    while (s + 1 < a.num_streams && row >= a.row_off[s + 1]) ++s;
    const int pos = (a.meta[s] ? a.meta[s]->pos : a.pos0[s]) + (row - a.row_off[s]);
    rel_table_body(rel_raw, rel_scale, rel_proj, rel_tab, heads, d_rel, rel_extent, is_global, rel_clip, floor_pos,
                   alpha, rh, pos, r_sh);
}


// =============================================================================
// 8. Generalized k8v4/k4v4 KV Write (Two-Tier VRAM + Mapped Host RAM Global & Local SWA-1024)
// =============================================================================
__device__ __forceinline__ const uint8_t* global_kv_tok_ptr_ro(
    const uint8_t* vram_slab, const uint8_t* host_slab, int32_t vram_blocks,
    int32_t phys_blk, int visit_sub_idx, int num_global_visits,
    int tok_in_blk, size_t visit_stride, size_t tok_bytes) {
    const bool in_host = (host_slab != nullptr) && (phys_blk >= vram_blocks);
    const uint8_t* base = in_host ? host_slab : vram_slab;
    const size_t local_blk = static_cast<size_t>(in_host ? (phys_blk - vram_blocks) : phys_blk);
    return base + (local_blk * num_global_visits + visit_sub_idx) * visit_stride +
           static_cast<size_t>(tok_in_blk) * tok_bytes;
}

__device__ __forceinline__ uint8_t* global_kv_tok_ptr_rw(
    uint8_t* vram_slab, uint8_t* host_slab, int32_t vram_blocks,
    int32_t phys_blk, int visit_sub_idx, int num_global_visits,
    int tok_in_blk, size_t visit_stride, size_t tok_bytes) {
    const bool in_host = (host_slab != nullptr) && (phys_blk >= vram_blocks);
    uint8_t* base = in_host ? host_slab : vram_slab;
    const size_t local_blk = static_cast<size_t>(in_host ? (phys_blk - vram_blocks) : phys_blk);
    return base + (local_blk * num_global_visits + visit_sub_idx) * visit_stride +
           static_cast<size_t>(tok_in_blk) * tok_bytes;
}

__device__ __forceinline__ void dequant_kv4_lane(
    const uint8_t* tok_ptr, int kvh, int lane, int g_idx, int kv_heads, int k4v4,
    float& k0, float& k1, float& k2, float& k3,
    float& v0, float& v1, float& v2, float& v3) {
    if (k4v4 & 1) {
        const size_t k_scales_off = static_cast<size_t>(kv_heads) * 64;
        const size_t v_codes_off = static_cast<size_t>(kv_heads) * 72;
        const size_t v_scales_off = static_cast<size_t>(kv_heads) * 136;
        const float k_sc = __half2float(__ldg(reinterpret_cast<const __half*>(tok_ptr + k_scales_off) + kvh * 4 + g_idx));
        const uint16_t k_pack = __ldg(reinterpret_cast<const uint16_t*>(tok_ptr + kvh * 64 + lane * 2));
        k0 = static_cast<float>(static_cast<int>(k_pack & 0xfu) - 8) * k_sc;
        k1 = static_cast<float>(static_cast<int>((k_pack >> 4) & 0xfu) - 8) * k_sc;
        k2 = static_cast<float>(static_cast<int>((k_pack >> 8) & 0xfu) - 8) * k_sc;
        k3 = static_cast<float>(static_cast<int>((k_pack >> 12) & 0xfu) - 8) * k_sc;

        const float v_sc = __half2float(__ldg(reinterpret_cast<const __half*>(tok_ptr + v_scales_off) + kvh * 4 + g_idx));
        const uint16_t v_pack = __ldg(reinterpret_cast<const uint16_t*>(tok_ptr + v_codes_off + kvh * 64 + lane * 2));
        v0 = static_cast<float>(static_cast<int>(v_pack & 0xfu) - 8) * v_sc;
        v1 = static_cast<float>(static_cast<int>((v_pack >> 4) & 0xfu) - 8) * v_sc;
        v2 = static_cast<float>(static_cast<int>((v_pack >> 8) & 0xfu) - 8) * v_sc;
        v3 = static_cast<float>(static_cast<int>((v_pack >> 12) & 0xfu) - 8) * v_sc;
    } else {
        const size_t k_scales_off = static_cast<size_t>(kv_heads) * 128;
        const size_t v_codes_off = static_cast<size_t>(kv_heads) * 136;
        const size_t v_scales_off = static_cast<size_t>(kv_heads) * 200;
        const float k_sc = __half2float(__ldg(reinterpret_cast<const __half*>(tok_ptr + k_scales_off) + kvh * 4 + g_idx));
        const uint32_t k_pack = __ldg(reinterpret_cast<const uint32_t*>(tok_ptr + kvh * 128 + lane * 4));
        k0 = static_cast<float>(static_cast<int8_t>(k_pack & 0xffu)) * k_sc;
        k1 = static_cast<float>(static_cast<int8_t>((k_pack >> 8) & 0xffu)) * k_sc;
        k2 = static_cast<float>(static_cast<int8_t>((k_pack >> 16) & 0xffu)) * k_sc;
        k3 = static_cast<float>(static_cast<int8_t>((k_pack >> 24) & 0xffu)) * k_sc;

        const float v_sc = __half2float(__ldg(reinterpret_cast<const __half*>(tok_ptr + v_scales_off) + kvh * 4 + g_idx));
        const uint16_t v_pack = __ldg(reinterpret_cast<const uint16_t*>(tok_ptr + v_codes_off + kvh * 64 + lane * 2));
        v0 = static_cast<float>(static_cast<int>(v_pack & 0xfu) - 8) * v_sc;
        v1 = static_cast<float>(static_cast<int>((v_pack >> 4) & 0xfu) - 8) * v_sc;
        v2 = static_cast<float>(static_cast<int>((v_pack >> 8) & 0xfu) - 8) * v_sc;
        v3 = static_cast<float>(static_cast<int>((v_pack >> 12) & 0xfu) - 8) * v_sc;
    }
}

// ---- Global k3v3 (kv code bit 1): 3-bit K/V codes + E4M3 group-32 scales, 104 B per head per token ----
// Token layout (H = kv_heads): [K lo2 H*32][K hi1 H*16][V lo2 H*32][V hi1 H*16][K sc H*4][V sc H*4].
// Lane l owns dims 4l..4l+3: lo2 byte l (2 bits per dim), hi1 nibble (l & 1) of byte l/2.
// Code c in 0..7 decodes to (c - 3.5) * scale (8 symmetric levels); scale = amax / 3.5 rounded UP to E4M3.
__device__ __forceinline__ size_t kv_tok_bytes(int code, bool is_global, int kv_heads) {
    if (is_global && (code & 2)) return static_cast<size_t>(kv_heads) * 104;
    return static_cast<size_t>(kv_heads) * ((code & 1) ? 144 : 208);
}

// Randomized Hadamard rotation of one 128-dim head held as 4 dims per lane (lane l owns dims 4l..4l+3).
// Forward: x -> H (D x); inverse: y -> D (H y). H = normalized Walsh-Hadamard (self-inverse), D = fixed +-1 signs.
// Spreads per-channel outliers over all dims before 3-bit quantization. Needs all 32 lanes active.
__device__ __forceinline__ float kv_rot_sign(int d) {
    return ((static_cast<uint32_t>(d) * 0x9E3779B1u) & 0x80000000u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void wht128_lane(float& a0, float& a1, float& a2, float& a3, int lane) {
    const float s0 = a0 + a1, d0 = a0 - a1, s1 = a2 + a3, d1 = a2 - a3;
    a0 = s0 + s1; a1 = d0 + d1; a2 = s0 - s1; a3 = d0 - d1;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, a0, m);
        const float p1 = __shfl_xor_sync(0xffffffffu, a1, m);
        const float p2 = __shfl_xor_sync(0xffffffffu, a2, m);
        const float p3 = __shfl_xor_sync(0xffffffffu, a3, m);
        const bool hi = (lane & m) != 0;
        a0 = hi ? (p0 - a0) : (a0 + p0);
        a1 = hi ? (p1 - a1) : (a1 + p1);
        a2 = hi ? (p2 - a2) : (a2 + p2);
        a3 = hi ? (p3 - a3) : (a3 + p3);
    }
    const float r = 0.08838834764831845f;  // 1 / sqrt(128)
    a0 *= r; a1 *= r; a2 *= r; a3 *= r;
}

__device__ __forceinline__ void kv_rotate_fwd(float* x, int lane) {
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= kv_rot_sign(lane * 4 + i);
    wht128_lane(x[0], x[1], x[2], x[3], lane);
}

__device__ __forceinline__ void kv_rotate_inv(float& a0, float& a1, float& a2, float& a3, int lane) {
    wht128_lane(a0, a1, a2, a3, lane);
    a0 *= kv_rot_sign(lane * 4 + 0);
    a1 *= kv_rot_sign(lane * 4 + 1);
    a2 *= kv_rot_sign(lane * 4 + 2);
    a3 *= kv_rot_sign(lane * 4 + 3);
}

// Inverse rotation of the m16n8k16 output fragments of one warp (rows g and g + 8):
// acc[n][2i + e] holds dim d = 8n + 2t + e of row i (t = lane & 3). Local bits (e, n) in registers,
// bits of t across the lane quad. Must be called by all 32 lanes.
__device__ __forceinline__ void tc_rows_rotate_inv(float (&acc)[16][4], int lane) {
    const int t = lane & 3;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float v[32];
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            v[2 * n] = acc[n][2 * i];
            v[2 * n + 1] = acc[n][2 * i + 1];
        }
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if ((j & h) == 0) {
                    const float a = v[j], b = v[j + h];
                    v[j] = a + b;
                    v[j + h] = a - b;
                }
            }
        }
#pragma unroll
        for (int m = 1; m <= 2; m <<= 1) {
            const bool hi = (lane & m) != 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float p = __shfl_xor_sync(0xffffffffu, v[j], m);
                v[j] = hi ? (p - v[j]) : (v[j] + p);
            }
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                acc[n][2 * i + e] = v[2 * n + e] * 0.08838834764831845f * kv_rot_sign(8 * n + 2 * t + e);
            }
        }
    }
}

__device__ __forceinline__ float e4m3_pos_decode(uint32_t b) {
    const uint32_t e = (b >> 3) & 15u;
    const uint32_t m = b & 7u;
    return e ? __int_as_float(static_cast<int>(((e + 120u) << 23) | (m << 20)))
             : static_cast<float>(m) * 0.001953125f;
}

// Smallest positive E4M3 code whose value is >= x (so x / scale never exceeds the top level).
__device__ __forceinline__ uint32_t e4m3_pos_encode_up(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x <= 0.013671875f) {  // subnormal range: m * 2^-9, m = 1..7
        const float m = ceilf(x * 512.0f);
        return (m >= 8.0f) ? 8u : static_cast<uint32_t>(m);
    }
    int ex = 0;
    const float f = frexpf(x, &ex);           // x = f * 2^ex, f in [0.5, 1)
    int e = ex - 1;                            // x = (2f) * 2^e
    int m = static_cast<int>(ceilf((2.0f * f - 1.0f) * 8.0f));
    if (m >= 8) { m = 0; e += 1; }
    int eb = e + 7;
    if (eb < 1) { eb = 1; m = 0; }
    if (eb > 15 || (eb == 15 && m > 6)) return 0x7Eu;  // max finite 448
    return (static_cast<uint32_t>(eb) << 3) | static_cast<uint32_t>(m);
}

__device__ __forceinline__ void quant3_store(float x0, float x1, float x2, float x3, float amax,
                                             uint8_t* lo_dst, uint8_t* hi_dst, uint8_t* sc_dst, int lane) {
    const uint32_t sc_code = e4m3_pos_encode_up(amax * (1.0f / 3.5f));
    const float sc = e4m3_pos_decode(sc_code);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const int c0 = max(0, min(7, __float2int_rn(x0 * inv + 3.5f)));
    const int c1 = max(0, min(7, __float2int_rn(x1 * inv + 3.5f)));
    const int c2 = max(0, min(7, __float2int_rn(x2 * inv + 3.5f)));
    const int c3 = max(0, min(7, __float2int_rn(x3 * inv + 3.5f)));
    lo_dst[lane] = static_cast<uint8_t>((c0 & 3) | ((c1 & 3) << 2) | ((c2 & 3) << 4) | ((c3 & 3) << 6));
    const uint32_t hi = static_cast<uint32_t>((c0 >> 2) | ((c1 >> 2) << 1) | ((c2 >> 2) << 2) | ((c3 >> 2) << 3));
    const uint32_t hi_odd = __shfl_xor_sync(0xffffffffu, hi, 1);
    if ((lane & 1) == 0) hi_dst[lane >> 1] = static_cast<uint8_t>(hi | (hi_odd << 4));
    if ((lane & 7) == 0) sc_dst[lane >> 3] = static_cast<uint8_t>(sc_code);
}

__device__ __forceinline__ void write_k3v3_token_head(
    const __nv_bfloat16* k_raw_row,
    const __nv_bfloat16* v_raw_row,
    uint8_t* tok_ptr,
    int h, int kv_heads, float qk_clip, float eps) {
    const int lane = threadIdx.x;
    const size_t H = static_cast<size_t>(kv_heads);

    float kv[4];
    float k_ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kv[i] = bf_f(k_raw_row[h * 128 + lane * 4 + i]);
        k_ss = __fmaf_rn(kv[i], kv[i], k_ss);
    }
    const float k_norm = sqrtf(warp_sum(k_ss));
    const float k_fac = fminf(qk_clip / (k_norm + 1e-6f), 1.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) kv[i] *= k_fac;
    kv_rotate_fwd(kv, lane);
    float k_amax = fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])), fmaxf(fabsf(kv[2]), fabsf(kv[3])));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffu, k_amax, o));
    quant3_store(kv[0], kv[1], kv[2], kv[3], k_amax,
                 tok_ptr + h * 32, tok_ptr + H * 32 + h * 16, tok_ptr + H * 96 + h * 4, lane);

    float vv[4];
    float v_ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vv[i] = bf_f(v_raw_row[h * 128 + lane * 4 + i]);
        v_ss = __fmaf_rn(vv[i], vv[i], v_ss);
    }
    const float v_r = rsqrtf(warp_sum(v_ss) * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) vv[i] *= v_r;
    kv_rotate_fwd(vv, lane);
    float v_amax = fmaxf(fmaxf(fabsf(vv[0]), fabsf(vv[1])), fmaxf(fabsf(vv[2]), fabsf(vv[3])));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffu, v_amax, o));
    quant3_store(vv[0], vv[1], vv[2], vv[3], v_amax,
                 tok_ptr + H * 48 + h * 32, tok_ptr + H * 80 + h * 16, tok_ptr + H * 100 + h * 4, lane);
}

// ROT_DOMAIN = true: return K/V in the rotated domain (the caller rotates q and un-rotates the output once,
// which is exact in math because the rotation is orthogonal); false: un-rotate every key here.
template <bool ROT_DOMAIN>
__device__ __forceinline__ void dequant_k3v3_lane(
    const uint8_t* tok_ptr, int kvh, int lane, int g_idx, int kv_heads,
    float& k0, float& k1, float& k2, float& k3,
    float& v0, float& v1, float& v2, float& v3) {
    const size_t H = static_cast<size_t>(kv_heads);
    const float k_sc = e4m3_pos_decode(__ldg(tok_ptr + H * 96 + kvh * 4 + g_idx));
    const uint32_t k_lo = __ldg(tok_ptr + kvh * 32 + lane);
    const uint32_t k_hi = (static_cast<uint32_t>(__ldg(tok_ptr + H * 32 + kvh * 16 + (lane >> 1))) >> ((lane & 1) * 4)) & 0xfu;
    k0 = (static_cast<float>((k_lo & 3u) | ((k_hi & 1u) << 2)) - 3.5f) * k_sc;
    k1 = (static_cast<float>(((k_lo >> 2) & 3u) | (((k_hi >> 1) & 1u) << 2)) - 3.5f) * k_sc;
    k2 = (static_cast<float>(((k_lo >> 4) & 3u) | (((k_hi >> 2) & 1u) << 2)) - 3.5f) * k_sc;
    k3 = (static_cast<float>(((k_lo >> 6) & 3u) | (((k_hi >> 3) & 1u) << 2)) - 3.5f) * k_sc;
    const float v_sc = e4m3_pos_decode(__ldg(tok_ptr + H * 100 + kvh * 4 + g_idx));
    const uint32_t v_lo = __ldg(tok_ptr + H * 48 + kvh * 32 + lane);
    const uint32_t v_hi = (static_cast<uint32_t>(__ldg(tok_ptr + H * 80 + kvh * 16 + (lane >> 1))) >> ((lane & 1) * 4)) & 0xfu;
    v0 = (static_cast<float>((v_lo & 3u) | ((v_hi & 1u) << 2)) - 3.5f) * v_sc;
    v1 = (static_cast<float>(((v_lo >> 2) & 3u) | (((v_hi >> 1) & 1u) << 2)) - 3.5f) * v_sc;
    v2 = (static_cast<float>(((v_lo >> 4) & 3u) | (((v_hi >> 2) & 1u) << 2)) - 3.5f) * v_sc;
    v3 = (static_cast<float>(((v_lo >> 6) & 3u) | (((v_hi >> 3) & 1u) << 2)) - 3.5f) * v_sc;
    if (!ROT_DOMAIN) {
        kv_rotate_inv(k0, k1, k2, k3, lane);
        kv_rotate_inv(v0, v1, v2, v3, lane);
    }
}

template <bool IS_GLOBAL, bool ROT_DOMAIN = false>
__device__ __forceinline__ void dequant_kv_any(
    const uint8_t* tok_ptr, int kvh, int lane, int g_idx, int kv_heads, int code,
    float& k0, float& k1, float& k2, float& k3,
    float& v0, float& v1, float& v2, float& v3) {
    if (IS_GLOBAL && (code & 2)) {
        dequant_k3v3_lane<ROT_DOMAIN>(tok_ptr, kvh, lane, g_idx, kv_heads, k0, k1, k2, k3, v0, v1, v2, v3);
    } else {
        dequant_kv4_lane(tok_ptr, kvh, lane, g_idx, kv_heads, code, k0, k1, k2, k3, v0, v1, v2, v3);
    }
}

__device__ __forceinline__ void write_k8v4_token_head(
    const __nv_bfloat16* k_raw_row,
    const __nv_bfloat16* v_raw_row,
    uint8_t* tok_ptr,
    int h, int kv_heads, float qk_clip, float eps, int k4v4) {
    const int lane = threadIdx.x;
    const size_t k_scales_off = static_cast<size_t>(kv_heads) * ((k4v4 & 1) ? 64 : 128);
    const size_t v_codes_off = static_cast<size_t>(kv_heads) * ((k4v4 & 1) ? 72 : 136);
    const size_t v_scales_off = static_cast<size_t>(kv_heads) * ((k4v4 & 1) ? 136 : 200);

    float kv[4];
    float k_ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kv[i] = bf_f(k_raw_row[h * 128 + lane * 4 + i]);
        k_ss = __fmaf_rn(kv[i], kv[i], k_ss);
    }
    const float k_norm = sqrtf(warp_sum(k_ss));
    const float k_fac = fminf(qk_clip / (k_norm + 1e-6f), 1.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) kv[i] *= k_fac;

    float k_amax = fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])), fmaxf(fabsf(kv[2]), fabsf(kv[3])));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffu, k_amax, o));
    if (k4v4 & 1) {
        const __half k_sc_h = __float2half_rn(k_amax / 7.0f);
        const float k_sc = __half2float(k_sc_h);
        const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
        uint8_t* k_dst = tok_ptr + h * 64 + lane * 2;
        const int q0 = max(-7, min(7, __float2int_rn(kv[0] * k_inv))) + 8;
        const int q1 = max(-7, min(7, __float2int_rn(kv[1] * k_inv))) + 8;
        const int q2 = max(-7, min(7, __float2int_rn(kv[2] * k_inv))) + 8;
        const int q3 = max(-7, min(7, __float2int_rn(kv[3] * k_inv))) + 8;
        k_dst[0] = static_cast<uint8_t>((q0 & 0xf) | ((q1 & 0xf) << 4));
        k_dst[1] = static_cast<uint8_t>((q2 & 0xf) | ((q3 & 0xf) << 4));
        if ((lane & 7) == 0) {
            reinterpret_cast<__half*>(tok_ptr + k_scales_off)[h * 4 + (lane >> 3)] = k_sc_h;
        }
    } else {
        const __half k_sc_h = __float2half_rn(k_amax / 127.0f);
        const float k_sc = __half2float(k_sc_h);
        const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
        int8_t* k_dst = reinterpret_cast<int8_t*>(tok_ptr) + h * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q = max(-127, min(127, __float2int_rn(kv[i] * k_inv)));
            k_dst[i] = static_cast<int8_t>(q);
        }
        if ((lane & 7) == 0) {
            reinterpret_cast<__half*>(tok_ptr + k_scales_off)[h * 4 + (lane >> 3)] = k_sc_h;
        }
    }

    float vv[4];
    float v_ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vv[i] = bf_f(v_raw_row[h * 128 + lane * 4 + i]);
        v_ss = __fmaf_rn(vv[i], vv[i], v_ss);
    }
    const float v_r = rsqrtf(warp_sum(v_ss) * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) vv[i] *= v_r;

    float v_amax = fmaxf(fmaxf(fabsf(vv[0]), fabsf(vv[1])), fmaxf(fabsf(vv[2]), fabsf(vv[3])));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffu, v_amax, o));
    const __half v_sc_h = __float2half_rn(v_amax / 7.0f);
    const float v_sc = __half2float(v_sc_h);
    const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;

    uint8_t* v_dst = tok_ptr + v_codes_off + h * 64 + lane * 2;
    const int q0 = max(-7, min(7, __float2int_rn(vv[0] * v_inv))) + 8;
    const int q1 = max(-7, min(7, __float2int_rn(vv[1] * v_inv))) + 8;
    const int q2 = max(-7, min(7, __float2int_rn(vv[2] * v_inv))) + 8;
    const int q3 = max(-7, min(7, __float2int_rn(vv[3] * v_inv))) + 8;
    v_dst[0] = static_cast<uint8_t>((q0 & 0xf) | ((q1 & 0xf) << 4));
    v_dst[1] = static_cast<uint8_t>((q2 & 0xf) | ((q3 & 0xf) << 4));
    if ((lane & 7) == 0) {
        reinterpret_cast<__half*>(tok_ptr + v_scales_off)[h * 4 + (lane >> 3)] = v_sc_h;
    }
}

__global__ void __launch_bounds__(32) kv_write_paged_k8v4_gen_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    uint8_t* __restrict__ global_kv_slab,
    uint8_t* __restrict__ host_kv_slab,
    int32_t vram_blocks,
    const int32_t* __restrict__ block_table,
    const DecodeStepMeta* __restrict__ d_meta,
    int pos0, int global_visit_idx, int num_global_visits,
    int kv_heads, float qk_clip, float eps, int k4v4) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (h >= kv_heads) return;

    const int pos = (d_meta ? d_meta->pos : pos0) + row;
    const int blk_idx = pos >> 4;
    const int tok_in_blk = pos & 15;
    const int32_t phys_blk = block_table[blk_idx];
    const size_t tok_bytes = kv_tok_bytes(k4v4, true, kv_heads);
    const size_t visit_stride = 16ULL * tok_bytes;

    uint8_t* tok_ptr = global_kv_tok_ptr_rw(
        global_kv_slab, host_kv_slab, vram_blocks, phys_blk,
        global_visit_idx, num_global_visits, tok_in_blk, visit_stride, tok_bytes);

    const size_t row_off = static_cast<size_t>(row) * kv_heads * 128;
    if (k4v4 & 2) {
        write_k3v3_token_head(k_raw + row_off, v_raw + row_off, tok_ptr, h, kv_heads, qk_clip, eps);
    } else {
        write_k8v4_token_head(k_raw + row_off, v_raw + row_off, tok_ptr, h, kv_heads, qk_clip, eps, k4v4);
    }
}

__global__ void __launch_bounds__(32) kv_write_swa_k8v4_gen_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    uint8_t* __restrict__ swa_rings_vram,
    const DecodeStepMeta* __restrict__ d_meta,
    int pos0, int local_visit_idx, int window,
    int kv_heads, float qk_clip, float eps, int k4v4) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (h >= kv_heads) return;

    const int pos = (d_meta ? d_meta->pos : pos0) + row;
    const int slot = pos % window;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((k4v4 & 1) ? 144 : 208);
    uint8_t* tok_ptr = swa_rings_vram +
                       (static_cast<size_t>(local_visit_idx) * window + slot) * tok_bytes;

    const size_t row_off = static_cast<size_t>(row) * kv_heads * 128;
    write_k8v4_token_head(k_raw + row_off, v_raw + row_off, tok_ptr, h, kv_heads, qk_clip, eps, k4v4);
}

__global__ void __launch_bounds__(32) kv_write_linear_k8v4_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    uint8_t* __restrict__ linear_kv_buf,
    int kv_heads, float qk_clip, float eps, int k4v4) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (h >= kv_heads) return;

    const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((k4v4 & 1) ? 144 : 208);
    uint8_t* tok_ptr = linear_kv_buf + static_cast<size_t>(row) * tok_bytes;
    const size_t row_off = static_cast<size_t>(row) * kv_heads * 128;
    write_k8v4_token_head(k_raw + row_off, v_raw + row_off, tok_ptr, h, kv_heads, qk_clip, eps, k4v4);
}

__global__ void __launch_bounds__(256) swa_commit_chunk_k8v4_kernel(
    const uint8_t* __restrict__ linear_kv_buf,
    uint8_t* __restrict__ swa_rings_vram,
    int pos0, int start_r, int count_r,
    int local_visit_idx, int window, int kv_heads, int k4v4,
    const DecodeStepMeta* __restrict__ d_meta) {
    const int idx_r = static_cast<int>(blockIdx.y);
    if (idx_r >= count_r) return;
    const int r = start_r + idx_r;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((k4v4 & 1) ? 144 : 208);
    const int words = static_cast<int>(tok_bytes / 16);
    const int w = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (w >= words) return;

    const int eff_pos0 = d_meta ? d_meta->pos : pos0;
    const int slot = (eff_pos0 + r) % window;
    const uint4* src = reinterpret_cast<const uint4*>(linear_kv_buf + static_cast<size_t>(r) * tok_bytes);
    uint4* dst = reinterpret_cast<uint4*>(swa_rings_vram +
                                          (static_cast<size_t>(local_visit_idx) * window + slot) * tok_bytes);
    dst[w] = src[w];
}

// =============================================================================
// 9. CUDA-Graph-Safe Split-K Decode Attention (Global Paged & Local SWA-1024)
// =============================================================================
template <bool IS_GLOBAL, int G>
__global__ void __launch_bounds__(128) attn_k8v4_decode_meta_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const uint8_t* __restrict__ kv_base,
    const uint8_t* __restrict__ host_kv_slab,
    int32_t vram_blocks,
    const int32_t* __restrict__ block_table,
    const DecodeStepMeta* __restrict__ d_meta,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int num_splits, int visit_sub_idx, int num_global_visits, int window,
    int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, int k4v4) {
    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int seq_len = d_meta->seq_len;
    const int pos = seq_len - 1;
    const int range_lo = IS_GLOBAL ? 0 : max(0, seq_len - window);
    const int range_len = seq_len - range_lo;
    const int chunk = (range_len + num_splits - 1) / num_splits;
    const int t_lo = range_lo + split * chunk;
    const int t_hi = min(seq_len, t_lo + chunk);

    const float tau = IS_GLOBAL
                          ? (1.0f + alpha * logf(fmaxf(static_cast<float>(seq_len) / floor_pos, 1.0f)))
                          : 1.0f;
    const float attn_scale = rsqrtf(128.0f);

    float qv[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int h = kvh * G + g;
        float q_ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[g][i] = bf_f(__ldg(q_raw + h * 128 + lane * 4 + i)) *
                       bf_f(__ldg(q_scale + h * 128 + lane * 4 + i));
            q_ss = __fmaf_rn(qv[g][i], qv[g][i], q_ss);
        }
        const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float qc = bf_round(qv[g][i] * q_fac);
            qv[g][i] = (IS_GLOBAL ? bf_round(qc * tau) : qc) * attn_scale;
        }
    }
    // Global k3v3: keys are stored rotated; rotate q once instead of un-rotating every key.
    const bool rot_dom = IS_GLOBAL && (k4v4 & 2);
    if (rot_dom) {
#pragma unroll
        for (int g = 0; g < G; ++g) kv_rotate_fwd(qv[g], lane);
    }

    float m_w[G];
    float l_w[G];
    float o_w[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_w[g] = -INFINITY;
        l_w[g] = 0.0f;
        o_w[g][0] = o_w[g][1] = o_w[g][2] = o_w[g][3] = 0.0f;
    }

    const int g_idx = lane >> 3;
    const size_t tok_bytes = kv_tok_bytes(k4v4, IS_GLOBAL, kv_heads);
    const size_t visit_stride = 16ULL * tok_bytes;

    for (int kp = t_lo + warp; kp < t_hi; kp += 4) {
        const uint8_t* tok_ptr;
        if constexpr (IS_GLOBAL) {
            const int blk_idx = kp >> 4;
            const int tok_in_blk = kp & 15;
            const int32_t phys_blk = __ldg(block_table + blk_idx);
            tok_ptr = global_kv_tok_ptr_ro(
                kv_base, host_kv_slab, vram_blocks, phys_blk,
                visit_sub_idx, num_global_visits, tok_in_blk, visit_stride, tok_bytes);
        } else {
            const int slot = kp % window;
            tok_ptr = kv_base + (static_cast<size_t>(visit_sub_idx) * window + slot) * tok_bytes;
        }

        float k0, k1, k2, k3, v0, v1, v2, v3;
        dequant_kv_any<IS_GLOBAL, IS_GLOBAL>(tok_ptr, kvh, lane, g_idx, kv_heads, k4v4, k0, k1, k2, k3, v0, v1, v2, v3);

        const int dist = pos - kp;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float dot = __fmaf_rn(qv[g][0], k0, __fmaf_rn(qv[g][1], k1, __fmaf_rn(qv[g][2], k2, qv[g][3] * k3)));
            float score = warp_sum(dot);
            if (rel_tab && dist < rel_extent) {
                score += bf_f(__ldg(rel_tab + static_cast<size_t>(kvh * G + g) * rel_extent + dist));
            }
            const float m_new = fmaxf(m_w[g], score);
            const float a = (l_w[g] > 0.0f) ? expf(m_w[g] - m_new) : 0.0f;
            const float b = expf(score - m_new);
            l_w[g] = l_w[g] * a + b;
            m_w[g] = m_new;
            o_w[g][0] = __fmaf_rn(b, v0, o_w[g][0] * a);
            o_w[g][1] = __fmaf_rn(b, v1, o_w[g][1] * a);
            o_w[g][2] = __fmaf_rn(b, v2, o_w[g][2] * a);
            o_w[g][3] = __fmaf_rn(b, v3, o_w[g][3] * a);
        }
    }

    __shared__ float sm_m[G][4];
    __shared__ float sm_l[G][4];
    __shared__ float sm_o[G][4][128];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) {
            sm_m[g][warp] = m_w[g];
            sm_l[g][warp] = l_w[g];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) sm_o[g][warp][lane * 4 + i] = o_w[g][i];
    }
    __syncthreads();

    for (int g = warp; g < G; g += 4) {
        const int h = kvh * G + g;
        float mf = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[g][w] > 0.0f) mf = fmaxf(mf, sm_m[g][w]);
        }
        float lf = 0.0f;
        float wf[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            wf[w] = (sm_l[g][w] > 0.0f) ? expf(sm_m[g][w] - mf) : 0.0f;
            lf += sm_l[g][w] * wf[w];
        }
        const size_t idx = static_cast<size_t>(h) * kAttnMaxSplits + split;
        if (lane == 0) part_ml[idx] = make_float2(mf, lf);
        float* dst_o = part_o + idx * 128;
        float acc4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            float acc = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) acc = __fmaf_rn(sm_o[g][w][d], wf[w], acc);
            acc4[i] = acc;
        }
        if (rot_dom) kv_rotate_inv(acc4[0], acc4[1], acc4[2], acc4[3], lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst_o[lane * 4 + i] = acc4[i];
    }
}

__global__ void __launch_bounds__(128) attn_k8v4_merge_meta_kernel(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int num_splits) {
    const int h = static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;
    const float sk = bf_f(__ldg(sink + h));

    float mf = sk;
    float2 ml[kAttnMaxSplits];
    for (int s = 0; s < num_splits; ++s) {
        ml[s] = __ldg(part_ml + static_cast<size_t>(h) * kAttnMaxSplits + s);
        if (ml[s].y > 0.0f) mf = fmaxf(mf, ml[s].x);
    }
    float denom = expf(sk - mf);
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        if (ml[s].y > 0.0f) {
            const float w = expf(ml[s].x - mf);
            denom += ml[s].y * w;
            acc = __fmaf_rn(__ldg(part_o + (static_cast<size_t>(h) * kAttnMaxSplits + s) * 128 + d), w, acc);
        }
    }
    const float y = acc / denom;
    const float gv = bf_f(__ldg(gate + h * 128 + d));
    out[h * 128 + d] = to_bf(y * (1.0f / (1.0f + expf(-gv))));
}

// =============================================================================
// 10. Batched Prefill Attention (Global Paged & Local SWA-1024, Shared KV Tile)
// =============================================================================
template <bool IS_GLOBAL, int G>
__device__ __forceinline__ void attn_k8v4_prefill_body(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ kv_base,
    const uint8_t* __restrict__ host_kv_slab,
    int32_t vram_blocks,
    const int32_t* __restrict__ block_table,
    const uint8_t* __restrict__ swa_chunk_kv,
    __nv_bfloat16* __restrict__ out,
    int pos0, int rows,
    int visit_sub_idx, int num_global_visits, int window,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, int k4v4,
    const DecodeStepMeta* __restrict__ d_meta, int bx, int by) {
    constexpr int kTileK = 16;
    __shared__ float sm_k[kTileK][128];
    __shared__ float sm_v[kTileK][128];

    const int eff_pos0 = d_meta ? d_meta->pos : pos0;
    const int r0 = bx * 8;
    const int kvh = by;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = r0 + warp;
    const bool valid_row = (row < rows);
    const int pos = eff_pos0 + row;
    const int row_lo = IS_GLOBAL ? 0 : max(0, pos - window + 1);

    const int blk_lo = IS_GLOBAL ? 0 : max(0, eff_pos0 + r0 - window + 1);
    const int blk_hi = eff_pos0 + min(r0 + 7, rows - 1);

    const float tau = (IS_GLOBAL && valid_row)
                          ? (1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)))
                          : 1.0f;
    const float attn_scale = rsqrtf(128.0f);

    float qv[G][4];
    float m_w[G];
    float l_w[G];
    float o_w[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_w[g] = -INFINITY;
        l_w[g] = 0.0f;
        o_w[g][0] = o_w[g][1] = o_w[g][2] = o_w[g][3] = 0.0f;
        if (valid_row) {
            const int h = kvh * G + g;
            const __nv_bfloat16* qr = q_raw + (static_cast<size_t>(row) * heads + h) * 128;
            float q_ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[g][i] = bf_f(__ldg(qr + lane * 4 + i)) * bf_f(__ldg(q_scale + h * 128 + lane * 4 + i));
                q_ss = __fmaf_rn(qv[g][i], qv[g][i], q_ss);
            }
            const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qc = bf_round(qv[g][i] * q_fac);
                qv[g][i] = (IS_GLOBAL ? bf_round(qc * tau) : qc) * attn_scale;
            }
        }
    }

    const int g_idx = lane >> 3;
    const size_t tok_bytes = kv_tok_bytes(k4v4, IS_GLOBAL, kv_heads);
    const size_t visit_stride = 16ULL * tok_bytes;

    for (int kt = blk_lo; kt <= blk_hi; kt += kTileK) {
        // 8 warps collaboratively load up to 16 K/V tokens into shared memory (2 tokens per warp)
        for (int t = warp; t < kTileK; t += 8) {
            const int kp = kt + t;
            if (kp <= blk_hi) {
                const uint8_t* tok_ptr;
                if constexpr (IS_GLOBAL) {
                    const int blk_idx = kp >> 4;
                    const int tok_in_blk = kp & 15;
                    const int32_t phys_blk = __ldg(block_table + blk_idx);
                    tok_ptr = global_kv_tok_ptr_ro(
                        kv_base, host_kv_slab, vram_blocks, phys_blk,
                        visit_sub_idx, num_global_visits, tok_in_blk, visit_stride, tok_bytes);
                } else if (swa_chunk_kv && kp >= eff_pos0) {
                    tok_ptr = swa_chunk_kv + static_cast<size_t>(kp - eff_pos0) * tok_bytes;
                } else {
                    const int slot = kp % window;
                    tok_ptr = kv_base + (static_cast<size_t>(visit_sub_idx) * window + slot) * tok_bytes;
                }
                float k0, k1, k2, k3, v0, v1, v2, v3;
                dequant_kv_any<IS_GLOBAL>(tok_ptr, kvh, lane, g_idx, kv_heads, k4v4, k0, k1, k2, k3, v0, v1, v2, v3);
                sm_k[t][lane * 4 + 0] = k0;
                sm_k[t][lane * 4 + 1] = k1;
                sm_k[t][lane * 4 + 2] = k2;
                sm_k[t][lane * 4 + 3] = k3;
                sm_v[t][lane * 4 + 0] = v0;
                sm_v[t][lane * 4 + 1] = v1;
                sm_v[t][lane * 4 + 2] = v2;
                sm_v[t][lane * 4 + 3] = v3;
            }
        }
        __syncthreads();

        if (valid_row) {
            const int t_max = min(kTileK, blk_hi - kt + 1);
            for (int t = 0; t < t_max; ++t) {
                const int kp = kt + t;
                if (kp < row_lo || kp > pos) continue;
                const float4 kv4 = *reinterpret_cast<const float4*>(&sm_k[t][lane * 4]);
                const float4 vv4 = *reinterpret_cast<const float4*>(&sm_v[t][lane * 4]);
                const int dist = pos - kp;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float dot = __fmaf_rn(qv[g][0], kv4.x,
                                          __fmaf_rn(qv[g][1], kv4.y,
                                                    __fmaf_rn(qv[g][2], kv4.z, qv[g][3] * kv4.w)));
                    float score = warp_sum(dot);
                    if (rel_tab && dist < rel_extent) {
                        const size_t rh = static_cast<size_t>(row) * heads + kvh * G + g;
                        score += bf_f(__ldg(rel_tab + rh * rel_extent + dist));
                    }
                    const float m_new = fmaxf(m_w[g], score);
                    const float a = (l_w[g] > 0.0f) ? expf(m_w[g] - m_new) : 0.0f;
                    const float b = expf(score - m_new);
                    l_w[g] = l_w[g] * a + b;
                    m_w[g] = m_new;
                    o_w[g][0] = __fmaf_rn(b, vv4.x, o_w[g][0] * a);
                    o_w[g][1] = __fmaf_rn(b, vv4.y, o_w[g][1] * a);
                    o_w[g][2] = __fmaf_rn(b, vv4.z, o_w[g][2] * a);
                    o_w[g][3] = __fmaf_rn(b, vv4.w, o_w[g][3] * a);
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int h = kvh * G + g;
            const size_t rh = static_cast<size_t>(row) * heads + h;
            const float sk = bf_f(__ldg(sink + rh));
            const float mf = (l_w[g] > 0.0f) ? fmaxf(m_w[g], sk) : sk;
            const float a = (l_w[g] > 0.0f) ? expf(m_w[g] - mf) : 0.0f;
            const float denom = l_w[g] * a + expf(sk - mf);
            const __nv_bfloat16* gr = gate + rh * 128;
            __nv_bfloat16* dst = out + rh * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float y = (o_w[g][i] * a) / denom;
                const float gv = bf_f(__ldg(gr + lane * 4 + i));
                dst[lane * 4 + i] = to_bf(y * (1.0f / (1.0f + expf(-gv))));
            }
        }
    }
}

template <bool IS_GLOBAL, int G>
__global__ void __launch_bounds__(256) attn_k8v4_prefill_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ kv_base,
    const uint8_t* __restrict__ host_kv_slab,
    int32_t vram_blocks,
    const int32_t* __restrict__ block_table,
    const uint8_t* __restrict__ swa_chunk_kv,
    __nv_bfloat16* __restrict__ out,
    int pos0, int rows,
    int visit_sub_idx, int num_global_visits, int window,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, int k4v4,
    const DecodeStepMeta* __restrict__ d_meta) {
    attn_k8v4_prefill_body<IS_GLOBAL, G>(q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab, vram_blocks,
                                         block_table, swa_chunk_kv, out, pos0, rows, visit_sub_idx, num_global_visits,
                                         window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, k4v4, d_meta,
                                         static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y));
}

// Local (SWA) attention of up to 4 verify streams in one launch (blockIdx.z = stream); each stream runs exactly
// the attn_k8v4_prefill_kernel body with its own query rows, ring, chunk, position and output.
template <int G>
__global__ void __launch_bounds__(256) attn_k8v4_local_multi_kernel(
    AttnLocalMultiArgs a, const __nv_bfloat16* __restrict__ q_scale,
    int visit_sub_idx, int num_global_visits, int window, int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, int k4v4) {
    const int s = static_cast<int>(blockIdx.z);
    if (static_cast<int>(blockIdx.x) * 8 >= a.rows[s]) return;
    attn_k8v4_prefill_body<false, G>(a.q_raw[s], q_scale, a.rel_tab[s], a.sink[s], a.gate[s], a.ring[s], nullptr, 0,
                                     nullptr, a.chunk[s], a.out[s], a.pos0[s], a.rows[s], visit_sub_idx,
                                     num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha,
                                     k4v4, a.meta[s], static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y));
}

// =============================================================================
// 10b. High-Throughput Tensor Core FlashAttention-2 Prefill (k8v4 Global & SWA)
//      128 (row, head) pairs/block share each 64-key k8v4 tile via m16n8k16 + ldmatrix!
// =============================================================================
__device__ __forceinline__ int fa_swizzle_piece(int key, int c) {
    return key * 128 + ((c ^ (key & 7)) << 3);
}

template <bool IS_GLOBAL, int G>
__global__ void __launch_bounds__(256) attn_k8v4_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ kv_base,
    const uint8_t* __restrict__ host_kv_slab,
    int32_t vram_blocks,
    const int32_t* __restrict__ block_table,
    const uint8_t* __restrict__ swa_chunk_kv,
    __nv_bfloat16* __restrict__ out,
    int pos0, int rows,
    int visit_sub_idx, int num_global_visits, int window,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha_log, int k4v4) {
    constexpr int kDim = 128;
    constexpr int kKeys = 64;
    constexpr int kWarps = 8;
    constexpr int kPairs = kWarps * 16;  // 128 (row, head) pairs per CTA
    constexpr float kLog2e = 1.4426950408889634f;

    // 32 KiB shared memory: reused as [128][128] BF16 Q prep buffer, then K[64][128] + V[64][128] BF16!
    __shared__ __align__(16) uint16_t sm_kv[2 * kKeys * kDim];
    uint16_t* sm_k = sm_kv;
    uint16_t* sm_v = sm_kv + kKeys * kDim;

    const int total = rows * G;
    const int m0 = static_cast<int>(blockIdx.x) * kPairs;
    if (m0 >= total) return;
    const int kvh = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // Phase 1: Cooperatively preprocess this CTA's <= 128 Q vectors (scale -> L2 clip -> tau -> BF16) into sm_kv
    for (int p = warp; p < kPairs; p += kWarps) {
        const int mr = m0 + p;
        uint2 q_u2 = make_uint2(0u, 0u);
        if (mr < total) {
            const int lr = mr / G;
            const int gg = mr - lr * G;
            const int h = kvh * G + gg;
            const int pos_q = pos0 + lr;
            const __nv_bfloat16* qr = q_raw + (static_cast<size_t>(lr) * heads + h) * kDim;
            float qv[4];
            float q_ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] = bf_f(__ldg(qr + lane * 4 + i)) * bf_f(__ldg(q_scale + h * kDim + lane * 4 + i));
                q_ss = __fmaf_rn(qv[i], qv[i], q_ss);
            }
            const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
            const float tau = IS_GLOBAL
                                  ? (1.0f + alpha_log * logf(fmaxf(static_cast<float>(pos_q + 1) / floor_pos, 1.0f)))
                                  : 1.0f;
            float qf[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qc = bf_round(qv[i] * q_fac);
                qf[i] = IS_GLOBAL ? bf_round(qc * tau) : qc;
            }
            if (IS_GLOBAL && (k4v4 & 2)) kv_rotate_fwd(qf, lane);  // rotated-domain keys (global k3v3)
            q_u2 = make_uint2(pack_bf16_pair(qf[0], qf[1]), pack_bf16_pair(qf[2], qf[3]));
        }
        *reinterpret_cast<uint2*>(sm_kv + p * kDim + lane * 4) = q_u2;
    }
    __syncthreads();

    // Load each warp's 16x128 Q fragments into registers
    const int w0 = m0 + warp * 16;
    const bool busy = (w0 < total);
    const bool full = (w0 + 15 < total);
    const int w_first = pos0 + w0 / G;
    const int w_last = pos0 + min(w0 + 15, total - 1) / G;
    const int w_lo_min = IS_GLOBAL ? 0 : max(0, w_first - window + 1);

    int pos[2], row_lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = (mr < total);
        const int lr = ok[i] ? (mr / G) : 0;
        const int gg = ok[i] ? (mr - lr * G) : 0;
        pos[i] = ok[i] ? (pos0 + lr) : -1;
        row_lo[i] = IS_GLOBAL ? 0 : max(0, pos[i] - window + 1);
        prow[i] = static_cast<size_t>(lr) * heads + kvh * G + gg;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                sm_kv + (warp * 16 + g + i * 8) * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }
    __syncthreads();

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    const int blk_lo = IS_GLOBAL ? 0 : max(0, pos0 + (m0 / G) - window + 1);
    const int blk_hi = pos0 + min(m0 + kPairs - 1, total - 1) / G;

    const float attn_scale = rsqrtf(128.0f);
    const float scale_log2e = attn_scale * kLog2e;
    const int g_idx = lane >> 3;
    const int k_row = lane & 7;
    const int k_pc = lane >> 3;
    const int v_row = lane & 15;
    const int v_pc = lane >> 4;

    const size_t tok_bytes = kv_tok_bytes(k4v4, IS_GLOBAL, kv_heads);
    const size_t visit_stride = 16ULL * tok_bytes;

    for (int kt = blk_lo; kt <= blk_hi; kt += kKeys) {
        // Cooperatively dequantize 64 k8v4/k4v4 tokens into XOR-swizzled BF16 SMEM tiles (8 keys/warp)
#pragma unroll
        for (int ti = warp; ti < kKeys; ti += kWarps) {
            const int kp = kt + ti;
            const int dst_off = fa_swizzle_piece(ti, lane >> 1) + (lane & 1) * 4;
            uint2 ku2 = make_uint2(0u, 0u);
            uint2 vu2 = make_uint2(0u, 0u);
            if (kp <= blk_hi) {
                const uint8_t* tok_ptr;
                if constexpr (IS_GLOBAL) {
                    const int blk_idx = kp >> 4;
                    const int tok_in_blk = kp & 15;
                    const int32_t phys_blk = __ldg(block_table + blk_idx);
                    tok_ptr = global_kv_tok_ptr_ro(
                        kv_base, host_kv_slab, vram_blocks, phys_blk,
                        visit_sub_idx, num_global_visits, tok_in_blk, visit_stride, tok_bytes);
                } else if (swa_chunk_kv && kp >= pos0) {
                    tok_ptr = swa_chunk_kv + static_cast<size_t>(kp - pos0) * tok_bytes;
                } else {
                    const int slot = kp % window;
                    tok_ptr = kv_base + (static_cast<size_t>(visit_sub_idx) * window + slot) * tok_bytes;
                }
                float k0, k1, k2, k3, v0, v1, v2, v3;
                dequant_kv_any<IS_GLOBAL, IS_GLOBAL>(tok_ptr, kvh, lane, g_idx, kv_heads, k4v4, k0, k1, k2, k3, v0, v1, v2, v3);
                ku2 = make_uint2(pack_bf16_pair(k0, k1), pack_bf16_pair(k2, k3));
                vu2 = make_uint2(pack_bf16_pair(v0, v1), pack_bf16_pair(v2, v3));
            }
            *reinterpret_cast<uint2*>(sm_k + dst_off) = ku2;
            *reinterpret_cast<uint2*>(sm_v + dst_off) = vu2;
        }
        __syncthreads();

        if (busy && kt <= w_last && (IS_GLOBAL || (kt + kKeys - 1 >= w_lo_min))) {
            // 1. Q @ K^T via Tensor Cores (16 x 64 scores)
            float sc[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    ldmatrix4(b, smem_u32(sm_k + fa_swizzle_piece(8 * j + k_row, 2 * k + k_pc)));
                    mma_bf16_m16n8k16(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    mma_bf16_m16n8k16(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }

            // 2. Scale + Causal/SWA Mask + RelBias + Online Softmax Max
            float mx[2] = {-INFINITY, -INFINITY};
            if constexpr (IS_GLOBAL) {
                if (full && (kt + kKeys - 1 + rel_extent <= w_first)) {
                    // Fast path (>98% of tiles at 16K..100K): all keys live & all dist >= rel_extent (bias == 0)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int i = e >> 1;
                            sc[j][e] *= scale_log2e;
                            mx[i] = fmaxf(mx[i], sc[j][e]);
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int i = e >> 1;
                            const int kp = kt + 8 * j + 2 * t + (e & 1);
                            const bool live = ok[i] && kp <= pos[i];
                            const int d = pos[i] - kp;
                            const float bias = (live && rel_tab && d < rel_extent)
                                                   ? bf_f(__ldg(rel_tab + prow[i] * rel_extent + d))
                                                   : 0.0f;
                            sc[j][e] = live ? ((sc[j][e] * attn_scale + bias) * kLog2e) : -INFINITY;
                            mx[i] = fmaxf(mx[i], sc[j][e]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp >= row_lo[i] && kp <= pos[i];
                        const int d = pos[i] - kp;
                        const float bias = (live && rel_tab && d < rel_extent)
                                               ? bf_f(__ldg(rel_tab + prow[i] * rel_extent + d))
                                               : 0.0f;
                        sc[j][e] = live ? ((sc[j][e] * attn_scale + bias) * kLog2e) : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            }

            float alpha[2], mu[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = (mn == -INFINITY) ? 0.0f : mn;
                alpha[i] = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }

            // 3. Softmax exp2f -> BF16 P fragments + rescale running acc
            uint32_t pk[8][2];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint16_t p[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const float ev = exp2f(sc[j][e] - mu[i]);
                    p[e] = __bfloat16_as_ushort(__float2bfloat16_rn(ev));
                    l[i] += bf_u16(p[e]);
                }
                pk[j][0] = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
                pk[j][1] = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }

            // 4. P @ V via Tensor Cores (ldmatrix.trans on sm_v)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0];
                const uint32_t a1 = pk[2 * u][1];
                const uint32_t a2 = pk[2 * u + 1][0];
                const uint32_t a3 = pk[2 * u + 1][1];
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    ldmatrix4t(b, smem_u32(sm_v + fa_swizzle_piece(16 * u + v_row, n + v_pc)));
                    mma_bf16_m16n8k16(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    mma_bf16_m16n8k16(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: fold sink logit + apply sigmoid(gate) + write BF16 pairs
    if (busy) {
        if (IS_GLOBAL && (k4v4 & 2)) tc_rows_rotate_inv(acc, lane);  // back from the rotated domain (linear)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            if (!ok[i]) continue;
            const float sk2 = bf_f(__ldg(sink + prow[i])) * kLog2e;
            const float mf = (l[i] > 0.0f) ? fmaxf(m[i], sk2) : sk2;
            const float a = (l[i] > 0.0f) ? exp2f(m[i] - mf) : 0.0f;
            const float denom = l[i] * a + exp2f(sk2 - mf);
            const float inv_d = a / denom;
            const __nv_bfloat16* gr = gate + prow[i] * kDim;
            __nv_bfloat16* dst = out + prow[i] * kDim;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const int d0 = 8 * n + 2 * t;
                const float y0 = acc[n][2 * i] * inv_d;
                const float y1 = acc[n][2 * i + 1] * inv_d;
                const float gv0 = bf_f(__ldg(gr + d0));
                const float gv1 = bf_f(__ldg(gr + d0 + 1));
                const float o0 = y0 * (1.0f / (1.0f + expf(-gv0)));
                const float o1 = y1 * (1.0f / (1.0f + expf(-gv1)));
                *reinterpret_cast<__nv_bfloat162*>(dst + d0) = __floats2bfloat162_rn(o0, o1);
            }
        }
    }
}

// =============================================================================
// 10c. Global k3v3 prefill attention with cp.async-staged raw KV (same math as attn_k8v4_prefill_tc_kernel<true>)
//      The raw 104 B per key and KV head go to shared memory one tile ahead with cp.async, so the dequant
//      of a tile does not wait for global memory. Tile boundaries, mma k-step order, online-softmax rescale
//      points, exp2f inputs and accumulation order are those of attn_k8v4_prefill_tc_kernel: the outputs are
//      bit-identical.
// =============================================================================
constexpr int kG3StageStride = 112;  // staged key: [K lo2 32][K hi1 16][V lo2 32][V hi1 16][K sc 4][V sc 4], padded to 16 B

__device__ __forceinline__ void cp_async16(uint32_t smem_addr, const void* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem));
}

__device__ __forceinline__ void cp_async4(uint32_t smem_addr, const void* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr), "l"(gmem));
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::);
}

// Dequant of two consecutive dims of one staged key to a BF16 pair: lo4 = the 2 low code bits of each dim,
// hi2 = the high code bits. With c = lo | hi << 2, float(lo) + (hi ? 0.5 : -3.5) is exactly float(c) - 3.5, so
// each value is the (c - 3.5) * scale of dequant_k3v3_lane. The product has at most 7 significant bits:
// its BF16 round-to-nearest (pack_bf16_pair) is the top 16 bits of the float.
__device__ __forceinline__ uint32_t g3_pair_bits(uint32_t lo4, uint32_t hi2, float sc) {
    const float f0 = (static_cast<float>(lo4 & 3u) + ((hi2 & 1u) ? 0.5f : -3.5f)) * sc;
    const float f1 = (static_cast<float>((lo4 >> 2) & 3u) + ((hi2 & 2u) ? 0.5f : -3.5f)) * sc;
    return (static_cast<uint32_t>(__float_as_int(f0)) >> 16) | (static_cast<uint32_t>(__float_as_int(f1)) & 0xffff0000u);
}

template <int G>
__global__ void __launch_bounds__(256) attn_g3_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ kv_base,
    const uint8_t* __restrict__ host_kv_slab,
    int32_t vram_blocks,
    const int32_t* __restrict__ block_table,
    __nv_bfloat16* __restrict__ out,
    int pos0, int rows,
    int visit_sub_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha_log, int k4v4) {
    constexpr bool IS_GLOBAL = true;
    constexpr int window = 0;  // not used by the global path
    constexpr int kDim = 128;
    constexpr int kKeys = 64;
    constexpr int kWarps = 8;
    constexpr int kPairs = kWarps * 16;  // 128 (row, head) pairs per CTA
    constexpr float kLog2e = 1.4426950408889634f;

    // Shared memory (39,968 B): 32 KiB reused as [128][128] BF16 Q prep buffer, then K[64][128] + V[64][128] BF16;
    // the staged raw k3v3 bytes of the next 64 keys (kG3StageStride B per key); the staged block ids.
    __shared__ __align__(16) uint16_t sm_kv[2 * kKeys * kDim];
    __shared__ __align__(16) uint8_t sm_raw[kKeys * kG3StageStride];
    __shared__ __align__(16) int32_t sm_bt[2][4];  // physical blocks of the next two tiles (4 blocks per tile)
    uint16_t* sm_k = sm_kv;
    uint16_t* sm_v = sm_kv + kKeys * kDim;

    const int total = rows * G;
    const int m0 = static_cast<int>(blockIdx.x) * kPairs;
    if (m0 >= total) return;
    const int kvh = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // Phase 1: Cooperatively preprocess this CTA's <= 128 Q vectors (scale -> L2 clip -> tau -> BF16) into sm_kv
    for (int p = warp; p < kPairs; p += kWarps) {
        const int mr = m0 + p;
        uint2 q_u2 = make_uint2(0u, 0u);
        if (mr < total) {
            const int lr = mr / G;
            const int gg = mr - lr * G;
            const int h = kvh * G + gg;
            const int pos_q = pos0 + lr;
            const __nv_bfloat16* qr = q_raw + (static_cast<size_t>(lr) * heads + h) * kDim;
            float qv[4];
            float q_ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] = bf_f(__ldg(qr + lane * 4 + i)) * bf_f(__ldg(q_scale + h * kDim + lane * 4 + i));
                q_ss = __fmaf_rn(qv[i], qv[i], q_ss);
            }
            const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
            const float tau = IS_GLOBAL
                                  ? (1.0f + alpha_log * logf(fmaxf(static_cast<float>(pos_q + 1) / floor_pos, 1.0f)))
                                  : 1.0f;
            float qf[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qc = bf_round(qv[i] * q_fac);
                qf[i] = IS_GLOBAL ? bf_round(qc * tau) : qc;
            }
            if (IS_GLOBAL && (k4v4 & 2)) kv_rotate_fwd(qf, lane);  // rotated-domain keys (global k3v3)
            q_u2 = make_uint2(pack_bf16_pair(qf[0], qf[1]), pack_bf16_pair(qf[2], qf[3]));
        }
        *reinterpret_cast<uint2*>(sm_kv + p * kDim + lane * 4) = q_u2;
    }
    // Physical blocks of the first two tiles
    const int tid = static_cast<int>(threadIdx.x);
    const int blk_hi = pos0 + min(m0 + kPairs - 1, total - 1) / G;
    auto stage_bt = [&](int tile) {
        if (tid < 4) {
            const int blk = tile * 4 + tid;
            if (blk * 16 <= blk_hi) cp_async4(smem_u32(&sm_bt[tile & 1][tid]), block_table + blk);
        }
    };
    stage_bt(0);
    stage_bt(1);
    cp_async_wait_all();
    __syncthreads();

    // Load each warp's 16x128 Q fragments into registers
    const int w0 = m0 + warp * 16;
    const bool busy = (w0 < total);
    const bool full = (w0 + 15 < total);
    const int w_first = pos0 + w0 / G;
    const int w_last = pos0 + min(w0 + 15, total - 1) / G;
    const int w_lo_min = IS_GLOBAL ? 0 : max(0, w_first - window + 1);

    int pos[2], row_lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = (mr < total);
        const int lr = ok[i] ? (mr / G) : 0;
        const int gg = ok[i] ? (mr - lr * G) : 0;
        pos[i] = ok[i] ? (pos0 + lr) : -1;
        row_lo[i] = IS_GLOBAL ? 0 : max(0, pos[i] - window + 1);
        prow[i] = static_cast<size_t>(lr) * heads + kvh * G + gg;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                sm_kv + (warp * 16 + g + i * 8) * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    const float attn_scale = rsqrtf(128.0f);
    const float scale_log2e = attn_scale * kLog2e;
    const int k_row = lane & 7;
    const int k_pc = lane >> 3;
    const int v_row = lane & 15;
    const int v_pc = lane >> 4;

    const size_t tok_bytes = kv_tok_bytes(k4v4, IS_GLOBAL, kv_heads);
    const size_t visit_stride = 16ULL * tok_bytes;

    // Stage the raw bytes of the 64 keys of tile `tile` with cp.async (4 threads per key, 2 copies per thread).
    const int st_key = tid >> 2;
    const int st_sub = tid & 3;
    const size_t Hs = static_cast<size_t>(kv_heads);
    auto stage_tile = [&](int tile) {
        const int kp = tile * kKeys + st_key;
        if (kp <= blk_hi) {
            const int32_t phys_blk = sm_bt[tile & 1][st_key >> 4];
            const uint8_t* tok_ptr = global_kv_tok_ptr_ro(
                kv_base, host_kv_slab, vram_blocks, phys_blk,
                visit_sub_idx, num_global_visits, kp & 15, visit_stride, tok_bytes);
            const uint32_t dst = smem_u32(sm_raw + st_key * kG3StageStride);
            if (st_sub == 0) {
                cp_async16(dst, tok_ptr + kvh * 32);
                cp_async16(dst + 16, tok_ptr + kvh * 32 + 16);
            } else if (st_sub == 1) {
                cp_async16(dst + 48, tok_ptr + Hs * 48 + kvh * 32);
                cp_async16(dst + 64, tok_ptr + Hs * 48 + kvh * 32 + 16);
            } else if (st_sub == 2) {
                cp_async16(dst + 32, tok_ptr + Hs * 32 + kvh * 16);
                cp_async16(dst + 80, tok_ptr + Hs * 80 + kvh * 16);
            } else {
                cp_async4(dst + 96, tok_ptr + Hs * 96 + kvh * 4);
                cp_async4(dst + 100, tok_ptr + Hs * 100 + kvh * 4);
            }
        }
    };
    stage_tile(0);

    // Tile n = keys 64n..64n+63 (the global path starts at key 0, so every tile starts on a block boundary).
    for (int kt = 0; kt <= blk_hi; kt += kKeys) {
        const int tile = kt / kKeys;
        cp_async_wait_all();
        __syncthreads();
        // Cooperatively dequantize the 64 staged tokens into the XOR-swizzled BF16 SMEM tiles.
        // Thread = key * 4 + j takes the dims 8p + 2j and 8p + 2j + 1 of all 16 pieces p of K and of V of one
        // key: 7 wide shared-memory loads per thread, and each 32-bit store of a warp goes to 32 different banks.
        {
            const uint8_t* raw = sm_raw + st_key * kG3StageStride;
            const uint4 k_lo0 = *reinterpret_cast<const uint4*>(raw);
            const uint4 k_lo1 = *reinterpret_cast<const uint4*>(raw + 16);
            const uint4 k_hi = *reinterpret_cast<const uint4*>(raw + 32);
            const uint4 v_lo0 = *reinterpret_cast<const uint4*>(raw + 48);
            const uint4 v_lo1 = *reinterpret_cast<const uint4*>(raw + 64);
            const uint4 v_hi = *reinterpret_cast<const uint4*>(raw + 80);
            const uint2 scs = *reinterpret_cast<const uint2*>(raw + 96);
            const uint32_t live = (kt + st_key <= blk_hi) ? 0xffffffffu : 0u;  // keys after the last row: zeros
            const uint32_t lo_sh = static_cast<uint32_t>(st_sub) * 4u;
            const uint32_t hi_sh = static_cast<uint32_t>(st_sub) * 2u;
            // word i of lo: pieces 2i and 2i + 1 (16 bits each); word i of hi: pieces 4i..4i + 3 (8 bits each)
            const uint32_t lo_w[2][8] = {
                {k_lo0.x >> lo_sh, k_lo0.y >> lo_sh, k_lo0.z >> lo_sh, k_lo0.w >> lo_sh,
                 k_lo1.x >> lo_sh, k_lo1.y >> lo_sh, k_lo1.z >> lo_sh, k_lo1.w >> lo_sh},
                {v_lo0.x >> lo_sh, v_lo0.y >> lo_sh, v_lo0.z >> lo_sh, v_lo0.w >> lo_sh,
                 v_lo1.x >> lo_sh, v_lo1.y >> lo_sh, v_lo1.z >> lo_sh, v_lo1.w >> lo_sh}};
            const uint32_t hi_w[2][4] = {
                {k_hi.x >> hi_sh, k_hi.y >> hi_sh, k_hi.z >> hi_sh, k_hi.w >> hi_sh},
                {v_hi.x >> hi_sh, v_hi.y >> hi_sh, v_hi.z >> hi_sh, v_hi.w >> hi_sh}};
            const uint32_t sc_w[2] = {scs.x, scs.y};
#pragma unroll
            for (int kv = 0; kv < 2; ++kv) {
                uint32_t* dst_tile = reinterpret_cast<uint32_t*>(kv ? sm_v : sm_k) + st_sub;
#pragma unroll
                for (int gq = 0; gq < 4; ++gq) {
                    const float sc = e4m3_pos_decode((sc_w[kv] >> (8 * gq)) & 0xffu);
#pragma unroll
                    for (int pq = 0; pq < 4; ++pq) {
                        const int pc = gq * 4 + pq;
                        const uint32_t bits = g3_pair_bits((lo_w[kv][pc >> 1] >> ((pc & 1) * 16)) & 15u,
                                                           (hi_w[kv][gq] >> (pq * 8)) & 3u, sc);
                        dst_tile[fa_swizzle_piece(st_key, pc) >> 1] = bits & live;
                    }
                }
            }
        }
        __syncthreads();
        // The raw bytes of this tile are consumed: stage the next tile and the block ids of the one after it.
        if (kt + kKeys <= blk_hi) {
            stage_tile(tile + 1);
            stage_bt(tile + 2);
        }

        if (busy && kt <= w_last && (IS_GLOBAL || (kt + kKeys - 1 >= w_lo_min))) {
            // 1. Q @ K^T via Tensor Cores (16 x 64 scores)
            float sc[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    ldmatrix4(b, smem_u32(sm_k + fa_swizzle_piece(8 * j + k_row, 2 * k + k_pc)));
                    mma_bf16_m16n8k16(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    mma_bf16_m16n8k16(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }

            // 2. Scale + Causal/SWA Mask + RelBias + Online Softmax Max
            float mx[2] = {-INFINITY, -INFINITY};
            if constexpr (IS_GLOBAL) {
                if (full && (kt + kKeys - 1 + rel_extent <= w_first)) {
                    // Fast path (>98% of tiles at 16K..100K): all keys live & all dist >= rel_extent (bias == 0)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int i = e >> 1;
                            sc[j][e] *= scale_log2e;
                            mx[i] = fmaxf(mx[i], sc[j][e]);
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int i = e >> 1;
                            const int kp = kt + 8 * j + 2 * t + (e & 1);
                            const bool live = ok[i] && kp <= pos[i];
                            const int d = pos[i] - kp;
                            const float bias = (live && rel_tab && d < rel_extent)
                                                   ? bf_f(__ldg(rel_tab + prow[i] * rel_extent + d))
                                                   : 0.0f;
                            sc[j][e] = live ? ((sc[j][e] * attn_scale + bias) * kLog2e) : -INFINITY;
                            mx[i] = fmaxf(mx[i], sc[j][e]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp >= row_lo[i] && kp <= pos[i];
                        const int d = pos[i] - kp;
                        const float bias = (live && rel_tab && d < rel_extent)
                                               ? bf_f(__ldg(rel_tab + prow[i] * rel_extent + d))
                                               : 0.0f;
                        sc[j][e] = live ? ((sc[j][e] * attn_scale + bias) * kLog2e) : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            }

            float alpha[2], mu[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = (mn == -INFINITY) ? 0.0f : mn;
                alpha[i] = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }

            // 3. Softmax exp2f -> BF16 P fragments + rescale running acc
            uint32_t pk[8][2];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint16_t p[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const float ev = exp2f(sc[j][e] - mu[i]);
                    p[e] = __bfloat16_as_ushort(__float2bfloat16_rn(ev));
                    l[i] += bf_u16(p[e]);
                }
                pk[j][0] = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
                pk[j][1] = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
            }
            // x * 1.0f == x: skip the rescale when the running max of both rows is unchanged
            if (alpha[0] != 1.0f || alpha[1] != 1.0f) {
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    acc[n][0] *= alpha[0];
                    acc[n][1] *= alpha[0];
                    acc[n][2] *= alpha[1];
                    acc[n][3] *= alpha[1];
                }
            }

            // 4. P @ V via Tensor Cores (ldmatrix.trans on sm_v)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0];
                const uint32_t a1 = pk[2 * u][1];
                const uint32_t a2 = pk[2 * u + 1][0];
                const uint32_t a3 = pk[2 * u + 1][1];
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    ldmatrix4t(b, smem_u32(sm_v + fa_swizzle_piece(16 * u + v_row, n + v_pc)));
                    mma_bf16_m16n8k16(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    mma_bf16_m16n8k16(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
    }

    // Epilogue: fold sink logit + apply sigmoid(gate) + write BF16 pairs
    if (busy) {
        if (IS_GLOBAL && (k4v4 & 2)) tc_rows_rotate_inv(acc, lane);  // back from the rotated domain (linear)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            if (!ok[i]) continue;
            const float sk2 = bf_f(__ldg(sink + prow[i])) * kLog2e;
            const float mf = (l[i] > 0.0f) ? fmaxf(m[i], sk2) : sk2;
            const float a = (l[i] > 0.0f) ? exp2f(m[i] - mf) : 0.0f;
            const float denom = l[i] * a + exp2f(sk2 - mf);
            const float inv_d = a / denom;
            const __nv_bfloat16* gr = gate + prow[i] * kDim;
            __nv_bfloat16* dst = out + prow[i] * kDim;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const int d0 = 8 * n + 2 * t;
                const float y0 = acc[n][2 * i] * inv_d;
                const float y1 = acc[n][2 * i + 1] * inv_d;
                const float gv0 = bf_f(__ldg(gr + d0));
                const float gv1 = bf_f(__ldg(gr + d0 + 1));
                const float o0 = y0 * (1.0f / (1.0f + expf(-gv0)));
                const float o1 = y1 * (1.0f / (1.0f + expf(-gv1)));
                *reinterpret_cast<__nv_bfloat162*>(dst + d0) = __floats2bfloat162_rn(o0, o1);
            }
        }
    }
}

// =============================================================================
// 10c'. Relative bias made in the prefill attention kernels (no [rows, heads, rel_extent] table in memory)
//      bias[row, head, d] = BF16(sum_j r[row, head, j] * proj[j, d]) with the fma chain of rel_table_body (j = 0..15
//      from 0). The table costs 50 MB written and 50 MB read per visit of a 1024-row chunk. Here a small kernel
//      writes r (the clip and scale part of rel_table_body), and the attention kernel makes the bias values of a
//      64-key tile in shared memory just before the tile uses them: same chain, same BF16 rounding, same values.
//      Work unit: 8 adjacent distances for the G heads of one (row, KV head), so each proj value is loaded and
//      converted one time for G heads.
// =============================================================================
constexpr int kRelbLd = 72;     // bias values per (row, head) pair and tile (64 + 7 alignment, padded to 16 B)
constexpr int kRelbDrel = 16;   // rel dimensions of the compact form
constexpr int kRelbRStride = 4 * kRelbDrel;   // floats per (row, KV head): [j][g], g < 4

// r of each (row, head): the text of the clip and scale part of rel_table_body, one warp per (row, head), lane = rel
// dimension. rel_r[(row * kv_heads + kvh) * 64 + j * 4 + g] belongs to head kvh * G + g.
__global__ void __launch_bounds__(256) rel_r_prefill_kernel(
    const __nv_bfloat16* __restrict__ rel_raw,
    const __nv_bfloat16* __restrict__ rel_scale,
    float* __restrict__ rel_r,
    int pos0, int rows, int heads, int kv_heads, int d_rel,
    int is_global, float rel_clip, float floor_pos, float alpha) {
    const size_t rh = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (rh >= static_cast<size_t>(rows) * heads) return;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(rh / heads);
    const int h = static_cast<int>(rh % heads);
    const int pos = pos0 + row;
    float r = (lane < d_rel)
                  ? (bf_f(rel_raw[rh * d_rel + lane]) * bf_f(rel_scale[h * d_rel + lane]))
                  : 0.0f;
    const float norm = sqrtf(warp_sum(r * r));
    r *= fminf(rel_clip / (norm + 1e-6f), 1.0f);
    if (lane < d_rel) {
        const float tau = is_global
                              ? (1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)))
                              : 1.0f;
        const float rf = is_global ? bf_round(bf_round(r) * tau) : bf_round(r);
        const int G = heads / kv_heads;
        const int kvh = h / G;
        rel_r[(static_cast<size_t>(row) * kv_heads + kvh) * kRelbRStride + lane * 4 + (h - kvh * G)] = rf;
    }
}

// Bias of the distances e0 .. e0 + 7 for the G heads of one (row, KV head). pp = rel_proj + e0, rr = the 64 floats
// of this (row, KV head). Heads g_lo .. g_hi - 1 are stored (8 values = 16 B) at dst + g * kRelbLd.
template <int G>
__device__ __forceinline__ void relb_unit(const float* __restrict__ rr, const __nv_bfloat16* __restrict__ pp,
                                          int rel_extent, uint16_t* dst, int g_lo, int g_hi) {
    float acc[G][8];
#pragma unroll
    for (int gg = 0; gg < G; ++gg) {
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[gg][e] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < kRelbDrel; ++j) {
        const uint4 pv = __ldg(reinterpret_cast<const uint4*>(pp + static_cast<size_t>(j) * rel_extent));
        const float4 rv = __ldg(reinterpret_cast<const float4*>(rr + j * 4));
        const uint32_t ps[4] = {pv.x, pv.y, pv.z, pv.w};
        const float rj[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float p0 = bf_u16(static_cast<uint16_t>(ps[k] & 0xffffu));
            const float p1 = bf_u16(static_cast<uint16_t>(ps[k] >> 16));
#pragma unroll
            for (int gg = 0; gg < G; ++gg) {
                acc[gg][2 * k] = __fmaf_rn(rj[gg], p0, acc[gg][2 * k]);
                acc[gg][2 * k + 1] = __fmaf_rn(rj[gg], p1, acc[gg][2 * k + 1]);
            }
        }
    }
#pragma unroll
    for (int gg = 0; gg < G; ++gg) {
        if (gg >= g_lo && gg < g_hi) {
            *reinterpret_cast<uint4*>(dst + gg * kRelbLd) =
                make_uint4(pack_bf16_pair(acc[gg][0], acc[gg][1]), pack_bf16_pair(acc[gg][2], acc[gg][3]),
                           pack_bf16_pair(acc[gg][4], acc[gg][5]), pack_bf16_pair(acc[gg][6], acc[gg][7]));
        }
    }
}

// Bias values of the 64-key tile kt for the (row, head) pairs m0 .. m0 + 127 of a CTA (256 threads), into
// bs[pair * kRelbLd + (d - base)], base = min(max(pos - kt - 63, 0), rel_extent - 1) & ~7 (pos = position of the
// row). Up to 9 pieces of 8 distances per row; a piece is made when it holds a distance d with d < rel_extent,
// d <= pos - kt (keys before kt are not in the tile) and d <= d_cap (the attention kernel reads no larger distance).
template <int G>
__device__ __forceinline__ void relb_tile(const float* __restrict__ rel_r, const __nv_bfloat16* __restrict__ rel_proj,
                                          uint16_t* bs, int kt, int m0, int total, int pos0, int kvh, int kv_heads,
                                          int rel_extent, int d_cap) {
    const int lr0 = m0 / G;
    const int nrows = min(m0 + 127, total - 1) / G - lr0 + 1;
    for (int u = static_cast<int>(threadIdx.x); u < nrows * 9; u += 256) {
        const int ri = u / 9;
        const int piece = u - ri * 9;
        const int lr = lr0 + ri;
        const int dmax = pos0 + lr - kt;
        const int lo = max(dmax - 63, 0);   // smallest distance of the row in this tile
        if (lo >= rel_extent || lo > d_cap) continue;
        const int base = lo & ~7;           // == min(lo, rel_extent - 1) & ~7 here
        const int e0 = base + piece * 8;
        if (e0 >= rel_extent || e0 > dmax || e0 > d_cap) continue;
        const int pl0 = lr * G - m0;   // pair index of head 0 of the row in the CTA (negative: the row starts in the previous CTA)
        relb_unit<G>(rel_r + (static_cast<size_t>(lr) * kv_heads + kvh) * kRelbRStride, rel_proj + e0, rel_extent,
                     bs + pl0 * kRelbLd + piece * 8, max(0, -pl0), min(G, min(128 - pl0, total - m0 - pl0)));
    }
}
// The same as a call: the registers of the bias arithmetic stay out of the tile loop of the caller (measured: the
// staged local kernel is 2% faster with the call; inlined in the interleaved global kernel, the tiles without bias
// were 12% slower at 36K).
template <int G>
__device__ __noinline__ void relb_tile_call(const float* __restrict__ rel_r, const __nv_bfloat16* __restrict__ rel_proj,
                                            uint16_t* bs, int kt, int m0, int total, int pos0, int kvh, int kv_heads,
                                            int rel_extent, int d_cap) {
    relb_tile<G>(rel_r, rel_proj, bs, kt, m0, total, pos0, kvh, kv_heads, rel_extent, d_cap);
}

// =============================================================================
// 10d. Global k3v3 prefill attention, interleaved (same math as attn_g3_prefill_tc_kernel: bit-identical outputs)
//      Measured on sm_89: integer and shared-memory instructions of a warp overlap with its HMMA, and a phase in
//      which all warps of a CTA run only ALU instructions leaves the tensor cores idle. So:
//      - the K/V tiles and the staged raw bytes are double-buffered, and the dequant of tile n + 1 runs between
//        the HMMA of Q K^T of tile n (one barrier per tile instead of two);
//      - the dequant is a byte-table lookup (PRMT), one 16 B store per piece: 295 instead of 717 instructions per
//        thread and tile;
//      - one staging thread per key, at the end of the tile.
//      80,960 B of dynamic shared memory per CTA (one CTA per SM, as before). Tile boundaries, mma k-step order,
//      online-softmax rescale points, exp2f inputs and accumulation order are those of attn_g3_prefill_tc_kernel.
//
//      Tail split (attn_g3_prefill_tail_kernel, PH >= 0): with one CTA per SM, a grid of w * S + r CTAs on S SMs
//      runs as w + 1 waves and S - r SMs are idle in the last wave. A whole CTA cannot be made shorter, but its
//      key tiles are a serial chain that can stop and continue: a prefix launch (PH = 1, S CTAs) runs the first
//      tiles of the last S CTAs of the grid and keeps the state of each thread (acc, m, l) in a scratch buffer;
//      in the main launch (PH = 0) these CTAs load the state and run only their last tiles; the plan is that
//      several of them run on each SM that has no full CTA in the last wave (the device decides the order). Each row sees the same tiles in the same order with the
//      same register values, so the output bits do not change.
// =============================================================================
// Selector bits of the high code bits of one piece (8 dims, hi byte h): bit j of h goes to bit 2 of the selector
// nibble that holds the low code bits of dim j (nibble order d0, d2, d1, d3 in each 16-bit half).
__device__ __forceinline__ uint32_t g3_hi_sel(uint32_t h) {
    return ((h & 1u) << 2) | ((h & 2u) << 9) | ((h & 4u) << 4) | ((h & 8u) << 11) |
           ((h & 16u) << 14) | ((h & 32u) << 21) | ((h & 64u) << 16) | ((h & 128u) << 23);
}

constexpr int kG3IlSmemBytes = 2 * 32768 + 2 * 64 * kG3StageStride + 1024 + 64;
constexpr int kG3IlRbSmemBytes = kG3IlSmemBytes + 128 * kRelbLd * 2;   // + the bias values of one tile (RB = 1)
static_assert(kG3IlSmemBytes % 16 == 0, "the bias rows start on a 16 B boundary");

constexpr int kG3CarryFloats = 68;   // carried state of one thread: acc[16][4], m[2], l[2]

// RB = 0: the bias comes from rel_tab (the materialised table). RB = 1: rel_tab is not used; the bias values of
// each tile that has a distance < rel_extent are made in shared memory from rel_r and rel_proj (relb_tile), after
// one more barrier in these tiles (less than 4% of the tiles at 36K). The score arithmetic is the same text.
// PH = -1: the whole kernel (attn_g3_prefill_il_kernel; carry, split_first and split_tiles are not used).
// PH = 0: main launch of the tail split: a CTA with linear index >= split_first (and carry != nullptr) loads its
// state from carry and starts at tile t_split = its tile count - split_tiles. PH = 1: prefix launch, grid
// (number of split CTAs, 1): block x is the CTA split_first + x of the main grid; it runs the tiles before t_split
// and stores its state. carry: [split CTA][kG3CarryFloats][256 threads] floats.
template <int G, int RB, int PH>
__device__ __forceinline__ void attn_g3_prefill_il_body(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const float* __restrict__ rel_r,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ kv_base,
    const uint8_t* __restrict__ host_kv_slab,
    int32_t vram_blocks,
    const int32_t* __restrict__ block_table,
    __nv_bfloat16* __restrict__ out,
    int pos0, int rows,
    int visit_sub_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha_log, int k4v4,
    float* __restrict__ carry, int split_first, int split_tiles) {
    static_assert(PH < 0 || RB == 0, "the tail split has no in-kernel bias form");
    constexpr bool IS_GLOBAL = true;
    constexpr int window = 0;  // not used by the global path
    constexpr int kDim = 128;
    constexpr int kKeys = 64;
    constexpr int kWarps = 8;
    constexpr int kPairs = kWarps * 16;
    constexpr float kLog2e = 1.4426950408889634f;

    extern __shared__ __align__(16) uint8_t sm_dyn[];
    uint16_t* sm_kv = reinterpret_cast<uint16_t*>(sm_dyn);                 // 2 x (K[64][128] + V[64][128]) BF16
    uint8_t* sm_raw = sm_dyn + 2 * 32768;                                   // 2 x 64 staged keys
    uint32_t* sm_lut = reinterpret_cast<uint32_t*>(sm_raw + 2 * kKeys * kG3StageStride);
    int32_t* sm_bt = reinterpret_cast<int32_t*>(sm_lut + 256);              // [4][4] physical blocks of 4 tiles
    uint16_t* sm_bias = reinterpret_cast<uint16_t*>(sm_dyn + kG3IlSmemBytes);  // RB: [128][kRelbLd] bias of this tile
    const bool rel_on = RB ? (rel_r != nullptr) : (rel_tab != nullptr);

    const int total = rows * G;
    const int gx = (total + kPairs - 1) / kPairs;   // CTAs per KV head: the linear CTA index is kvh * gx + x
    const int lin = PH > 0 ? (split_first + static_cast<int>(blockIdx.x))
                           : (static_cast<int>(blockIdx.y) * gx + static_cast<int>(blockIdx.x));
    const int kvh = PH > 0 ? (lin / gx) : static_cast<int>(blockIdx.y);
    const int m0 = (PH > 0 ? (lin - kvh * gx) : static_cast<int>(blockIdx.x)) * kPairs;
    if (m0 >= total) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = (w0 < total);
    const bool full = (w0 + 15 < total);

    sm_lut[tid] = g3_hi_sel(static_cast<uint32_t>(tid));

    int pos[2], row_lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = busy && (mr < total);
        const int lr = ok[i] ? (mr / G) : 0;
        const int gg = ok[i] ? (mr - lr * G) : 0;
        pos[i] = ok[i] ? (pos0 + lr) : -1;
        row_lo[i] = IS_GLOBAL ? 0 : max(0, pos[i] - window + 1);
        prow[i] = static_cast<size_t>(lr) * heads + kvh * G + gg;
    }
    {
        uint16_t* qbuf = sm_kv + warp * (8 * kDim);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int mr = w0 + i * 8 + r;
                uint2 q_u2 = make_uint2(0u, 0u);
                if (busy && mr < total) {
                    const int lr = mr / G;
                    const int gg = mr - lr * G;
                    const int h = kvh * G + gg;
                    const int pos_q = pos0 + lr;
                    const __nv_bfloat16* qr = q_raw + (static_cast<size_t>(lr) * heads + h) * kDim;
                    float qv[4];
                    float q_ss = 0.0f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        qv[e] = bf_f(__ldg(qr + lane * 4 + e)) * bf_f(__ldg(q_scale + h * kDim + lane * 4 + e));
                        q_ss = __fmaf_rn(qv[e], qv[e], q_ss);
                    }
                    const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
                    const float tau = IS_GLOBAL
                                          ? (1.0f + alpha_log * logf(fmaxf(static_cast<float>(pos_q + 1) / floor_pos, 1.0f)))
                                          : 1.0f;
                    float qf[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float qc = bf_round(qv[e] * q_fac);
                        qf[e] = IS_GLOBAL ? bf_round(qc * tau) : qc;
                    }
                    if (IS_GLOBAL && (k4v4 & 2)) kv_rotate_fwd(qf, lane);  // rotated-domain keys (global k3v3)
                    q_u2 = make_uint2(pack_bf16_pair(qf[0], qf[1]), pack_bf16_pair(qf[2], qf[3]));
                }
                *reinterpret_cast<uint2*>(qbuf + r * kDim + lane * 4) = q_u2;
            }
            __syncwarp();
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(qbuf + g * kDim + 16 * k + 2 * t);
                qa[k][i] = src[0];
                qa[k][i + 2] = src[4];
            }
            __syncwarp();
        }
    }
    const int blk_hi = pos0 + min(m0 + kPairs - 1, total - 1) / G;
    auto stage_bt = [&](int tile) {
        if (tid < 4) {
            const int blk = tile * 4 + tid;
            if (blk * 16 <= blk_hi) cp_async4(smem_u32(sm_bt + (tile & 3) * 4 + tid), block_table + blk);
        }
    };
    const size_t tok_bytes = kv_tok_bytes(k4v4, IS_GLOBAL, kv_heads);
    const size_t visit_stride = 16ULL * tok_bytes;
    const size_t Hs = static_cast<size_t>(kv_heads);
    // Stage the raw bytes of the 64 keys of tile `tile` with cp.async: one thread per key (the lanes 0..7 of each
    // warp), 8 copies.
    const bool st_thread = (lane < 8);
    const int st_k = warp * 8 + lane;
    auto stage_tile = [&](int tile) {
        if (st_thread) {
            const int kp = tile * kKeys + st_k;
            if (kp <= blk_hi) {
                const int32_t phys_blk = sm_bt[(tile & 3) * 4 + (st_k >> 4)];
                const uint8_t* tok_ptr = global_kv_tok_ptr_ro(
                    kv_base, host_kv_slab, vram_blocks, phys_blk,
                    visit_sub_idx, num_global_visits, kp & 15, visit_stride, tok_bytes);
                const uint32_t dst = smem_u32(sm_raw + (tile & 1) * (kKeys * kG3StageStride) + st_k * kG3StageStride);
                cp_async16(dst, tok_ptr + kvh * 32);
                cp_async16(dst + 16, tok_ptr + kvh * 32 + 16);
                cp_async16(dst + 32, tok_ptr + Hs * 32 + kvh * 16);
                cp_async16(dst + 48, tok_ptr + Hs * 48 + kvh * 32);
                cp_async16(dst + 64, tok_ptr + Hs * 48 + kvh * 32 + 16);
                cp_async16(dst + 80, tok_ptr + Hs * 80 + kvh * 16);
                cp_async4(dst + 96, tok_ptr + Hs * 96 + kvh * 4);
                cp_async4(dst + 100, tok_ptr + Hs * 100 + kvh * 4);
            }
        }
    };

    // Table dequant. Thread = key * 4 + kv * 2 + half takes the pieces 8 half .. 8 half + 7 (64 dims, two scale
    // groups) of K (kv = 0) or V (kv = 1) of one key. The 8 values (c - 3.5) * scale of a group are exact in BF16:
    // their high and low bytes are two 8-byte tables, and PRMT with one code per selector nibble gives 4 values.
    const int st_key = tid >> 2;
    const int dq_kv = (tid >> 1) & 1;
    const int dq_half = tid & 1;
    uint32_t dq_lo[4], dq_hi[2], dq_scs = 0u, dq_live = 0u;
    uint32_t t_ln = 0u, t_lp = 0u, t_hn = 0u, t_hp = 0u;
    uint4* dq_dst = nullptr;
    auto dq_begin = [&](int tile) {
        const uint8_t* raw = sm_raw + (tile & 1) * (kKeys * kG3StageStride) + st_key * kG3StageStride;
        const uint4 lo = *reinterpret_cast<const uint4*>(raw + dq_kv * 48 + dq_half * 16);
        const uint2 hi = *reinterpret_cast<const uint2*>(raw + dq_kv * 48 + 32 + dq_half * 8);
        dq_scs = *reinterpret_cast<const uint16_t*>(raw + 96 + dq_kv * 4 + dq_half * 2);
        dq_lo[0] = lo.x; dq_lo[1] = lo.y; dq_lo[2] = lo.z; dq_lo[3] = lo.w;
        dq_hi[0] = hi.x; dq_hi[1] = hi.y;
        dq_live = (tile * kKeys + st_key <= blk_hi) ? 0xffffffffu : 0u;  // keys after the last row: zeros
        dq_dst = reinterpret_cast<uint4*>(sm_kv + (tile & 1) * (2 * kKeys * kDim) + dq_kv * (kKeys * kDim));
    };
    auto dq_group = [&](int gg) {
        const float sc = e4m3_pos_decode((dq_scs >> (8 * gg)) & 0xffu);
        const uint32_t m0b = static_cast<uint32_t>(__float_as_int(0.5f * sc));
        const uint32_t m1b = static_cast<uint32_t>(__float_as_int(1.5f * sc));
        const uint32_t m2b = static_cast<uint32_t>(__float_as_int(2.5f * sc));
        const uint32_t m3b = static_cast<uint32_t>(__float_as_int(3.5f * sc));
        const uint32_t x01 = __byte_perm(m0b, m1b, 0x7632);  // [L0 H0 L1 H1] (L = bits 16..23, H = bits 24..31)
        const uint32_t x23 = __byte_perm(m2b, m3b, 0x7632);
        // code c = lo2 | hi << 2: c = 0..3 -> -(3.5 - c) * scale, c = 4..7 -> (c - 3.5) * scale
        t_lp = __byte_perm(x01, x23, 0x6420) & dq_live;
        t_hp = __byte_perm(x01, x23, 0x7531) & dq_live;
        t_ln = __byte_perm(x01, x23, 0x0246) & dq_live;
        t_hn = (__byte_perm(x01, x23, 0x1357) | 0x80808080u) & dq_live;
    };
    auto dq_piece = [&](int q) {
        const uint32_t e = __byte_perm(dq_lo[q >> 1], 0u, (q & 1) ? 0x4342 : 0x4140);  // [b0 0 b1 0]
        const uint32_t hb = (dq_hi[q >> 2] >> (8 * (q & 3))) & 0xffu;
        const uint32_t sel = ((e | (e << 6)) & 0x33333333u) | sm_lut[hb];
        const uint32_t sel1 = sel >> 16;
        const uint32_t l0 = __byte_perm(t_ln, t_lp, sel);
        const uint32_t h0 = __byte_perm(t_hn, t_hp, sel);
        const uint32_t l1 = __byte_perm(t_ln, t_lp, sel1);
        const uint32_t h1 = __byte_perm(t_hn, t_hp, sel1);
        dq_dst[fa_swizzle_piece(st_key, dq_half * 8 + q) >> 3] =
            make_uint4(__byte_perm(l0, h0, 0x6240), __byte_perm(l0, h0, 0x7351),
                       __byte_perm(l1, h1, 0x6240), __byte_perm(l1, h1, 0x7351));
    };

    // Tail split: the first tile of this CTA in this launch (t_begin) and the tile at which its two parts meet.
    const bool split = PH > 0 || (PH == 0 && carry != nullptr && lin >= split_first);
    const int t_split = PH >= 0 ? max(blk_hi / kKeys + 1 - split_tiles, 0) : 0;
    const int t_begin = (PH == 0 && split) ? t_split : 0;
    stage_bt(t_begin);
    stage_bt(t_begin + 1);
    stage_bt(t_begin + 2);
    cp_async_wait_all();
    __syncthreads();
    stage_tile(t_begin);
    stage_tile(t_begin + 1);
    cp_async_wait_all();
    __syncthreads();
    dq_begin(t_begin);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        if ((q & 3) == 0) dq_group(q >> 2);
        dq_piece(q);
    }

    const int w_first = pos0 + w0 / G;
    const int w_last = pos0 + min(w0 + 15, total - 1) / G;

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    if (PH == 0 && split) {
        const float* cst = carry + static_cast<size_t>(lin - split_first) * (kG3CarryFloats * 256) + tid;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[n][e] = cst[(n * 4 + e) * 256];
        }
        m[0] = cst[64 * 256];
        m[1] = cst[65 * 256];
        l[0] = cst[66 * 256];
        l[1] = cst[67 * 256];
    }

    const float attn_scale = rsqrtf(128.0f);
    const float scale_log2e = attn_scale * kLog2e;
    const int k_row = lane & 7;
    const int k_pc = lane >> 3;
    const int v_row = lane & 15;
    const int v_pc = lane >> 4;

    // Tile n = keys 64n..64n+63 (the global path starts at key 0, so every tile starts on a block boundary).
    // bm (a constant at each call): 0 = bias from rel_tab (RB = 0); 1 = RB, a tile in which no pair of the CTA has a
    // distance < rel_extent (the bias is 0); 2 = RB, the bias values of the tile are made in shared memory first.
    auto tile_step = [&](const int kt, const int bm) {
        const int tile = kt / kKeys;
        // Here: K/V of this tile are dequantized (buffer tile & 1), the raw bytes of tile + 1 and the block ids of
        // tile + 2 are staged. The raw buffer tile & 1 and the block id slot (tile + 3) & 3 are free.
        cp_async_wait_all();
        __syncthreads();
        const uint16_t* sm_k = sm_kv + (tile & 1) * (2 * kKeys * kDim);
        const uint16_t* sm_v = sm_k + kKeys * kDim;
        const bool dq = (kt + kKeys <= blk_hi);
        const bool act = busy && kt <= w_last;
        // Fast path (>98% of tiles at 16K..100K): all keys live & all dist >= rel_extent (bias == 0)
        const bool fast = act && full && (kt + kKeys - 1 + rel_extent <= w_first);
        if (bm == 2) {
            relb_tile_call<G>(rel_r, rel_proj, sm_bias, kt, m0, total, pos0, kvh, kv_heads, rel_extent, 0x7fffffff);
            __syncthreads();
        }
        if (dq) dq_begin(tile + 1);

        float sc[8][4];
        float mx[2] = {-INFINITY, -INFINITY};
        auto qk = [&](int j) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];
                ldmatrix4(b, smem_u32(sm_k + fa_swizzle_piece(8 * j + k_row, 2 * k + k_pc)));
                mma_bf16_m16n8k16(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                mma_bf16_m16n8k16(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
            }
        };
        auto fast_scale = [&](int j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = e >> 1;
                sc[j][e] *= scale_log2e;
                mx[i] = fmaxf(mx[i], sc[j][e]);
            }
        };
        if (fast && dq) {
            // The common tile: piece j of the next tile between the HMMA of key group j of this tile.
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if ((j & 3) == 0) dq_group(j >> 2);
                dq_piece(j);
                qk(j);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) fast_scale(j);
        } else {
            if (dq) {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    if ((q & 3) == 0) dq_group(q >> 2);
                    dq_piece(q);
                }
            }
            if (act) {
#pragma unroll
                for (int j = 0; j < 8; ++j) qk(j);
                if (fast) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) fast_scale(j);
                } else {
                    int bbase[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) bbase[i] = min(max(pos[i] - kt - (kKeys - 1), 0), rel_extent - 1) & ~7;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int i = e >> 1;
                            const int kp = kt + 8 * j + 2 * t + (e & 1);
                            const bool live = ok[i] && kp <= pos[i];
                            const int d = pos[i] - kp;
                            const float bias = (bm != 1 && live && rel_on && d < rel_extent)
                                                   ? (bm == 2 ? bf_u16(sm_bias[(warp * 16 + g + i * 8) * kRelbLd + (d - bbase[i])])
                                                              : bf_f(__ldg(rel_tab + prow[i] * rel_extent + d)))
                                                   : 0.0f;
                            sc[j][e] = live ? ((sc[j][e] * attn_scale + bias) * kLog2e) : -INFINITY;
                            mx[i] = fmaxf(mx[i], sc[j][e]);
                        }
                    }
                }
            }
        }

        if (act) {
            uint32_t pk[8][2];
            float alpha[2], mu[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = (mn == -INFINITY) ? 0.0f : mn;
                alpha[i] = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }

            // 3. Softmax exp2f -> BF16 P fragments + rescale running acc
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint16_t p[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const float ev = exp2f(sc[j][e] - mu[i]);
                    p[e] = __bfloat16_as_ushort(__float2bfloat16_rn(ev));
                    l[i] += bf_u16(p[e]);
                }
                pk[j][0] = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
                pk[j][1] = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
            }
            // x * 1.0f == x: skip the rescale when the running max of both rows is unchanged
            if (alpha[0] != 1.0f || alpha[1] != 1.0f) {
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    acc[n][0] *= alpha[0];
                    acc[n][1] *= alpha[0];
                    acc[n][2] *= alpha[1];
                    acc[n][3] *= alpha[1];
                }
            }

            // 4. P @ V via Tensor Cores (ldmatrix.trans on sm_v)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0];
                const uint32_t a1 = pk[2 * u][1];
                const uint32_t a2 = pk[2 * u + 1][0];
                const uint32_t a3 = pk[2 * u + 1][1];
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    ldmatrix4t(b, smem_u32(sm_v + fa_swizzle_piece(16 * u + v_row, n + v_pc)));
                    mma_bf16_m16n8k16(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    mma_bf16_m16n8k16(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        // The raw buffer tile & 1 is consumed (barrier above): stage tile + 2 into it, and the block ids of tile + 3.
        stage_tile(tile + 2);
        stage_bt(tile + 3);
    };
    if (PH > 0) {
        // Prefix launch: the tiles before t_split, then keep the state; the main launch continues with it.
        for (int kt = 0; kt < t_split * kKeys; kt += kKeys) tile_step(kt, 0);
        float* cst = carry + static_cast<size_t>(lin - split_first) * (kG3CarryFloats * 256) + tid;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) cst[(n * 4 + e) * 256] = acc[n][e];
        }
        cst[64 * 256] = m[0];
        cst[65 * 256] = m[1];
        cst[66 * 256] = l[0];
        cst[67 * 256] = l[1];
        cp_async_wait_all();   // the copies staged for the next tiles are not used; do not leave them pending
        return;
    }
    if (RB && rel_on) {
        // Tiles before kb0: every distance of every pair of the CTA is >= rel_extent (pos0 + m0 / G is the first row).
        const int x = pos0 + m0 / G - rel_extent - (kKeys - 1);
        const int kb0 = x < 0 ? 0 : (x / kKeys + 1) * kKeys;
        int kt = 0;
        for (; kt <= blk_hi && kt < kb0; kt += kKeys) tile_step(kt, 1);
        for (; kt <= blk_hi; kt += kKeys) tile_step(kt, 2);
    } else {
        for (int kt = t_begin * kKeys; kt <= blk_hi; kt += kKeys) tile_step(kt, RB ? 1 : 0);
    }

    // Epilogue: fold sink logit + apply sigmoid(gate) + write BF16 pairs
    if (busy) {
        if (IS_GLOBAL && (k4v4 & 2)) tc_rows_rotate_inv(acc, lane);  // back from the rotated domain (linear)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            if (!ok[i]) continue;
            const float sk2 = bf_f(__ldg(sink + prow[i])) * kLog2e;
            const float mf = (l[i] > 0.0f) ? fmaxf(m[i], sk2) : sk2;
            const float a = (l[i] > 0.0f) ? exp2f(m[i] - mf) : 0.0f;
            const float denom = l[i] * a + exp2f(sk2 - mf);
            const float inv_d = a / denom;
            const __nv_bfloat16* gr = gate + prow[i] * kDim;
            __nv_bfloat16* dst = out + prow[i] * kDim;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const int d0 = 8 * n + 2 * t;
                const float y0 = acc[n][2 * i] * inv_d;
                const float y1 = acc[n][2 * i + 1] * inv_d;
                const float gv0 = bf_f(__ldg(gr + d0));
                const float gv1 = bf_f(__ldg(gr + d0 + 1));
                const float o0 = y0 * (1.0f / (1.0f + expf(-gv0)));
                const float o1 = y1 * (1.0f / (1.0f + expf(-gv1)));
                *reinterpret_cast<__nv_bfloat162*>(dst + d0) = __floats2bfloat162_rn(o0, o1);
            }
        }
    }
}

template <int G, int RB>
__global__ void __launch_bounds__(256, 1) attn_g3_prefill_il_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const float* __restrict__ rel_r,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ kv_base,
    const uint8_t* __restrict__ host_kv_slab,
    int32_t vram_blocks,
    const int32_t* __restrict__ block_table,
    __nv_bfloat16* __restrict__ out,
    int pos0, int rows,
    int visit_sub_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha_log, int k4v4) {
    attn_g3_prefill_il_body<G, RB, -1>(q_raw, q_scale, rel_tab, rel_r, rel_proj, sink, gate, kv_base, host_kv_slab, vram_blocks,
                                       block_table, out, pos0, rows, visit_sub_idx, num_global_visits, heads, kv_heads,
                                       rel_extent, qk_clip, floor_pos, alpha_log, k4v4, nullptr, 0, 0);
}

// The two launches of the tail split (bias from rel_tab): PH = 1 prefix launch, PH = 0 main launch.
template <int G, int PH>
__global__ void __launch_bounds__(256, 1) attn_g3_prefill_tail_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ kv_base,
    const uint8_t* __restrict__ host_kv_slab,
    int32_t vram_blocks,
    const int32_t* __restrict__ block_table,
    __nv_bfloat16* __restrict__ out,
    int pos0, int rows,
    int visit_sub_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha_log, int k4v4,
    float* __restrict__ carry, int split_first, int split_tiles) {
    attn_g3_prefill_il_body<G, 0, PH>(q_raw, q_scale, rel_tab, nullptr, nullptr, sink, gate, kv_base, host_kv_slab, vram_blocks,
                                      block_table, out, pos0, rows, visit_sub_idx, num_global_visits, heads, kv_heads,
                                      rel_extent, qk_clip, floor_pos, alpha_log, k4v4, carry, split_first, split_tiles);
}

// Split-K FlashDecoding Global Paged Attention for 1 <= rows <= 8 (saturates all 34 SMs at 2K..128K!)
template <int G>
__global__ void __launch_bounds__(256) attn_k8v4_global_verify_split_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const uint8_t* __restrict__ kv_base,
    const uint8_t* __restrict__ host_kv_slab,
    int32_t vram_blocks,
    const int32_t* __restrict__ block_table,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int pos0, int rows, int num_splits,
    int visit_sub_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, int k4v4,
    const DecodeStepMeta* __restrict__ d_meta) {
    constexpr int kTileK = 16;
    __shared__ float sm_k[kTileK][128];
    __shared__ float sm_v[kTileK][128];

    const int eff_pos0 = d_meta ? d_meta->pos : pos0;
    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;  // 0..7 = query row
    const int lane = threadIdx.x & 31;
    const bool valid_row = (warp < rows);
    const int pos = eff_pos0 + warp;

    const int total_keys = eff_pos0 + rows;
    const int chunk = (total_keys + num_splits - 1) / num_splits;
    const int k_lo = split * chunk;
    const int k_hi = min(total_keys, k_lo + chunk);

    const float tau = valid_row
                          ? (1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)))
                          : 1.0f;
    const float attn_scale = rsqrtf(128.0f);

    float qv[G][4];
    float m_w[G];
    float l_w[G];
    float o_w[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_w[g] = -INFINITY;
        l_w[g] = 0.0f;
        o_w[g][0] = o_w[g][1] = o_w[g][2] = o_w[g][3] = 0.0f;
        if (valid_row) {
            const int h = kvh * G + g;
            const __nv_bfloat16* qr = q_raw + (static_cast<size_t>(warp) * heads + h) * 128;
            float q_ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[g][i] = bf_f(__ldg(qr + lane * 4 + i)) * bf_f(__ldg(q_scale + h * 128 + lane * 4 + i));
                q_ss = __fmaf_rn(qv[g][i], qv[g][i], q_ss);
            }
            const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qc = bf_round(qv[g][i] * q_fac);
                qv[g][i] = bf_round(qc * tau) * attn_scale;
            }
            if (k4v4 & 2) kv_rotate_fwd(qv[g], lane);  // rotated-domain keys (global k3v3)
        }
    }

    const int g_idx = lane >> 3;
    const size_t tok_bytes = kv_tok_bytes(k4v4, true, kv_heads);
    const size_t visit_stride = 16ULL * tok_bytes;

    for (int kt = k_lo; kt < k_hi; kt += kTileK) {
        for (int t = warp; t < kTileK; t += 8) {
            const int kp = kt + t;
            if (kp < k_hi) {
                const int blk_idx = kp >> 4;
                const int tok_in_blk = kp & 15;
                const int32_t phys_blk = __ldg(block_table + blk_idx);
                const uint8_t* tok_ptr = global_kv_tok_ptr_ro(
                    kv_base, host_kv_slab, vram_blocks, phys_blk,
                    visit_sub_idx, num_global_visits, tok_in_blk, visit_stride, tok_bytes);
                float k0, k1, k2, k3, v0, v1, v2, v3;
                dequant_kv_any<true, true>(tok_ptr, kvh, lane, g_idx, kv_heads, k4v4, k0, k1, k2, k3, v0, v1, v2, v3);
                sm_k[t][lane * 4 + 0] = k0;
                sm_k[t][lane * 4 + 1] = k1;
                sm_k[t][lane * 4 + 2] = k2;
                sm_k[t][lane * 4 + 3] = k3;
                sm_v[t][lane * 4 + 0] = v0;
                sm_v[t][lane * 4 + 1] = v1;
                sm_v[t][lane * 4 + 2] = v2;
                sm_v[t][lane * 4 + 3] = v3;
            }
        }
        __syncthreads();

        if (valid_row) {
            const int t_max = min(kTileK, k_hi - kt);
            for (int t = 0; t < t_max; ++t) {
                const int kp = kt + t;
                if (kp > pos) continue;
                const float4 kv4 = *reinterpret_cast<const float4*>(&sm_k[t][lane * 4]);
                const float4 vv4 = *reinterpret_cast<const float4*>(&sm_v[t][lane * 4]);
                const int dist = pos - kp;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float dot = __fmaf_rn(qv[g][0], kv4.x,
                                          __fmaf_rn(qv[g][1], kv4.y,
                                                    __fmaf_rn(qv[g][2], kv4.z, qv[g][3] * kv4.w)));
                    float score = warp_sum(dot);
                    if (rel_tab && dist < rel_extent) {
                        const size_t rh = static_cast<size_t>(warp) * heads + kvh * G + g;
                        score += bf_f(__ldg(rel_tab + rh * rel_extent + dist));
                    }
                    const float m_new = fmaxf(m_w[g], score);
                    const float a = (l_w[g] > 0.0f) ? expf(m_w[g] - m_new) : 0.0f;
                    const float b = expf(score - m_new);
                    l_w[g] = l_w[g] * a + b;
                    m_w[g] = m_new;
                    o_w[g][0] = __fmaf_rn(b, vv4.x, o_w[g][0] * a);
                    o_w[g][1] = __fmaf_rn(b, vv4.y, o_w[g][1] * a);
                    o_w[g][2] = __fmaf_rn(b, vv4.z, o_w[g][2] * a);
                    o_w[g][3] = __fmaf_rn(b, vv4.w, o_w[g][3] * a);
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int h = kvh * G + g;
            const size_t idx = (static_cast<size_t>(warp) * heads + h) * kAttnMaxSplits + split;
            if (lane == 0) part_ml[idx] = make_float2(m_w[g], l_w[g]);
            float* dst_o = part_o + idx * 128;
            if (k4v4 & 2) kv_rotate_inv(o_w[g][0], o_w[g][1], o_w[g][2], o_w[g][3], lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) dst_o[lane * 4 + i] = o_w[g][i];
        }
    }
}

__global__ void __launch_bounds__(128) attn_k8v4_global_verify_merge_kernel(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int heads, int num_splits) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int d = threadIdx.x;
    const size_t rh = static_cast<size_t>(row) * heads + h;
    const float sk = bf_f(__ldg(sink + rh));

    float mf = sk;
    float2 ml[kAttnMaxSplits];
    const size_t base_idx = rh * kAttnMaxSplits;
    for (int s = 0; s < num_splits; ++s) {
        ml[s] = __ldg(part_ml + base_idx + s);
        if (ml[s].y > 0.0f) mf = fmaxf(mf, ml[s].x);
    }
    float denom = expf(sk - mf);
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        if (ml[s].y > 0.0f) {
            const float w = expf(ml[s].x - mf);
            denom += ml[s].y * w;
            acc = __fmaf_rn(__ldg(part_o + (base_idx + s) * 128 + d), w, acc);
        }
    }
    const float y = acc / denom;
    const float gv = bf_f(__ldg(gate + rh * 128 + d));
    out[rh * 128 + d] = to_bf(y * (1.0f / (1.0f + expf(-gv))));
}

// =============================================================================
// 10a'. Local (SWA) prefill attention with cp.async-staged raw KV and relative bias
//      (same math as attn_k8v4_prefill_tc_kernel<false, G> for 4-bit keys, kv code bit 0)
//      One tile ahead, the 144 B of each key (K codes, V codes, K scales, V scales of this KV head) and the
//      bias values of the tile for each (row, head) pair of the CTA go to shared memory with cp.async. The dequant
//      reads shared memory; the bias read is a shared-memory read. The CTA / warp to (row, head) mapping, the
//      64-key tile grid (from blk_lo), the tiles each warp computes, the mma k-step order, the online-softmax
//      rescale points, the exp2f inputs and the accumulation order are those of attn_k8v4_prefill_tc_kernel:
//      the outputs are bit-identical. Interior tiles (every key live for the 16 pairs of the warp and every
//      distance < rel_extent) skip the mask selects; the arithmetic of each live score is unchanged.
// =============================================================================
__device__ __forceinline__ void lpf_cp16(uint32_t smem_addr, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem) : "memory");
}
__device__ __forceinline__ void lpf_cp8(uint32_t smem_addr, const void* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr), "l"(gmem) : "memory");
}
__device__ __forceinline__ void lpf_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void lpf_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

constexpr int kLpfRaw = 144;     // staged key: [K codes 64][V codes 64][K scales 8][V scales 8]
constexpr int kLpfBiasLd = 72;   // staged bias values per (row, head) pair and stage (64 + 7 alignment, padded)
// BF16 K + V tile (also the Q prep buffer), 2 raw KV stages, 2 bias stages
constexpr size_t kLpfSmemBytes = 32768 + 2 * 64 * kLpfRaw + 2 * 128 * kLpfBiasLd * 2;
constexpr size_t kLpfRbSmemBytes = 32768 + 2 * 64 * kLpfRaw + 128 * kLpfBiasLd * 2;   // RB = 1: one bias stage
static_assert(kRelbLd == kLpfBiasLd, "relb_tile writes the bias rows that the staged kernel reads");

// RB = 0: the bias pieces come from rel_tab with cp.async, one tile ahead. RB = 1: rel_tab is not used; the bias
// pieces of a tile are made from rel_r and rel_proj (relb_tile) in the dequant phase of the tile, at the places
// and with the values that the copy from the table has. The score arithmetic is the same text.
template <int G, int RB>
__global__ void __launch_bounds__(256) attn_local_prefill_staged_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const float* __restrict__ rel_r,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ kv_base,
    const uint8_t* __restrict__ swa_chunk_kv,
    __nv_bfloat16* __restrict__ out,
    int pos0, int rows, int visit_sub_idx, int window,
    int heads, int kv_heads, int rel_extent, float qk_clip) {
    constexpr int kDim = 128;
    constexpr int kKeys = 64;
    constexpr int kWarps = 8;
    constexpr int kPairs = kWarps * 16;
    constexpr float kLog2e = 1.4426950408889634f;

    extern __shared__ __align__(16) uint8_t lpf_smem[];
    uint16_t* sm_kv = reinterpret_cast<uint16_t*>(lpf_smem);
    uint16_t* sm_k = sm_kv;
    uint16_t* sm_v = sm_kv + kKeys * kDim;
    uint8_t* sm_raw = lpf_smem + 32768;
    uint16_t* sm_bias = reinterpret_cast<uint16_t*>(lpf_smem + 32768 + 2 * kKeys * kLpfRaw);

    const int total = rows * G;
    const int m0 = static_cast<int>(blockIdx.x) * kPairs;
    if (m0 >= total) return;
    const int kvh = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // Phase 1: this CTA's <= 128 Q vectors (scale -> L2 clip -> BF16) into sm_kv (as the reference kernel)
    for (int p = warp; p < kPairs; p += kWarps) {
        const int mr = m0 + p;
        uint2 q_u2 = make_uint2(0u, 0u);
        if (mr < total) {
            const int lr = mr / G;
            const int gg = mr - lr * G;
            const int h = kvh * G + gg;
            const __nv_bfloat16* qr = q_raw + (static_cast<size_t>(lr) * heads + h) * kDim;
            float qv[4];
            float q_ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] = bf_f(__ldg(qr + lane * 4 + i)) * bf_f(__ldg(q_scale + h * kDim + lane * 4 + i));
                q_ss = __fmaf_rn(qv[i], qv[i], q_ss);
            }
            const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
            float qf[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) qf[i] = bf_round(qv[i] * q_fac);
            q_u2 = make_uint2(pack_bf16_pair(qf[0], qf[1]), pack_bf16_pair(qf[2], qf[3]));
        }
        *reinterpret_cast<uint2*>(sm_kv + p * kDim + lane * 4) = q_u2;
    }
    __syncthreads();

    const int w0 = m0 + warp * 16;
    const bool busy = (w0 < total);
    const bool w_full = (w0 + 15 < total);
    const int w_first = pos0 + w0 / G;
    const int w_last = pos0 + min(w0 + 15, total - 1) / G;
    const int w_lo_min = max(0, w_first - window + 1);
    const int w_lo_max = max(0, w_last - window + 1);

    int pos[2], row_lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = (mr < total);
        const int lr = ok[i] ? (mr / G) : 0;
        const int gg = ok[i] ? (mr - lr * G) : 0;
        pos[i] = ok[i] ? (pos0 + lr) : -1;
        row_lo[i] = max(0, pos[i] - window + 1);
        prow[i] = static_cast<size_t>(lr) * heads + kvh * G + gg;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                sm_kv + (warp * 16 + g + i * 8) * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }
    __syncthreads();

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    const int blk_lo = max(0, pos0 + (m0 / G) - window + 1);
    const int blk_hi = pos0 + min(m0 + kPairs - 1, total - 1) / G;

    const float attn_scale = rsqrtf(128.0f);
    const int g_idx = lane >> 3;
    const int k_row = lane & 7;
    const int k_pc = lane >> 3;
    const int v_row = lane & 15;
    const int v_pc = lane >> 4;

    const size_t tok_bytes = static_cast<size_t>(kv_heads) * kLpfRaw;
    const bool bias_on = RB ? (rel_r != nullptr) : (rel_tab != nullptr);

    // cp.async of tile ktn into stage st: 4 threads per key (K and V code pieces of 16 B; threads 0 / 1 of a key
    // also the K / V scales of 8 B), then the bias pieces (16 B = 8 values) of each pair's distance range.
    auto issue = [&](int ktn, int st) {
        {
            uint8_t* rs = sm_raw + st * (kKeys * kLpfRaw);
            const int key = static_cast<int>(threadIdx.x) >> 2;
            const int sub = static_cast<int>(threadIdx.x) & 3;
            const int kp = ktn + key;
            if (kp <= blk_hi) {
                const uint8_t* tp;
                if (swa_chunk_kv && kp >= pos0) {
                    tp = swa_chunk_kv + static_cast<size_t>(kp - pos0) * tok_bytes;
                } else {
                    int s = (ktn % window) + key;  // == kp % window (key < 64 <= window)
                    if (s >= window) s -= window;
                    tp = kv_base + (static_cast<size_t>(visit_sub_idx) * window + s) * tok_bytes;
                }
                const uint32_t d = smem_u32(rs + key * kLpfRaw);
                lpf_cp16(d + sub * 16, tp + kvh * 64 + sub * 16);
                lpf_cp16(d + 64 + sub * 16, tp + kv_heads * 72 + kvh * 64 + sub * 16);
                if (sub < 2) lpf_cp8(d + 128 + sub * 8, tp + (sub ? kv_heads * 136 : kv_heads * 64) + kvh * 8);
            }
        }
        if (!RB && bias_on) {
            uint16_t* bs = sm_bias + st * (kPairs * kLpfBiasLd);
            for (int p = threadIdx.x; p < kPairs * 9; p += 256) {
                const int pl = p / 9;
                const int piece = p - pl * 9;
                const int mr = m0 + pl;
                if (mr >= total) continue;
                const int lr = mr / G;
                const int gg = mr - lr * G;
                const int dmax = pos0 + lr - ktn;
                const int base = min(max(dmax - (kKeys - 1), 0), rel_extent - 1) & ~7;
                const int e0 = base + piece * 8;
                if (e0 >= rel_extent || e0 > dmax) continue;
                const size_t pr = static_cast<size_t>(lr) * heads + kvh * G + gg;
                lpf_cp16(smem_u32(bs + pl * kLpfBiasLd + piece * 8), rel_tab + pr * rel_extent + e0);
            }
        }
    };

    int st = 0;
    issue(blk_lo, 0);
    lpf_commit();
    for (int kt = blk_lo; kt <= blk_hi; kt += kKeys, st ^= 1) {
        lpf_wait_all();
        __syncthreads();  // tile kt staged and visible; every warp is done with the previous tile
        if (kt + kKeys <= blk_hi) issue(kt + kKeys, st ^ 1);
        lpf_commit();

        // Dequantize the 64 staged keys into XOR-swizzled BF16 tiles (8 keys / warp), as dequant_kv4_lane
#pragma unroll
        for (int ti = warp; ti < kKeys; ti += kWarps) {
            const int kp = kt + ti;
            const int dst_off = fa_swizzle_piece(ti, lane >> 1) + (lane & 1) * 4;
            uint2 ku2 = make_uint2(0u, 0u);
            uint2 vu2 = make_uint2(0u, 0u);
            if (kp <= blk_hi) {
                const uint8_t* rs = sm_raw + st * (kKeys * kLpfRaw) + ti * kLpfRaw;
                const float k_sc = __half2float(reinterpret_cast<const __half*>(rs + 128)[g_idx]);
                const uint32_t k_pack = reinterpret_cast<const uint16_t*>(rs)[lane];
                const float k0 = static_cast<float>(static_cast<int>(k_pack & 0xfu) - 8) * k_sc;
                const float k1 = static_cast<float>(static_cast<int>((k_pack >> 4) & 0xfu) - 8) * k_sc;
                const float k2 = static_cast<float>(static_cast<int>((k_pack >> 8) & 0xfu) - 8) * k_sc;
                const float k3 = static_cast<float>(static_cast<int>((k_pack >> 12) & 0xfu) - 8) * k_sc;
                const float v_sc = __half2float(reinterpret_cast<const __half*>(rs + 136)[g_idx]);
                const uint32_t v_pack = reinterpret_cast<const uint16_t*>(rs + 64)[lane];
                const float v0 = static_cast<float>(static_cast<int>(v_pack & 0xfu) - 8) * v_sc;
                const float v1 = static_cast<float>(static_cast<int>((v_pack >> 4) & 0xfu) - 8) * v_sc;
                const float v2 = static_cast<float>(static_cast<int>((v_pack >> 8) & 0xfu) - 8) * v_sc;
                const float v3 = static_cast<float>(static_cast<int>((v_pack >> 12) & 0xfu) - 8) * v_sc;
                ku2 = make_uint2(pack_bf16_pair(k0, k1), pack_bf16_pair(k2, k3));
                vu2 = make_uint2(pack_bf16_pair(v0, v1), pack_bf16_pair(v2, v3));
            }
            *reinterpret_cast<uint2*>(sm_k + dst_off) = ku2;
            *reinterpret_cast<uint2*>(sm_v + dst_off) = vu2;
        }
        if (RB && bias_on) {
            relb_tile_call<G>(rel_r, rel_proj, sm_bias, kt, m0, total, pos0, kvh, kv_heads, rel_extent, window - 1);
        }
        __syncthreads();

        if (busy && kt <= w_last && (kt + kKeys - 1 >= w_lo_min)) {
            // 1. Q @ K^T via Tensor Cores (16 x 64 scores)
            float sc[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    ldmatrix4(b, smem_u32(sm_k + fa_swizzle_piece(8 * j + k_row, 2 * k + k_pc)));
                    mma_bf16_m16n8k16(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    mma_bf16_m16n8k16(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }

            // 2. Scale + SWA mask + RelBias + online-softmax max
            float mx[2] = {-INFINITY, -INFINITY};
            int bbase[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) bbase[i] = min(max(pos[i] - kt - (kKeys - 1), 0), rel_extent - 1) & ~7;
            const uint16_t* bs = sm_bias + (RB ? 0 : st) * (kPairs * kLpfBiasLd);
            const bool interior = w_full && kt >= w_lo_max && kt + kKeys - 1 <= w_first && w_last - kt < rel_extent;
            if (interior) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int d = pos[i] - (kt + 8 * j + 2 * t + (e & 1));
                        const float bias = bias_on ? bf_u16(bs[(warp * 16 + g + i * 8) * kLpfBiasLd + (d - bbase[i])]) : 0.0f;
                        sc[j][e] = (sc[j][e] * attn_scale + bias) * kLog2e;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp >= row_lo[i] && kp <= pos[i];
                        const int d = pos[i] - kp;
                        const float bias = (live && bias_on && d < rel_extent)
                                               ? bf_u16(bs[(warp * 16 + g + i * 8) * kLpfBiasLd + (d - bbase[i])])
                                               : 0.0f;
                        sc[j][e] = live ? ((sc[j][e] * attn_scale + bias) * kLog2e) : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            }

            float alpha[2], mu[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = (mn == -INFINITY) ? 0.0f : mn;
                alpha[i] = (m[i] == -INFINITY) ? 0.0f : exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }

            // 3. Softmax exp2f -> BF16 P fragments + rescale running acc
            uint32_t pk[8][2];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint16_t p[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const float ev = exp2f(sc[j][e] - mu[i]);
                    p[e] = __bfloat16_as_ushort(__float2bfloat16_rn(ev));
                    l[i] += bf_u16(p[e]);
                }
                pk[j][0] = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
                pk[j][1] = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }

            // 4. P @ V via Tensor Cores (ldmatrix.trans on sm_v)
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0];
                const uint32_t a1 = pk[2 * u][1];
                const uint32_t a2 = pk[2 * u + 1][0];
                const uint32_t a3 = pk[2 * u + 1][1];
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    ldmatrix4t(b, smem_u32(sm_v + fa_swizzle_piece(16 * u + v_row, n + v_pc)));
                    mma_bf16_m16n8k16(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    mma_bf16_m16n8k16(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
    }

    // Epilogue: fold sink logit + apply sigmoid(gate) + write BF16 pairs
    if (busy) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            if (!ok[i]) continue;
            const float sk2 = bf_f(__ldg(sink + prow[i])) * kLog2e;
            const float mf = (l[i] > 0.0f) ? fmaxf(m[i], sk2) : sk2;
            const float a = (l[i] > 0.0f) ? exp2f(m[i] - mf) : 0.0f;
            const float denom = l[i] * a + exp2f(sk2 - mf);
            const float inv_d = a / denom;
            const __nv_bfloat16* gr = gate + prow[i] * kDim;
            __nv_bfloat16* dst = out + prow[i] * kDim;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const int d0 = 8 * n + 2 * t;
                const float y0 = acc[n][2 * i] * inv_d;
                const float y1 = acc[n][2 * i + 1] * inv_d;
                const float gv0 = bf_f(__ldg(gr + d0));
                const float gv1 = bf_f(__ldg(gr + d0 + 1));
                const float o0 = y0 * (1.0f / (1.0f + expf(-gv0)));
                const float o1 = y1 * (1.0f / (1.0f + expf(-gv1)));
                *reinterpret_cast<__nv_bfloat162*>(dst + d0) = __floats2bfloat162_rn(o0, o1);
            }
        }
    }
}

// =============================================================================
// 10b. Fast Global k3v3 Split Attention (decode, verify with 1 row, verify with 2..8 rows)
// =============================================================================
// Bit-identical replacements of attn_k8v4_decode_meta_kernel<true, 3> and of
// attn_k8v4_global_verify_split_kernel<3> with rows = 1 for the k3v3 global KV code: same grid, same chains, and
// every chain keeps the fp32 operation order of the reference kernels (tests/test_attn_global_fast.cu compares
// part_o, part_ml and the merged output bit for bit). Measured cost model on sm_89 (RTX 4060 Ti): shared memory has
// one port per SM (a float4 load costs about 17 ALU warp instructions, bank conflicts serialize), a shuffle costs
// about 11, and the 6 global byte loads per lane and key of the reference cost more than the rest of its loop.
//
// ---- Verify with 1 row: one chain per q head and split, software-pipelined on tiles of kFaT keys ----
//   fetch  : 8 cp.async per key (104 B of this KV head) into a ring of raw tiles
//   decode : 8 dims per task, (code - 3.5) * scale through a 64-entry pair table (exact, the values of
//            dequant_k3v3_lane<true>)
//   dot    : one lane per (key, lane quarter): the per-lane FMA chain of the reference for 8 of its 32 lanes, the
//            xor 16, 8, 4 levels of warp_sum in registers, the xor 2 and xor 1 levels by two shuffles
//   softmax: one lane per (key, q head): running max folded in key order, then the two expf of the reference
//            (the expf of the max ratio is skipped when the max did not move: expf(+-0) == 1)
//   v-acc  : lanes = dims as in the reference, walks the keys of the tile in order: l = l * a + b,
//            o = fma(b, v, o * a) (o * a is skipped when a == 1, which is exact)
// Step k runs fetch(k + kFaLead), decode K(k), dot(k - 1), softmax(k - 2), decode V(k - 2) and v-acc(k - 3)
// between two barriers. Warps 0..2: v-acc of q head warp (+ one decode pass); warps 3..5: dot of q head warp - 3
// (+ one decode pass); warp 6: softmax + fetch of keys 0..3; warp 7: two decode passes + fetch of keys 4..7.
// Decode passes: 32 tasks of 8 dims; passes 0..3 = K of tile k, passes 4..7 = V of tile k - 2.
constexpr int kFaT = 8;                    // keys per tile
constexpr int kFaLead = 2;                 // fetch lead in tiles
constexpr int kFaRing = kFaLead + 3;       // raw tiles alive: k - 2 .. k + kFaLead
static_assert(kFaLead == 2, "the prologue and the cp.async.wait_group count are written for a lead of 2 tiles");

static size_t fa_smem_bytes() {
    constexpr int G = 3;
    return 4ULL * (4 * kFaT * 128 + G * 128) + 512 + static_cast<size_t>(kFaRing) * kFaT * 104 + 24ULL * kFaT * G + 16ULL * G;
}

// v-acc of one tile for the 4 dims of one lane: ab = (expf(m_prev - m), b) of the keys (stride 3), v = V rows.
__device__ __forceinline__ void fa_vacc_tile(float (&o)[4], float& l, const float2* __restrict__ ab,
                                             const float* __restrict__ v, int t_end) {
    for (int t = 0; t < t_end; ++t) {
        const float2 e = ab[t * 3];
        const float a = (l > 0.0f) ? e.x : 0.0f;
        const float b = e.y;
        l = l * a + b;
        const float4 vv = *reinterpret_cast<const float4*>(v + t * 128);
        if (a == 1.0f) {
            o[0] = __fmaf_rn(b, vv.x, o[0]);
            o[1] = __fmaf_rn(b, vv.y, o[1]);
            o[2] = __fmaf_rn(b, vv.z, o[2]);
            o[3] = __fmaf_rn(b, vv.w, o[3]);
        } else {
            o[0] = __fmaf_rn(b, vv.x, o[0] * a);
            o[1] = __fmaf_rn(b, vv.y, o[1] * a);
            o[2] = __fmaf_rn(b, vv.z, o[2] * a);
            o[3] = __fmaf_rn(b, vv.w, o[3] * a);
        }
    }
}

__global__ void __launch_bounds__(256, 4) attn_k3v3_global_verify1_fast_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const uint8_t* __restrict__ kv_base,
    const int32_t* __restrict__ block_table,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int pos0, int num_splits,
    int visit_sub_idx, int num_global_visits,
    int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha,
    const DecodeStepMeta* __restrict__ d_meta) {
    constexpr int G = 3;
    constexpr int T = kFaT;
    constexpr int NQ = G;
    extern __shared__ __align__(16) uint8_t fa_sm[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);

    const int pos_base = d_meta ? d_meta->pos : pos0;   // query position; keys 0..pos_base
    const int total_keys = pos_base + 1;
    const int chunk = (total_keys + num_splits - 1) / num_splits;
    const int k_lo = split * chunk;
    const int k_hi = min(total_keys, k_lo + chunk);   // every key below k_hi is at or before the query position
    const int ntiles = (k_hi > k_lo) ? (k_hi - k_lo + T - 1) / T : 0;

    float* const sKV = reinterpret_cast<float*>(fa_sm);              // [tile parity][K, V][T][128]; at the end o [G][128]
    float* const sQ = sKV + 4 * T * 128;                             // [NQ][128]
    float2* const sLut = reinterpret_cast<float2*>(sQ + NQ * 128);   // [64] (code - 3.5) of two dims
    uint8_t* const sRaw = reinterpret_cast<uint8_t*>(sLut + 64);     // [kFaRing][T][96] lo2 / hi1 of K and V
    uint8_t* const sRawSc = sRaw + kFaRing * T * 96;                 // [kFaRing][T][8] K and V scales
    float* const sS = reinterpret_cast<float*>(sRawSc + kFaRing * T * 8);   // scores [tile parity][T][NQ]
    float2* const sAB = reinterpret_cast<float2*>(sS + 2 * T * NQ);  // (expf(m_prev - m), b) [tile parity][T][NQ]
    float* const sMc = reinterpret_cast<float*>(sAB + 2 * T * NQ);   // chain max after the tile [tile parity][G]
    float* const sMF = sMc + 2 * G;                                  // chain max [G]
    float* const sLF = sMF + G;                                      // chain l [G]

    // ---- q vectors: the reference code with lanes = dims (warps 0..2) ----
    if (warp < NQ) {
        const int h = kvh * G + warp;
        const float attn_scale = rsqrtf(128.0f);
        const float tau = 1.0f + alpha * logf(fmaxf(static_cast<float>(pos_base + 1) / floor_pos, 1.0f));
        const __nv_bfloat16* qr = q_raw + static_cast<size_t>(h) * 128;
        float qv[4];
        float q_ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] = bf_f(__ldg(qr + lane * 4 + i)) * bf_f(__ldg(q_scale + h * 128 + lane * 4 + i));
            q_ss = __fmaf_rn(qv[i], qv[i], q_ss);
        }
        const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float qc = bf_round(qv[i] * q_fac);
            qv[i] = bf_round(qc * tau) * attn_scale;
        }
        kv_rotate_fwd(qv, lane);
        *reinterpret_cast<float4*>(sQ + warp * 128 + lane * 4) = make_float4(qv[0], qv[1], qv[2], qv[3]);
    }
    if (tid < G) sMF[tid] = -INFINITY;
    if (tid >= 64 && tid < 128) {   // pair table: index = lo2 of two dims | hi1 of two dims << 4
        const int i = tid - 64;
        const float c0 = static_cast<float>((i & 3) | (((i >> 4) & 1) << 2)) - 3.5f;
        const float c1 = static_cast<float>(((i >> 2) & 3) | (((i >> 5) & 1) << 2)) - 3.5f;
        sLut[i] = make_float2(c0, c1);
    }
    const float e0 = expf(0.0f);

    const size_t tok_bytes = static_cast<size_t>(kv_heads) * 104;
    const size_t visit_stride = 16ULL * tok_bytes;

    // v-acc lanes (warps 0..2): chain = q head = warp, dims lane * 4 .. lane * 4 + 3
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float l_acc = 0.0f;

    // Task ft = key * 8 + piece of tile n (ring slot rs): one cp.async (pieces 0..5: 16 B, 6..7: 4 B).
    auto fetch = [&](int n, int rs, int ft) {
        const int t = ft >> 3;
        const int p = ft & 7;
        const int kp = k_lo + n * T + t;
        if (kp < k_hi) {
            const int32_t phys_blk = __ldg(block_table + (kp >> 4));
            const uint8_t* tok = kv_base +
                                 (static_cast<size_t>(phys_blk) * num_global_visits + visit_sub_idx) * visit_stride +
                                 static_cast<size_t>(kp & 15) * tok_bytes;
            const int slot = rs * T + t;
            if (p < 6) {
                const int kv = p / 3;
                const int part = p - kv * 3;   // 0, 1: lo2 halves; 2: hi1
                const int src_off = kv_heads * 48 * kv + (part < 2 ? kvh * 32 + part * 16 : kv_heads * 32 + kvh * 16);
                const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sRaw + slot * 96 + p * 16));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(tok + src_off));
            } else {
                const int kv = p - 6;
                const int src_off = kv_heads * (96 + 4 * kv) + kvh * 4;
                const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sRawSc + slot * 8 + 4 * kv));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(sa), "l"(tok + src_off));
            }
        }
    };

    // Task dt = key * 16 + j of tile n (ring slot rs): dims 8j..8j+7 of K (which = 0) or V (which = 1).
    auto decode = [&](int n, int rs, int dt, int which) {
        const int t = dt >> 4;
        const int j = dt & 15;
        if (n >= 0 && k_lo + n * T + t < k_hi) {
            const int slot = rs * T + t;
            const uint8_t* raw = sRaw + slot * 96 + which * 48;
            const uint32_t lo = *reinterpret_cast<const uint16_t*>(raw + 2 * j);
            const uint32_t hi = static_cast<uint32_t>(raw[32 + j]) << 4;
            const float sc = e4m3_pos_decode(sRawSc[slot * 8 + which * 4 + (j >> 2)]);
            float4* dst = reinterpret_cast<float4*>(sKV + (((n & 1) * 2 + which) * T + t) * 128 + 8 * j);
            const float2 p0 = sLut[(lo & 15u) | (hi & 0x30u)];
            const float2 p1 = sLut[((lo >> 4) & 15u) | ((hi >> 2) & 0x30u)];
            const float2 p2 = sLut[((lo >> 8) & 15u) | ((hi >> 4) & 0x30u)];
            const float2 p3 = sLut[(lo >> 12) | ((hi >> 6) & 0x30u)];
            dst[0] = make_float4(p0.x * sc, p0.y * sc, p1.x * sc, p1.y * sc);
            dst[1] = make_float4(p2.x * sc, p2.y * sc, p3.x * sc, p3.y * sc);
        }
    };

    // ---- prologue: raw tiles 0..kFaLead-1 in flight ----
    if (tid < T * 8) {
        fetch(0, 0, tid);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    if (tid < T * 8) {
        fetch(1, 1, tid);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 1;\n" ::);
    __syncthreads();

    // ring slots of tile k (K decode), tile k - 2 (V decode) and tile k + kFaLead (fetch)
    int rs_k = 0, rs_v = kFaRing - 2, rs_f = kFaLead;
    for (int k = 0; k < ntiles + 3; ++k) {
        if (warp < 3) {
            // v-acc of tile k - 3
            const int n = k - 3;
            if (n >= 0 && n < ntiles) {
                const int t_end = min(T, k_hi - (k_lo + n * T));
                fa_vacc_tile(o_acc, l_acc, sAB + (n & 1) * T * NQ + warp, sKV + ((n & 1) * 2 + 1) * T * 128 + lane * 4, t_end);
            }
            decode(k < ntiles ? k : -1, rs_k, tid, 0);            // K passes 0..2
        } else if (warp < 6) {
            // scores of tile k - 1, q head warp - 3; lane = key * 4 + quarter
            const int n = k - 1;
            const int qi = warp - 3;
            const int qtr = lane & 3;
            const int t = lane >> 2;
            const int kp = k_lo + n * T + t;
            const bool act = (n >= 0) && (kp < k_hi);
            float s = 0.0f;
            if (act) {
                const float4* kp4 = reinterpret_cast<const float4*>(sKV + ((n & 1) * 2 * T + t) * 128) + qtr;
                const float4* qp4 = reinterpret_cast<const float4*>(sQ + qi * 128) + qtr;
                float x[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 k4 = kp4[4 * u];
                    const float4 q4 = qp4[4 * u];
                    x[u] = __fmaf_rn(q4.x, k4.x, __fmaf_rn(q4.y, k4.y, __fmaf_rn(q4.z, k4.z, q4.w * k4.w)));
                }
                // warp_sum levels xor 16, 8, 4 of lanes qtr + 4u
#pragma unroll
                for (int u = 0; u < 4; ++u) x[u] = x[u] + x[u + 4];
#pragma unroll
                for (int u = 0; u < 2; ++u) x[u] = x[u] + x[u + 2];
                s = x[0] + x[1];
            }
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (act && qtr == 0) {
                const int dist = pos_base - kp;
                if (rel_tab && dist < rel_extent) {
                    s += bf_f(__ldg(rel_tab + static_cast<size_t>(kvh * G + qi) * rel_extent + dist));
                }
                sS[((n & 1) * T + t) * NQ + qi] = s;
            }
            if (warp == 3) decode(k < ntiles ? k : -1, rs_k, tid, 0);                       // K pass 3
            else decode((k - 2 < ntiles) ? k - 2 : -1, rs_v, tid - 128, 1);                 // V passes 0..1
        } else if (warp == 6) {
            // softmax terms of tile k - 2; lane = q head * T + key
            const int n = k - 2;
            const int t = lane & (T - 1);
            const int qi = lane >> 3;
            if (n >= 0 && n < ntiles && qi < NQ) {
                const int t_end = min(T, k_hi - (k_lo + n * T));
                if (t < t_end) {
                    const float* sc = sS + (n & 1) * T * NQ + qi;
                    float mp = (n == 0) ? -INFINITY : sMc[((n - 1) & 1) * G + qi];
                    for (int j = 0; j < t; ++j) mp = fmaxf(mp, sc[j * NQ]);
                    const float s = sc[t * NQ];
                    const float mn = fmaxf(mp, s);
                    float ea = e0;
                    if (mp != mn) ea = expf(mp - mn);
                    const float b = expf(s - mn);
                    sAB[((n & 1) * T + t) * NQ + qi] = make_float2(ea, b);
                    if (t + 1 == t_end) {
                        sMc[(n & 1) * G + qi] = mn;
                        sMF[qi] = mn;
                    }
                }
            }
            if (k + kFaLead < ntiles) fetch(k + kFaLead, rs_f, lane);                        // keys 0..3
        } else {
            const int nv = (k - 2 < ntiles) ? k - 2 : -1;
            decode(nv, rs_v, lane + 64, 1);                                                  // V pass 2
            decode(nv, rs_v, lane + 96, 1);                                                  // V pass 3
            if (k + kFaLead < ntiles) fetch(k + kFaLead, rs_f, lane + 32);                   // keys 4..7
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        rs_k = (rs_k == kFaRing - 1) ? 0 : rs_k + 1;
        rs_v = (rs_v == kFaRing - 1) ? 0 : rs_v + 1;
        rs_f = (rs_f == kFaRing - 1) ? 0 : rs_f + 1;
    }

    // ---- chain results to shared memory, then the reference epilogue with lanes = dims ----
    if (warp < G) {
        *reinterpret_cast<float4*>(sKV + warp * 128 + lane * 4) = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
        if (lane == 0) sLF[warp] = l_acc;
    }
    __syncthreads();

    if (warp < G) {
        const int g = warp;
        const int h = kvh * G + g;
        const size_t idx = static_cast<size_t>(h) * kAttnMaxSplits + split;
        float* dst_o = part_o + idx * 128;
        if (lane == 0) part_ml[idx] = make_float2(sMF[g], sLF[g]);
        float4 o = *reinterpret_cast<const float4*>(sKV + g * 128 + lane * 4);
        kv_rotate_inv(o.x, o.y, o.z, o.w, lane);
        dst_o[lane * 4 + 0] = o.x;
        dst_o[lane * 4 + 1] = o.y;
        dst_o[lane * 4 + 2] = o.z;
        dst_o[lane * 4 + 3] = o.w;
    }
}

// ---- Decode (rows = 1): the register layout of attn_k8v4_decode_meta_kernel<true, 3> ----
// The decode chains stay in registers, and one warp runs 2 of the 4 chains of a split at the same time: half-warp hw = lane >> 4 owns chain 2 * warp + hw, lane li = lane & 15 owns the dims of the reference
// lanes li and li + 16. Every chain keeps the reference operation order:
//   * warp_sum: the xor 16 level is the add of the two lane halves in registers, the xor 8, 4, 2, 1 levels are
//     shuffles inside the half-warp,
//   * each half-warp stages the 104 raw bytes of its next keys with 8 cp.async into a private ring (coalesced DRAM
//     traffic and a deep prefetch instead of 6 global byte loads per lane per key),
//   * expf(m - m_new) is not computed when the running max did not move (the argument is +-0, expf(+-0) == 1).
constexpr int kFdRing = 8;       // keys in flight per chain
constexpr int kFdRawTok = 112;   // K lo2 32, K hi1 16, V lo2 32, V hi1 16, K sc 4, V sc 4, pad 8
static_assert(kFdRing == 8, "the ring index mask and the cp.async.wait_group count are written for 8 slots");
constexpr int kFdRingStride = kFdRing * kFdRawTok + 64;   // bytes between the rings of two chains
static_assert(kFdRingStride >= kFdRing * kFdRawTok && kFdRingStride % 16 == 0 && (kFdRingStride / 4) % 32 == 16,
              "rings must not overlap, must keep 16 B alignment and must be 16 banks apart");

__global__ void __launch_bounds__(64) attn_k3v3_global_decode_fast_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const uint8_t* __restrict__ kv_base,
    const int32_t* __restrict__ block_table,
    const DecodeStepMeta* __restrict__ d_meta,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int num_splits, int visit_sub_idx, int num_global_visits,
    int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha) {
    constexpr int G = 3;
    // one ring per chain; kFdRingStride is 16 words modulo 32, so the two half-warps of a warp read different
    // shared-memory banks in every load
    __shared__ __align__(16) uint8_t sm_raw[4 * kFdRingStride];
    __shared__ float sm_m[G][4];
    __shared__ float sm_l[G][4];
    __shared__ float sm_o[G][4][128];

    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hw = lane >> 4;
    const int li = lane & 15;
    const int cw = warp * 2 + hw;   // chain of the split: keys t_lo + cw + 4j (the warp index of the reference)

    const int seq_len = d_meta->seq_len;
    const int pos = seq_len - 1;
    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int t_lo = split * chunk;
    const int t_hi = min(seq_len, t_lo + chunk);

    const float tau = 1.0f + alpha * logf(fmaxf(static_cast<float>(seq_len) / floor_pos, 1.0f));
    const float attn_scale = rsqrtf(128.0f);

    // q vectors: the reference code with lanes = dims, then each lane takes the values of reference lanes li, li + 16
    float qa[G][4], qb[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int h = kvh * G + g;
        float qv[4];
        float q_ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] = bf_f(__ldg(q_raw + h * 128 + lane * 4 + i)) *
                    bf_f(__ldg(q_scale + h * 128 + lane * 4 + i));
            q_ss = __fmaf_rn(qv[i], qv[i], q_ss);
        }
        const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float qc = bf_round(qv[i] * q_fac);
            qv[i] = bf_round(qc * tau) * attn_scale;
        }
        // keys are stored rotated; rotate q once instead of un-rotating every key
        kv_rotate_fwd(qv, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qa[g][i] = __shfl_sync(0xffffffffu, qv[i], li);
            qb[g][i] = __shfl_sync(0xffffffffu, qv[i], li + 16);
        }
    }

    float m_w[G];
    float l_w[G];
    float oa[G][4], ob[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_w[g] = -INFINITY;
        l_w[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) oa[g][i] = ob[g][i] = 0.0f;
    }

    const size_t tok_bytes = static_cast<size_t>(kv_heads) * 104;
    const size_t visit_stride = 16ULL * tok_bytes;
    const float e0 = expf(0.0f);
    uint8_t* const ring = sm_raw + cw * kFdRingStride;

    // Lanes li = 0..7 of the half-warp copy the 8 pieces of a key into a ring slot (pieces 0..5: 16 B, 6..7: 4 B).
    const int pk = li / 3;                  // 0: K, 1: V (li 0..5)
    const int pp = li - pk * 3;             // 0, 1: lo2 halves; 2: hi1
    const int src_off = (li < 6) ? (kv_heads * 48 * pk + (pp < 2 ? kvh * 32 + pp * 16 : kv_heads * 32 + kvh * 16))
                                 : (kv_heads * (96 + 4 * (li - 6)) + kvh * 4);
    const int dst_off = (li < 6) ? li * 16 : 96 + 4 * (li - 6);
    auto fetch = [&](int kp, int slot) {
        if (li < 8 && kp < t_hi) {
            const int32_t phys_blk = __ldg(block_table + (kp >> 4));
            const uint8_t* tok = kv_base +
                                 (static_cast<size_t>(phys_blk) * num_global_visits + visit_sub_idx) * visit_stride +
                                 static_cast<size_t>(kp & 15) * tok_bytes + src_off;
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(ring + slot * kFdRawTok + dst_off));
            if (li < 6) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(tok) : "memory");
            } else {
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(sa), "l"(tok) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // The ring holds the keys of chain steps it .. it + kFdRing - 1. Step `it` reads slot it % kFdRing and copies
    // the key of step it + kFdRing - 1 into the slot of step it - 1, never into the slot that it reads.
#pragma unroll 1
    for (int i = 0; i < kFdRing - 1; ++i) fetch(t_lo + cw + 4 * i, i);

    // the even chain of the warp has at least as many keys as the odd one
    const int rem = t_hi - t_lo - warp * 2;
    const int n_iter = rem > 0 ? (rem + 3) / 4 : 0;
    const int nib = (li & 1) * 4;
    const int gsh = (li >> 3) * 8;
    int slot = 0;
    int kp = t_lo + cw;
    for (int it = 0; it < n_iter; ++it, kp += 4) {
        fetch(kp + 4 * (kFdRing - 1), (slot + kFdRing - 1) & (kFdRing - 1));
        // All but the kFdRing - 1 newest groups of this thread are complete. cp.async.wait_group waits for the
        // groups of its own thread only, and lanes 8..15 of a half-warp read bytes that lanes 0..7 copied. The
        // warp barrier makes that read correct by construction: no lane continues before every lane of the warp
        // has passed its wait (each ring is private to a half-warp of this warp).
        asm volatile("cp.async.wait_group 7;\n" ::: "memory");
        __syncwarp();
        const bool valid = kp < t_hi;
        const uint8_t* raw = ring + slot * kFdRawTok;

        // dequant_k3v3_lane<true> on the staged bytes for reference lanes li (a) and li + 16 (b)
        float ka[4], kb[4], va[4], vb[4];
        {
            const uint64_t scw = *reinterpret_cast<const uint64_t*>(raw + 96);   // K scales 0..3, V scales 4..7
            const uint32_t ksc = static_cast<uint32_t>(scw) >> gsh;
            const uint32_t vsc = static_cast<uint32_t>(scw >> 32) >> gsh;
            const float k_sc_a = e4m3_pos_decode(ksc & 0xffu);
            const float k_sc_b = e4m3_pos_decode((ksc >> 16) & 0xffu);
            const float v_sc_a = e4m3_pos_decode(vsc & 0xffu);
            const float v_sc_b = e4m3_pos_decode((vsc >> 16) & 0xffu);
            const uint32_t k_lo_a = raw[li];
            const uint32_t k_lo_b = raw[li + 16];
            const uint32_t k_hi_a = (static_cast<uint32_t>(raw[32 + (li >> 1)]) >> nib) & 0xfu;
            const uint32_t k_hi_b = (static_cast<uint32_t>(raw[40 + (li >> 1)]) >> nib) & 0xfu;
            const uint32_t v_lo_a = raw[48 + li];
            const uint32_t v_lo_b = raw[64 + li];
            const uint32_t v_hi_a = (static_cast<uint32_t>(raw[80 + (li >> 1)]) >> nib) & 0xfu;
            const uint32_t v_hi_b = (static_cast<uint32_t>(raw[88 + (li >> 1)]) >> nib) & 0xfu;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ka[i] = (static_cast<float>(((k_lo_a >> (2 * i)) & 3u) | (((k_hi_a >> i) & 1u) << 2)) - 3.5f) * k_sc_a;
                kb[i] = (static_cast<float>(((k_lo_b >> (2 * i)) & 3u) | (((k_hi_b >> i) & 1u) << 2)) - 3.5f) * k_sc_b;
                va[i] = (static_cast<float>(((v_lo_a >> (2 * i)) & 3u) | (((v_hi_a >> i) & 1u) << 2)) - 3.5f) * v_sc_a;
                vb[i] = (static_cast<float>(((v_lo_b >> (2 * i)) & 3u) | (((v_hi_b >> i) & 1u) << 2)) - 3.5f) * v_sc_b;
            }
        }
        slot = (slot + 1) & (kFdRing - 1);

        const int dist = pos - kp;
        const bool use_rel = valid && rel_tab && dist < rel_extent;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float da = __fmaf_rn(qa[g][0], ka[0], __fmaf_rn(qa[g][1], ka[1], __fmaf_rn(qa[g][2], ka[2], qa[g][3] * ka[3])));
            const float db = __fmaf_rn(qb[g][0], kb[0], __fmaf_rn(qb[g][1], kb[1], __fmaf_rn(qb[g][2], kb[2], qb[g][3] * kb[3])));
            float score = da + db;   // warp_sum level xor 16
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) score += __shfl_xor_sync(0xffffffffu, score, o);
            if (use_rel) {
                score += bf_f(__ldg(rel_tab + static_cast<size_t>(kvh * G + g) * rel_extent + dist));
            }
            if (valid) {
                const float m_new = fmaxf(m_w[g], score);
                float ea = e0;
                if (m_w[g] != m_new) ea = expf(m_w[g] - m_new);
                const float a = (l_w[g] > 0.0f) ? ea : 0.0f;
                const float b = expf(score - m_new);
                l_w[g] = l_w[g] * a + b;
                m_w[g] = m_new;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    oa[g][i] = __fmaf_rn(b, va[i], oa[g][i] * a);
                    ob[g][i] = __fmaf_rn(b, vb[i], ob[g][i] * a);
                }
            }
        }
    }

#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (li == 0) {
            sm_m[g][cw] = m_w[g];
            sm_l[g][cw] = l_w[g];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm_o[g][cw][li * 4 + i] = oa[g][i];
            sm_o[g][cw][(li + 16) * 4 + i] = ob[g][i];
        }
    }
    __syncthreads();

    // the 4-chain merge of the reference, lanes = dims
    for (int g = warp; g < G; g += 2) {
        const int h = kvh * G + g;
        float mf = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[g][w] > 0.0f) mf = fmaxf(mf, sm_m[g][w]);
        }
        float lf = 0.0f;
        float wf[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            wf[w] = (sm_l[g][w] > 0.0f) ? expf(sm_m[g][w] - mf) : 0.0f;
            lf += sm_l[g][w] * wf[w];
        }
        const size_t idx = static_cast<size_t>(h) * kAttnMaxSplits + split;
        if (lane == 0) part_ml[idx] = make_float2(mf, lf);
        float* dst_o = part_o + idx * 128;
        float acc4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            float acc = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) acc = __fmaf_rn(sm_o[g][w][d], wf[w], acc);
            acc4[i] = acc;
        }
        kv_rotate_inv(acc4[0], acc4[1], acc4[2], acc4[3], lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst_o[lane * 4 + i] = acc4[i];
    }
}

// ---- Verify with 2..8 rows: the tile pipeline of the 1-row kernel with 4 query rows per dot warp ----
// An SM issues about 4 warp instructions per cycle and has one shared-memory port; a warp runs in order, so an
// instruction that waits for the result of the one before it stalls the warp. The arrangement keeps the number
// of warps, the shared-memory loads, the shuffles and the dependent instruction pairs per key small.
// Stages of tile n (kFaT keys), as in the 1-row kernel: fetch, decode K, dot, softmax, decode V, v-acc; step k
// runs fetch(k + 2), decode K(k), dot(k - 1), softmax(k - 2), decode V(k - 2), v-acc(k - 3) between two barriers.
// Warps (R = rows, NQD = row quads):
// [0, R) row warps. Row warp w has: the v-acc of row w with lanes = dims (all state in registers); the softmax
//   terms of row w (lane = q head * 8 + key); the fetch and the decode of the keys t = w, w + R, ... of K and V
//   (lanes = dims, the arithmetic of dequant_k3v3_lane<true>, one float4 row store per key).
// [R, R + 2 NQD) dot warps: row quad (w - R) / 2, 4 of the 8 keys. Lanes 8 r .. 8 r + 7 own row r of the quad,
//   lane li owns the dims of reference lanes li, li + 8, li + 16 and li + 24; the xor 16 and xor 8 levels of
//   warp_sum are adds in registers and the xor 4, 2, 1 levels are shuffles inside the 8 lanes.
// Plain tiles (the common case) have short paths with the same arithmetic: the dot path has no causal mask and no
// rel table; the v-acc path is for a tile in which no chain max of the row moved (see there).
static size_t fr_smem_bytes(int rows) {
    return 4ULL * 4 * kFaT * 128 + static_cast<size_t>(kFaRing) * kFaT * kFdRawTok + 24ULL * kFaT * rows * 3 + 12ULL * rows * 3 +
           32ULL * kFaT * rows;
}

// NT = threads, NB = min blocks per SM (register limit): 4 blocks per SM for 2..4 rows, 2 for 5..8 rows.
template <int NT, int NB>
__global__ void __launch_bounds__(NT, NB) attn_k3v3_global_verify_rows_fast_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const uint8_t* __restrict__ kv_base,
    const int32_t* __restrict__ block_table,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int pos0, int rows, int num_splits,
    int visit_sub_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha,
    const DecodeStepMeta* __restrict__ d_meta) {
    constexpr int G = 3;
    constexpr int T = kFaT;
    extern __shared__ __align__(16) uint8_t fr_sm[];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int NQ = rows * G;
    const int NQD = (rows + 3) / 4;
    const bool is_acc = warp < rows;
    const bool is_dot = !is_acc;                            // 2 NQD dot warps
    const int grp = lane >> 3;
    const int li = lane & 7;
    const int quad = (warp - rows) >> 1;                    // dot warps
    const int row = is_acc ? warp : quad * 4 + grp;         // row of the warp (v-acc) or of the lane group (dot)
    const bool row_ok = row < rows;

    const int eff_pos0 = d_meta ? d_meta->pos : pos0;
    const int total_keys = eff_pos0 + rows;
    const int chunk = (total_keys + num_splits - 1) / num_splits;
    const int k_lo = split * chunk;
    const int k_hi = min(total_keys, k_lo + chunk);
    const int ntiles = (k_hi > k_lo) ? (k_hi - k_lo + T - 1) / T : 0;
    const int pos = eff_pos0 + row;

    float* const sKV = reinterpret_cast<float*>(fr_sm);                  // [tile parity][K, V][T][128]
    uint8_t* const sRaw = reinterpret_cast<uint8_t*>(sKV + 4 * T * 128); // [kFaRing][T][kFdRawTok]
    float* const sS = reinterpret_cast<float*>(sRaw + kFaRing * T * kFdRawTok);   // scores [tile parity][T][NQ]
    float2* const sAB = reinterpret_cast<float2*>(sS + 2 * T * NQ);      // (expf(m_prev - m), b) [tile parity][T][NQ]
    float* const sB = reinterpret_cast<float*>(sAB + 2 * T * NQ);        // b [tile parity][T][rows][4] (g, pad)
    float* const sMc = sB + 2 * T * rows * 4;                            // chain max after the tile [tile parity][NQ]
    float* const sMF = sMc + 2 * NQ;                                     // chain max [NQ]

    const size_t tok_bytes = static_cast<size_t>(kv_heads) * 104;
    const size_t visit_stride = 16ULL * tok_bytes;
    const float e0 = expf(0.0f);
    if (static_cast<int>(threadIdx.x) < NQ) sMF[threadIdx.x] = -INFINITY;

    // One register array for both roles (a warp is a dot warp or a v-acc warp, never both). Dot warps: q vectors
    // of the row, qd[g][4 j + i] = dim i of reference lane li + 8 j (the reference code with lanes = dims, then
    // each lane keeps the values of its own row). V-acc warps: qd[g][0..3] = output accumulators of the lane.
    float qd[G][16];
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int i = 0; i < 16; ++i) qd[g][i] = 0.0f;
    }
    if (is_dot) {
        const float attn_scale = rsqrtf(128.0f);
#pragma unroll 1
        for (int rr = 0; rr < 4; ++rr) {
            const int r = quad * 4 + rr;
            if (r >= rows) break;
            const float tau = 1.0f + alpha * logf(fmaxf(static_cast<float>(eff_pos0 + r + 1) / floor_pos, 1.0f));
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int h = kvh * G + g;
                const __nv_bfloat16* qr = q_raw + (static_cast<size_t>(r) * heads + h) * 128;
                float qv[4];
                float q_ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qv[i] = bf_f(__ldg(qr + lane * 4 + i)) * bf_f(__ldg(q_scale + h * 128 + lane * 4 + i));
                    q_ss = __fmaf_rn(qv[i], qv[i], q_ss);
                }
                const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float qc = bf_round(qv[i] * q_fac);
                    qv[i] = bf_round(qc * tau) * attn_scale;
                }
                kv_rotate_fwd(qv, lane);   // rotated-domain keys (global k3v3)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float x = __shfl_sync(0xffffffffu, qv[i], li + 8 * j);
                        if (grp == rr) qd[g][j * 4 + i] = x;
                    }
                }
            }
        }
    }

    float l_w[G] = {0.0f, 0.0f, 0.0f};

    // fetch of tile n into ring slot rs (v-acc warps): the keys of the warp (w, w + rows, ...), 8 lanes per key
    const int piece = lane & 7;
    const int pk = piece / 3;               // 0: K, 1: V (pieces 0..5)
    const int pp = piece - pk * 3;          // 0, 1: lo2 halves; 2: hi1
    const int src_off = (piece < 6) ? (kv_heads * 48 * pk + (pp < 2 ? kvh * 32 + pp * 16 : kv_heads * 32 + kvh * 16))
                                    : (kv_heads * (96 + 4 * (piece - 6)) + kvh * 4);
    const int dst_off = (piece < 6) ? piece * 16 : 96 + 4 * (piece - 6);
    auto fetch = [&](int n, int rs) {
        {
            const int t = warp + (lane >> 3) * rows;
            const int kp = k_lo + n * T + t;
            if (t < T && kp < k_hi) {
                const int32_t phys_blk = __ldg(block_table + (kp >> 4));
                const uint8_t* tok = kv_base +
                                     (static_cast<size_t>(phys_blk) * num_global_visits + visit_sub_idx) * visit_stride +
                                     static_cast<size_t>(kp & 15) * tok_bytes + src_off;
                const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sRaw + (rs * T + t) * kFdRawTok + dst_off));
                if (piece < 6) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(tok) : "memory");
                } else {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(sa), "l"(tok) : "memory");
                }
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    // decode of K of tile nk (ring slot rsk) and V of tile nv (ring slot rsv), lanes = dims; row warp w has the
    // keys w, w + rows, ... The K chain and the V chain of a key are interleaved level by level.
    const int g_idx = lane >> 3;
    auto decode2 = [&](int nk, int rsk, int nv, int rsv) {
        for (int t = warp; t < T; t += rows) {
            const bool ok_k = nk >= 0 && k_lo + nk * T + t < k_hi;
            const bool ok_v = nv >= 0 && k_lo + nv * T + t < k_hi;
            if (!ok_k && !ok_v) break;
            const uint8_t* rk = sRaw + (rsk * T + t) * kFdRawTok;
            const uint8_t* rv = sRaw + (rsv * T + t) * kFdRawTok;
            const uint32_t sbk = rk[96 + g_idx], sbv = rv[100 + g_idx];
            const uint32_t lk = rk[lane], lv = rv[48 + lane];
            const uint32_t hk = (static_cast<uint32_t>(rk[32 + (lane >> 1)]) >> ((lane & 1) * 4)) & 0xfu;
            const uint32_t hv = (static_cast<uint32_t>(rv[80 + (lane >> 1)]) >> ((lane & 1) * 4)) & 0xfu;
            const float sck = e4m3_pos_decode(sbk), scv = e4m3_pos_decode(sbv);
            uint32_t ck[4], cv[4];
            float xk[4], xv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ck[i] = ((lk >> (2 * i)) & 3u) | (((hk >> i) & 1u) << 2);
                cv[i] = ((lv >> (2 * i)) & 3u) | (((hv >> i) & 1u) << 2);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xk[i] = static_cast<float>(ck[i]);
                xv[i] = static_cast<float>(cv[i]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xk[i] -= 3.5f;
                xv[i] -= 3.5f;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xk[i] *= sck;
                xv[i] *= scv;
            }
            if (ok_k) *reinterpret_cast<float4*>(sKV + ((nk & 1) * 2 * T + t) * 128 + lane * 4) = make_float4(xk[0], xk[1], xk[2], xk[3]);
            if (ok_v) *reinterpret_cast<float4*>(sKV + (((nv & 1) * 2 + 1) * T + t) * 128 + lane * 4) = make_float4(xv[0], xv[1], xv[2], xv[3]);
        }
    };

    if (is_acc) {
        fetch(0, 0);
        fetch(1, 1);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    }
    __syncthreads();

    // Two loops with the same barriers: the registers of one role are not live in the loop of the other role.
    if (is_dot) {
        for (int k = 0; k < ntiles + 3; ++k) {
            // scores of tile k - 1 for the 4 rows of the quad, keys 4 * sub .. 4 * sub + 3
            const int n = k - 1;
            if (n >= 0 && n < ntiles) {
                const int kt = k_lo + n * T;
                const int t0 = ((warp - rows) & 1) * 4;
                // Plain tile: all 8 keys exist, are visible to all rows and are outside the rel table.
                const bool plain = kt + T <= k_hi && kt + T - 1 <= eff_pos0 &&
                                   (!rel_tab || eff_pos0 - (kt + T - 1) >= rel_extent);
                if (plain) {
                    // Independent chains are interleaved level by level (a warp runs in order: an instruction that
                    // waits for the result of the one before it stalls the warp).
#pragma unroll 1
                    for (int u0 = 0; u0 < 4; u0 += 2) {
                        float sc2[2][G];
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const float* krow = sKV + ((n & 1) * 2 * T + t0 + u0 + u) * 128 + li * 4;
                            float pj[G][4];
#pragma unroll
                            for (int h = 0; h < 2; ++h) {   // reference lanes li + 8 j for j = 2 h and 2 h + 1
                                const float4 ka = *reinterpret_cast<const float4*>(krow + (2 * h) * 32);
                                const float4 kb = *reinterpret_cast<const float4*>(krow + (2 * h + 1) * 32);
#pragma unroll
                                for (int g = 0; g < G; ++g) {
                                    pj[g][2 * h] = qd[g][8 * h + 3] * ka.w;
                                    pj[g][2 * h + 1] = qd[g][8 * h + 7] * kb.w;
                                }
#pragma unroll
                                for (int g = 0; g < G; ++g) {
                                    pj[g][2 * h] = __fmaf_rn(qd[g][8 * h + 2], ka.z, pj[g][2 * h]);
                                    pj[g][2 * h + 1] = __fmaf_rn(qd[g][8 * h + 6], kb.z, pj[g][2 * h + 1]);
                                }
#pragma unroll
                                for (int g = 0; g < G; ++g) {
                                    pj[g][2 * h] = __fmaf_rn(qd[g][8 * h + 1], ka.y, pj[g][2 * h]);
                                    pj[g][2 * h + 1] = __fmaf_rn(qd[g][8 * h + 5], kb.y, pj[g][2 * h + 1]);
                                }
#pragma unroll
                                for (int g = 0; g < G; ++g) {
                                    pj[g][2 * h] = __fmaf_rn(qd[g][8 * h + 0], ka.x, pj[g][2 * h]);
                                    pj[g][2 * h + 1] = __fmaf_rn(qd[g][8 * h + 4], kb.x, pj[g][2 * h + 1]);
                                }
                            }
#pragma unroll
                            for (int g = 0; g < G; ++g) sc2[u][g] = (pj[g][0] + pj[g][2]) + (pj[g][1] + pj[g][3]);   // xor 16, then xor 8
                        }
#pragma unroll
                        for (int o = 4; o > 0; o >>= 1) {
                            float sh[2][G];
#pragma unroll
                            for (int u = 0; u < 2; ++u)
#pragma unroll
                                for (int g = 0; g < G; ++g) sh[u][g] = __shfl_xor_sync(0xffffffffu, sc2[u][g], o);
#pragma unroll
                            for (int u = 0; u < 2; ++u)
#pragma unroll
                                for (int g = 0; g < G; ++g) sc2[u][g] += sh[u][g];
                        }
                        if (row_ok && li == 0) {
#pragma unroll
                            for (int u = 0; u < 2; ++u)
#pragma unroll
                                for (int g = 0; g < G; ++g) sS[((n & 1) * T + t0 + u0 + u) * NQ + row * G + g] = sc2[u][g];
                        }
                    }
                } else {
#pragma unroll 1
                    for (int t = t0; t < t0 + 4; ++t) {
                        const int kp = kt + t;
                        if (kp >= k_hi) break;
                        const bool valid = row_ok && kp <= pos;
                        const float* krow = sKV + ((n & 1) * 2 * T + t) * 128 + li * 4;
                        float4 kk[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) kk[j] = *reinterpret_cast<const float4*>(krow + j * 32);
                        const int dist = pos - kp;
                        const bool use_rel = valid && rel_tab && dist < rel_extent;
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            float pj[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                pj[j] = __fmaf_rn(qd[g][j * 4 + 0], kk[j].x,
                                                  __fmaf_rn(qd[g][j * 4 + 1], kk[j].y,
                                                            __fmaf_rn(qd[g][j * 4 + 2], kk[j].z, qd[g][j * 4 + 3] * kk[j].w)));
                            }
                            float score = (pj[0] + pj[2]) + (pj[1] + pj[3]);   // warp_sum levels xor 16, then xor 8
#pragma unroll
                            for (int o = 4; o > 0; o >>= 1) score += __shfl_xor_sync(0xffffffffu, score, o);
                            if (use_rel) {
                                const size_t rh = static_cast<size_t>(row) * heads + kvh * G + g;
                                score += bf_f(__ldg(rel_tab + rh * rel_extent + dist));
                            }
                            if (valid && li == 0) sS[((n & 1) * T + t) * NQ + row * G + g] = score;
                        }
                    }
                }
            }
            __syncthreads();
        }
        return;
    }

    int rs_k = 0, rs_v = kFaRing - 2, rs_f = kFaLead;
    bool mv_prev = false;   // row warps: a chain max of the row moved in the tile of the last softmax stage
    for (int k = 0; k < ntiles + 3; ++k) {
        // v-acc of tile k - 3 for the row of the warp, lanes = dims
        const int n = k - 3;
        if (n >= 0 && n < ntiles) {
            const int kt = k_lo + n * T;
            const int t_end = min(min(T, k_hi - kt), pos - kt + 1);
            const float* vrow = sKV + ((n & 1) * 2 + 1) * T * 128 + lane * 4;
            const float2* ab = sAB + (n & 1) * T * NQ + row * G;
            // Fast tile: no chain max of the row moved in the tile (all a = expf(0) = 1) and all l > 0. Then
            // l * a + b = l + b and fma(b, v, o * a) = fma(b, v, o) exactly, and b comes from one load per key.
            const bool plain = !mv_prev && l_w[0] > 0.0f && l_w[1] > 0.0f && l_w[2] > 0.0f;
            if (plain) {
                const float* brow = sB + ((n & 1) * T * rows + row) * 4;
                for (int t = 0; t < t_end; ++t) {
                    const float4 vv = *reinterpret_cast<const float4*>(vrow + t * 128);
                    const float4 bb = *reinterpret_cast<const float4*>(brow + t * rows * 4);
                    const float b3[3] = {bb.x, bb.y, bb.z};
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const float b = b3[g];
                        l_w[g] += b;
                        qd[g][0] = __fmaf_rn(b, vv.x, qd[g][0]);
                        qd[g][1] = __fmaf_rn(b, vv.y, qd[g][1]);
                        qd[g][2] = __fmaf_rn(b, vv.z, qd[g][2]);
                        qd[g][3] = __fmaf_rn(b, vv.w, qd[g][3]);
                    }
                }
            } else {
                for (int t = 0; t < t_end; ++t) {
                    const float4 vv = *reinterpret_cast<const float4*>(vrow + t * 128);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const float2 e = ab[t * NQ + g];
                        const float a = (l_w[g] > 0.0f) ? e.x : 0.0f;
                        const float b = e.y;
                        l_w[g] = l_w[g] * a + b;
                        if (a == 1.0f) {
                            qd[g][0] = __fmaf_rn(b, vv.x, qd[g][0]);
                            qd[g][1] = __fmaf_rn(b, vv.y, qd[g][1]);
                            qd[g][2] = __fmaf_rn(b, vv.z, qd[g][2]);
                            qd[g][3] = __fmaf_rn(b, vv.w, qd[g][3]);
                        } else {
                            qd[g][0] = __fmaf_rn(b, vv.x, qd[g][0] * a);
                            qd[g][1] = __fmaf_rn(b, vv.y, qd[g][1] * a);
                            qd[g][2] = __fmaf_rn(b, vv.z, qd[g][2] * a);
                            qd[g][3] = __fmaf_rn(b, vv.w, qd[g][3] * a);
                        }
                    }
                }
            }
        }
        // softmax terms of tile k - 2 for the row of the warp; lane = g * T + key (24 lanes)
        {
            const int n = k - 2;
            bool moved = false;
            if (n >= 0 && n < ntiles && lane < G * T) {
                const int kt = k_lo + n * T;
                const int t = lane & (T - 1);
                const int g = lane >> 3;
                const int qi = row * G + g;
                const int t_end = min(min(T, k_hi - kt), pos - kt + 1);
                if (t < t_end) {
                    const float* sc = sS + (n & 1) * T * NQ + qi;
                    float mp = (n == 0) ? -INFINITY : sMc[((n - 1) & 1) * NQ + qi];
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < T; ++j) {   // the same control flow in all lanes: prefix max by select
                        const float v = sc[j * NQ];
                        mp = (j < t) ? fmaxf(mp, v) : mp;
                        s = (j == t) ? v : s;
                    }
                    const float mn = fmaxf(mp, s);
                    // mp == mn: expf(mp - mn) = expf(0) = e0 for a finite max. For an infinite max the reference
                    // gives expf(NaN), but v-acc does not use the value then: the key that made the max +inf has
                    // b = NaN, and a max of -inf has only -inf or NaN scores, so l is 0 or NaN and a = 0.
                    float ea = e0;
                    if (mp != mn) {
                        ea = expf(mp - mn);
                        moved = true;
                    }
                    const float b = expf(s - mn);
                    sAB[((n & 1) * T + t) * NQ + qi] = make_float2(ea, b);
                    sB[(((n & 1) * T + t) * rows + row) * 4 + g] = b;
                    if (t + 1 == t_end) {
                        sMc[(n & 1) * NQ + qi] = mn;
                        sMF[qi] = mn;
                    }
                }
            }
            mv_prev = __any_sync(0xffffffffu, moved) != 0;
        }
        decode2(k < ntiles ? k : -1, rs_k, (k - 2 < ntiles) ? k - 2 : -1, rs_v);
        fetch(k + kFaLead, rs_f);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");   // tiles <= k + 1 have landed
        __syncthreads();
        rs_k = (rs_k == kFaRing - 1) ? 0 : rs_k + 1;
        rs_v = (rs_v == kFaRing - 1) ? 0 : rs_v + 1;
        rs_f = (rs_f == kFaRing - 1) ? 0 : rs_f + 1;
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");

    // ---- epilogue of the reference (lanes = dims) ----
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int h = kvh * G + g;
        const size_t idx = (static_cast<size_t>(row) * heads + h) * kAttnMaxSplits + split;
        if (lane == 0) part_ml[idx] = make_float2(sMF[row * G + g], l_w[g]);
        kv_rotate_inv(qd[g][0], qd[g][1], qd[g][2], qd[g][3], lane);
        float* dst_o = part_o + idx * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst_o[lane * 4 + i] = qd[g][i];
    }
}

// =============================================================================
// 10c. Tensor-core global k3v3 verify attention for decode rounds (1..8 rows per stream). NOT bit-identical.
// =============================================================================
// On by default since 2026-12-09 (INK4060_ATTN_TC_DECODE, see attn_tc_decode_mode). The output bits differ from the reference
// kernels: Q K^T and P V run on BF16 tensor cores with fp32 accumulation (the arithmetic class of the prefill
// kernel attn_g3_prefill_tc_kernel), the softmax maximum moves once per 16 keys, and the keys are split into
// chains with another shape. tests/test_attn_global_fast.cu compares it with a double-precision CPU reference
// within a stated tolerance and checks the invariants below.
//
// Grid: x = KV head, y = split, z = stream. One CTA has W warps, and each warp owns one chain. No barrier is in
// the key loop, so the warps of an SM are in different phases and the integer work of one warp overlaps with the
// HMMA of another warp in the same SM partition.
//   chains : NC = num_splits * W per KV head. A tile is one 16-token KV block; tile T belongs to chain T % NC.
//            This assignment does not depend on the position or on the number of rows of the launch.
//   fetch  : 8 cp.async per key and KV head (104 B) into a private ring of LEAD + 1 raw tiles
//   K      : thread (g, t) of the m16n8k16 B fragment decodes dims 32 t .. 32 t + 31 of key 8 j + g in registers:
//            the 8 values (c - 3.5) * scale of a scale group are exact in BF16, their bytes come from a 128-entry
//            scale table, and one PRMT selects 4 values. mma k index 2 t + e of step kk = dim 32 t + 4 kk + e
//            (k index 8 + 2 t + e = dim 32 t + 4 kk + 2 + e); the Q fragments use the same dim order.
//   softmax: per (row, tile): max of the 16 scores, expf(score - max), P rounded to BF16 (MODE bit 1: BF16 pair
//            high + low, two P V passes). MODE bit 0: Q as a BF16 pair high + low (two Q K^T passes).
//   V      : thread (g, t) decodes dims 16 g .. 16 g + 15 of the keys 2 t, 2 t + 1, 8 + 2 t, 9 + 2 t; mma n index
//            n of output tile nn = dim 16 n + nn, so the thread ends with dims 32 t .. 32 t + 31 of rows g, g + 8.
//   merge  : the W chains of the CTA are merged in warp order (weights expf(m_w - m)), rotated back and written
//            as one split entry of part_o / part_ml; attn_k8v4_global_verify_merge_kernel then merges the splits.
// Invariants (by construction; the test checks the bits): the result of a row depends only on its own Q, its
// position, the rel table row and the keys 0..pos. It does not depend on the other rows of the launch, on the
// row index in the launch, on the number of rows or on the other streams of a fused launch. Reasons: fixed chain
// assignment; masked keys have P = 0 exactly and leave max, sum and accumulators unchanged; the score formula is
// the same for plain and masked tiles; each mma output element depends only on its own row and column.
// MT = mma row tiles of 16 q vectors (3 q heads per KV head: 5 rows fill 15 of the 16 rows of a tile). MT = 1 is
// the kernel for 1..5 rows. MT = 2 is the kernel for 6..8 rows: the second tile holds the q vectors 16..23. Fetch,
// K / V decode and the chain assignment are common to the two tiles, so the keys are read once. Each tile has its
// own scores, softmax state and accumulators, and each of its rows runs the float operations of a row of the MT = 1
// kernel in the same order. So a row has the same bits in both kernels (the invariants above include the kernel
// choice; the test compares each row of a 6..8-row launch with its 1-row launch). With MT = 2 the 128 accumulators
// of a thread take the registers, so all Q fragments are read from shared memory, once per 2 mma k steps for both
// key halves of the tile.
// The equality of the two kernels needs the same compiler decision in both instances at three places that are not
// written with explicit rounding intrinsics (a multiply that an add follows: tau, l *= alpha with l += P, and
// acc *= ws with the chain merge add). They stay as they are, so that the machine code of the MT = 1 kernel does
// not change; the bit comparison of the test is the guard and must run after each compiler change.
// ABL (micro-benchmark only, 0 in production): 1 = no fetch, 2 = no K/V decode, 4 = no Q K^T mma, 8 = no softmax,
// 16 = no P V mma. The output is not valid with ABL != 0.
constexpr int kTcvRawTok = 112;   // staged key: K lo2 32, K hi1 16, V lo2 32, V hi1 16, K sc 4, V sc 4, pad 8
// Q high / low and merge sum of mt row tiles, selector table, scale table
__host__ __device__ constexpr int tcv_fixed_bytes(int mt) { return mt * (2 * 16 * 128 * 2 + 16 * 128 * 4) + 256 * 4 + 128 * 8; }
constexpr int tcv_smem_bytes(int w, int lead, int mt = 1) {
    return tcv_fixed_bytes(mt) + w * mt * 16 * 8 + w * (lead + 1) * 16 * kTcvRawTok;
}

// Selector bits of the high code bits of two lanes (hi byte h): bit j of each nibble goes to bit 2 of the selector
// nibble that holds the low code bits of dim j (nibble order d0, d2, d1, d3 in each 16-bit half).
__device__ __forceinline__ uint32_t tcv_hi_sel(uint32_t h) {
    return ((h & 1u) << 2) | ((h & 2u) << 9) | ((h & 4u) << 4) | ((h & 8u) << 11) |
           ((h & 16u) << 14) | ((h & 32u) << 21) | ((h & 64u) << 16) | ((h & 128u) << 23);
}

// PRMT tables of one scale group: byte c of (ln, lp) / (hn, hp) = low / high byte of BF16((c - 3.5) * scale).
struct TcvTab {
    uint32_t ln, lp, hn, hp;
};
__device__ __forceinline__ TcvTab tcv_tab(uint2 e) {
    TcvTab t;
    t.lp = e.x;
    t.hp = e.y;
    t.ln = __byte_perm(e.x, 0u, 0x0123);
    t.hn = __byte_perm(e.y, 0u, 0x0123) | 0x80808080u;
    return t;
}
// e = [b0 0 b1 0] (the lo2 bytes of two lanes), hsel = tcv_hi_sel(their hi1 byte). o[0], o[1] = the BF16 pairs
// (d0, d1), (d2, d3) of the lane of b0; o[2], o[3] = those of the lane of b1.
__device__ __forceinline__ void tcv_piece(uint32_t (&o)[4], uint32_t e, uint32_t hsel, const TcvTab& t) {
    const uint32_t sel = ((e | (e << 6)) & 0x33333333u) | hsel;
    const uint32_t sel1 = sel >> 16;
    const uint32_t l0 = __byte_perm(t.ln, t.lp, sel);
    const uint32_t h0 = __byte_perm(t.hn, t.hp, sel);
    const uint32_t l1 = __byte_perm(t.ln, t.lp, sel1);
    const uint32_t h1 = __byte_perm(t.hn, t.hp, sel1);
    o[0] = __byte_perm(l0, h0, 0x6240);
    o[1] = __byte_perm(l0, h0, 0x7351);
    o[2] = __byte_perm(l1, h1, 0x6240);
    o[3] = __byte_perm(l1, h1, 0x7351);
}

template <int N>
__device__ __forceinline__ void tcv_wait_group() {
    static_assert(N >= 1 && N <= 4, "fetch lead 1..4");
    if constexpr (N == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    else if constexpr (N == 2) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    else if constexpr (N == 3) asm volatile("cp.async.wait_group 3;\n" ::: "memory");
    else asm volatile("cp.async.wait_group 4;\n" ::: "memory");
}

template <int W, int LEAD, int MODE, int ABL, int MT = 1>
__global__ void __launch_bounds__(W * 32, 1) attn_k3v3_global_verify_tc_kernel(
    const AttnTcVerifyArgs a,
    const __nv_bfloat16* __restrict__ q_scale,
    const uint8_t* __restrict__ kv_base,
    int num_splits, int visit_sub_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha_log) {
    constexpr int G = 3;
    constexpr int R = LEAD + 1;                     // ring slots (raw tiles)
    constexpr bool Q2 = (MODE & 1) != 0;
    constexpr bool P2 = (MODE & 2) != 0;
    constexpr int MR = 16 * MT;                     // q vectors (mma rows) of the CTA
    constexpr int NI = 2 * MT;                      // q vectors of a thread: g + 8 i, i = 0..NI - 1 (row tile i >> 1)
    static_assert(W >= 4 && W <= 16, "128..512 threads");
    static_assert(MT == 1 || MT == 2, "1 or 2 mma row tiles");
    extern __shared__ __align__(16) uint8_t tcv_sm[];
    uint16_t* const sm_q = reinterpret_cast<uint16_t*>(tcv_sm);                           // [high, low][MR][128] BF16
    float* const sm_sum = reinterpret_cast<float*>(tcv_sm + MR * 512);                    // [MR][128]
    uint32_t* const sm_hs = reinterpret_cast<uint32_t*>(tcv_sm + MR * 1024);              // [256]
    uint2* const sm_sc = reinterpret_cast<uint2*>(tcv_sm + MR * 1024 + 1024);             // [128]
    constexpr int kFixed = tcv_fixed_bytes(MT);
    float2* const sm_ml = reinterpret_cast<float2*>(tcv_sm + kFixed);                     // [W][MR]
    uint8_t* const sm_raw = tcv_sm + kFixed + W * MR * 8;                                 // [W][R][16][kTcvRawTok]

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int strm = static_cast<int>(blockIdx.z);
    const __nv_bfloat16* const q_raw = a.s[strm].q_raw;
    const __nv_bfloat16* const rel_tab = a.s[strm].rel_tab;
    const int32_t* const block_table = a.s[strm].block_table;
    const DecodeStepMeta* const d_meta = a.s[strm].meta;
    const int rows = a.s[strm].rows;
    const int eff_pos0 = d_meta ? d_meta->pos : a.s[strm].pos0;
    const int NQ = rows * G;
    const int total_keys = eff_pos0 + rows;

    // Tables. sm_hs[h] = tcv_hi_sel(h). sm_sc[s] = low bytes (x) and high bytes (y) of BF16((k + 0.5) * scale(s)),
    // k = 0..3. The product has at most 7 significant bits, so its BF16 value is the top 16 bits of the float.
    for (int i = tid; i < 256; i += W * 32) sm_hs[i] = tcv_hi_sel(static_cast<uint32_t>(i));
    for (int i = tid; i < 128; i += W * 32) {
        const float sc = e4m3_pos_decode(static_cast<uint32_t>(i));
        const uint32_t b0 = static_cast<uint32_t>(__float_as_int(0.5f * sc));
        const uint32_t b1 = static_cast<uint32_t>(__float_as_int(1.5f * sc));
        const uint32_t b2 = static_cast<uint32_t>(__float_as_int(2.5f * sc));
        const uint32_t b3 = static_cast<uint32_t>(__float_as_int(3.5f * sc));
        sm_sc[i] = make_uint2(((b0 >> 16) & 0xffu) | (((b1 >> 16) & 0xffu) << 8) | (((b2 >> 16) & 0xffu) << 16) | (((b3 >> 16) & 0xffu) << 24),
                              (b0 >> 24) | ((b1 >> 24) << 8) | ((b2 >> 24) << 16) | ((b3 >> 24) << 24));
    }
    // Q vectors mr = row * G + q head of this KV head: scale, L2 clip, tau (the steps of the reference), rotation,
    // then BF16 high part and BF16 low part (the rounding error of the high part). Lanes = dims here.
    for (int mr = warp; mr < MR; mr += W) {
        uint2 q_hi = make_uint2(0u, 0u), q_lo = make_uint2(0u, 0u);
        if (mr < NQ) {
            const int lr = mr / G;
            const int h = kvh * G + (mr - lr * G);
            const __nv_bfloat16* qr = q_raw + (static_cast<size_t>(lr) * heads + h) * 128;
            float qv[4];
            float q_ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] = bf_f(__ldg(qr + lane * 4 + i)) * bf_f(__ldg(q_scale + h * 128 + lane * 4 + i));
                q_ss = __fmaf_rn(qv[i], qv[i], q_ss);
            }
            const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
            const float tau = 1.0f + alpha_log * logf(fmaxf(static_cast<float>(eff_pos0 + lr + 1) / floor_pos, 1.0f));
            float qf[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qc = bf_round(qv[i] * q_fac);
                qf[i] = bf_round(qc * tau);
            }
            kv_rotate_fwd(qf, lane);   // rotated-domain keys (global k3v3)
            float ql[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qh = bf_round(qf[i]);
                ql[i] = qf[i] - qh;
                qf[i] = qh;
            }
            q_hi = make_uint2(pack_bf16_pair(qf[0], qf[1]), pack_bf16_pair(qf[2], qf[3]));
            q_lo = make_uint2(pack_bf16_pair(ql[0], ql[1]), pack_bf16_pair(ql[2], ql[3]));
        }
        *reinterpret_cast<uint2*>(sm_q + mr * 128 + lane * 4) = q_hi;
        *reinterpret_cast<uint2*>(sm_q + (MR + mr) * 128 + lane * 4) = q_lo;
    }
    __syncthreads();

    // m16n8k16 fragments of this thread: rows g and g + 8 of each row tile, lane quad index t.
    int pos[NI];
    bool ok[NI];
    size_t prow[NI];
    uint32_t qa[8][4];   // MT == 1: the Q high fragments stay in registers
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int mr = g + 8 * i;
        ok[i] = mr < NQ;
        const int lr = ok[i] ? mr / G : 0;
        pos[i] = ok[i] ? eff_pos0 + lr : -1;
        prow[i] = static_cast<size_t>(lr) * heads + kvh * G + (ok[i] ? mr - lr * G : 0);
        if constexpr (MT == 1) {
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const uint2 v = *reinterpret_cast<const uint2*>(sm_q + mr * 128 + 32 * t + 4 * kk);
                qa[kk][i] = v.x;
                qa[kk][i + 2] = v.y;
            }
        }
    }
    // Q fragments in shared memory (the low parts with Q2; with MT == 2 the high parts too): the fragments of one
    // lane side by side, so that a warp load of 16 B per lane has no bank conflict beyond its 4 passes.
    // sm_qf[((part * MT + mt) * 8 + 2 q + i) * 32 + lane] = dims 32 t + 8 q .. + 7 of row g + 8 i of row tile mt
    // (steps 2 q, 2 q + 1); part 0 = low parts, part 1 = high parts. It uses the merge sum buffer, which is free
    // until the epilogue. All warps hold the same fragments: warp 0 writes.
    uint4* const sm_qf = reinterpret_cast<uint4*>(sm_sum);
    if constexpr (Q2 || MT == 2) {
        if (warp == 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const int fi = ((i >> 1) * 8 + 2 * q + (i & 1)) * 32 + lane;
                    if constexpr (Q2) {
                        sm_qf[fi] = *reinterpret_cast<const uint4*>(sm_q + (MR + g + 8 * i) * 128 + 32 * t + 8 * q);
                    }
                    if constexpr (MT == 2) {
                        sm_qf[MT * 8 * 32 + fi] = *reinterpret_cast<const uint4*>(sm_q + (g + 8 * i) * 128 + 32 * t + 8 * q);
                    }
                }
            }
        }
        __syncthreads();
    }

    const int NC = num_splits * W;
    const int chain = split * W + warp;
    const int tile_last = (total_keys - 1) >> 4;
    const int ntiles = (chain <= tile_last) ? (tile_last - chain) / NC + 1 : 0;
    uint8_t* const raw_w = sm_raw + warp * (R * 16 * kTcvRawTok);

    // Fetch of tile n of the chain into ring slot rs: lane = key * 2 + (0: K pieces, 1: V pieces).
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * 104;
    const size_t visit_stride = 16ULL * tok_bytes;
    const int f_key = lane >> 1;
    const int f_v = lane & 1;
    const int f_lo = f_v ? kv_heads * 48 + kvh * 32 : kvh * 32;
    const int f_hi = f_v ? kv_heads * 80 + kvh * 16 : kv_heads * 32 + kvh * 16;
    const int f_sc = (f_v ? kv_heads * 100 : kv_heads * 96) + kvh * 4;
    auto fetch = [&](int n, int rs) {
        if constexpr ((ABL & 1) == 0) {
            if (n < ntiles) {
                const int32_t phys_blk = __ldg(block_table + chain + n * NC);
                const uint8_t* tok = kv_base +
                                     (static_cast<size_t>(phys_blk) * num_global_visits + visit_sub_idx) * visit_stride +
                                     static_cast<size_t>(f_key) * tok_bytes;
                const uint32_t dst = smem_u32(raw_w + (rs * 16 + f_key) * kTcvRawTok);
                const uint32_t d0 = dst + f_v * 48;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d0), "l"(tok + f_lo) : "memory");
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d0 + 16), "l"(tok + f_lo + 16) : "memory");
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d0 + 32), "l"(tok + f_hi) : "memory");
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst + 96 + f_v * 4), "l"(tok + f_sc) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[MT][16][4];
    float m[NI], l[NI];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int n = 0; n < 16; ++n) acc[mt][n][0] = acc[mt][n][1] = acc[mt][n][2] = acc[mt][n][3] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
    }
    uint32_t sink_bits = 0u;   // ABL only: keeps the decode alive when its mma is switched off
    const float attn_scale = rsqrtf(128.0f);

#pragma unroll
    for (int n = 0; n < LEAD; ++n) fetch(n, n);
    int rs = 0, rs_f = LEAD;
    for (int n = 0; n < ntiles; ++n) {
        fetch(n + LEAD, rs_f);
        tcv_wait_group<LEAD>();   // tile n has landed
        const int kt = (chain + n * NC) * 16;
        const uint8_t* const raw = raw_w + rs * (16 * kTcvRawTok);

        // 1. Q K^T: 16 rows x 16 keys per row tile, K decoded in registers between the HMMA
        float sc[MT][2][4];
        if constexpr (MT == 1) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                sc[0][j][0] = sc[0][j][1] = sc[0][j][2] = sc[0][j][3] = 0.0f;
                const uint8_t* rk = raw + (8 * j + g) * kTcvRawTok;
                const uint2 klo = *reinterpret_cast<const uint2*>(rk + 8 * t);
                const uint32_t khi = *reinterpret_cast<const uint32_t*>(rk + 32 + 4 * t);
                const TcvTab kt_tab = tcv_tab(sm_sc[rk[96 + t] & 0x7fu]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t b[4];
                    if constexpr ((ABL & 2) == 0) {
                        const uint32_t e = __byte_perm((q & 2) ? klo.y : klo.x, 0u, (q & 1) ? 0x4342 : 0x4140);
                        tcv_piece(b, e, sm_hs[(khi >> (8 * q)) & 0xffu], kt_tab);
                    } else {
                        b[0] = klo.x; b[1] = klo.y; b[2] = khi; b[3] = kt_tab.lp;
                    }
                    if constexpr ((ABL & 4) == 0) {
                        mma_bf16_m16n8k16(sc[0][j], qa[2 * q][0], qa[2 * q][1], qa[2 * q][2], qa[2 * q][3], b[0], b[1]);
                        mma_bf16_m16n8k16(sc[0][j], qa[2 * q + 1][0], qa[2 * q + 1][1], qa[2 * q + 1][2], qa[2 * q + 1][3], b[2], b[3]);
                        if constexpr (Q2) {
                            const uint4 v0 = sm_qf[(2 * q) * 32 + lane];       // row g: steps 2 q (x, y) and 2 q + 1 (z, w)
                            const uint4 v1 = sm_qf[(2 * q + 1) * 32 + lane];   // row g + 8
                            mma_bf16_m16n8k16(sc[0][j], v0.x, v1.x, v0.y, v1.y, b[0], b[1]);
                            mma_bf16_m16n8k16(sc[0][j], v0.z, v1.z, v0.w, v1.w, b[2], b[3]);
                        }
                    } else {
                        sink_bits ^= b[0] ^ b[1] ^ b[2] ^ b[3];
                    }
                }
            }
        } else {
            // Two row tiles: one read of the Q fragments of 2 k steps serves both key halves j. Each accumulator
            // sc[mt][j] takes its mma in the order of the 1-tile kernel: q ascending; high step 2 q, high step
            // 2 q + 1, then (Q2) low step 2 q, low step 2 q + 1.
            uint2 klo[2];
            uint32_t khi[2];
            TcvTab kt_tab[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint8_t* rk = raw + (8 * j + g) * kTcvRawTok;
                klo[j] = *reinterpret_cast<const uint2*>(rk + 8 * t);
                khi[j] = *reinterpret_cast<const uint32_t*>(rk + 32 + 4 * t);
                kt_tab[j] = tcv_tab(sm_sc[rk[96 + t] & 0x7fu]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) sc[mt][j][0] = sc[mt][j][1] = sc[mt][j][2] = sc[mt][j][3] = 0.0f;
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t b[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if constexpr ((ABL & 2) == 0) {
                        const uint32_t e = __byte_perm((q & 2) ? klo[j].y : klo[j].x, 0u, (q & 1) ? 0x4342 : 0x4140);
                        tcv_piece(b[j], e, sm_hs[(khi[j] >> (8 * q)) & 0xffu], kt_tab[j]);
                    } else {
                        b[j][0] = klo[j].x; b[j][1] = klo[j].y; b[j][2] = khi[j]; b[j][3] = kt_tab[j].lp;
                    }
                }
                if constexpr ((ABL & 4) == 0) {
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const uint4 h0 = sm_qf[((MT + mt) * 8 + 2 * q) * 32 + lane];       // row g of the tile
                        const uint4 h1 = sm_qf[((MT + mt) * 8 + 2 * q + 1) * 32 + lane];   // row g + 8 of the tile
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            mma_bf16_m16n8k16(sc[mt][j], h0.x, h1.x, h0.y, h1.y, b[j][0], b[j][1]);
                            mma_bf16_m16n8k16(sc[mt][j], h0.z, h1.z, h0.w, h1.w, b[j][2], b[j][3]);
                        }
                        if constexpr (Q2) {
                            const uint4 v0 = sm_qf[(mt * 8 + 2 * q) * 32 + lane];
                            const uint4 v1 = sm_qf[(mt * 8 + 2 * q + 1) * 32 + lane];
#pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                mma_bf16_m16n8k16(sc[mt][j], v0.x, v1.x, v0.y, v1.y, b[j][0], b[j][1]);
                                mma_bf16_m16n8k16(sc[mt][j], v0.z, v1.z, v0.w, v1.w, b[j][2], b[j][3]);
                            }
                        }
                    }
                } else {
                    sink_bits ^= b[0][0] ^ b[0][1] ^ b[0][2] ^ b[0][3] ^ b[1][0] ^ b[1][1] ^ b[1][2] ^ b[1][3];
                }
            }
        }

        // 2. Scale, causal mask, rel table, tile max. The score formula is the same on both paths:
        //    score = fl(fl(dot * attn_scale) + bias), bias = +0 outside the rel table.
        //    Row index of sc[mt][j][e]: i = 2 mt + (e >> 1).
        uint32_t pa[MT][4], pl[MT][4];
        float alpha[NI];
#pragma unroll
        for (int i = 0; i < NI; ++i) alpha[i] = 1.0f;
        if constexpr ((ABL & 8) == 0) {
            float mx[NI];
#pragma unroll
            for (int i = 0; i < NI; ++i) mx[i] = -INFINITY;
            const bool plain = kt + 15 + (rel_tab ? rel_extent : 0) <= eff_pos0;   // all keys visible to all rows, no rel term
            if (plain) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            sc[mt][j][e] = __fadd_rn(__fmul_rn(sc[mt][j][e], attn_scale), 0.0f);
                            mx[2 * mt + (e >> 1)] = fmaxf(mx[2 * mt + (e >> 1)], sc[mt][j][e]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int i = 2 * mt + (e >> 1);
                            const int kp = kt + 8 * j + 2 * t + (e & 1);
                            const bool live = ok[i] && kp <= pos[i];
                            const int d = pos[i] - kp;
                            const float bias = (live && rel_tab && d < rel_extent)
                                                   ? bf_f(__ldg(rel_tab + prow[i] * rel_extent + d))
                                                   : 0.0f;
                            sc[mt][j][e] = live ? __fadd_rn(__fmul_rn(sc[mt][j][e], attn_scale), bias) : -INFINITY;
                            mx[i] = fmaxf(mx[i], sc[mt][j][e]);
                        }
                    }
                }
            }
            float mu[NI];
#pragma unroll
            for (int i = 0; i < NI; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = (mn == -INFINITY) ? 0.0f : mn;
                alpha[i] = (m[i] == -INFINITY) ? 0.0f : expf(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
            // 3. P = expf(score - max) as BF16 A fragments (a masked key has P = 0 exactly)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int ii = 0; ii < 2; ++ii) {
                        const int i = 2 * mt + ii;
                        const float p0 = expf(sc[mt][j][2 * ii] - mu[i]);
                        const float p1 = expf(sc[mt][j][2 * ii + 1] - mu[i]);
                        const float h0 = bf_round(p0);
                        const float h1 = bf_round(p1);
                        pa[mt][2 * j + ii] = pack_bf16_pair(h0, h1);
                        if constexpr (P2) {
                            const float l0 = bf_round(p0 - h0);
                            const float l1 = bf_round(p1 - h1);
                            pl[mt][2 * j + ii] = pack_bf16_pair(l0, l1);
                            l[i] += (h0 + l0) + (h1 + l1);
                        } else {
                            pl[mt][2 * j + ii] = 0u;
                            l[i] += h0 + h1;
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        pa[mt][2 * j + i] = static_cast<uint32_t>(__float_as_int(sc[mt][j][2 * i])) ^ (static_cast<uint32_t>(__float_as_int(sc[mt][j][2 * i + 1])) >> 16);
                        pl[mt][2 * j + i] = pa[mt][2 * j + i];
                    }
                }
            }
        }
        // x * 1.0f == x: no rescale when the max of both rows of the tile did not move
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (alpha[2 * mt] != 1.0f || alpha[2 * mt + 1] != 1.0f) {
#pragma unroll
                for (int nn = 0; nn < 16; ++nn) {
                    acc[mt][nn][0] *= alpha[2 * mt];
                    acc[mt][nn][1] *= alpha[2 * mt];
                    acc[mt][nn][2] *= alpha[2 * mt + 1];
                    acc[mt][nn][3] *= alpha[2 * mt + 1];
                }
            }
        }

        // 4. P V: 16 rows x 128 dims, V decoded in registers between the HMMA
        uint32_t vlo[4], vhi[4];
        TcvTab v_tab[4];
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
            const uint8_t* rv = raw + ((kq >> 1) * 8 + 2 * t + (kq & 1)) * kTcvRawTok;
            vlo[kq] = *reinterpret_cast<const uint32_t*>(rv + 48 + 4 * g);
            vhi[kq] = *reinterpret_cast<const uint16_t*>(rv + 80 + 2 * g);
            v_tab[kq] = tcv_tab(sm_sc[rv[100 + (g >> 1)] & 0x7fu]);
        }
#pragma unroll
        for (int ap = 0; ap < 2; ++ap) {
            uint32_t x[4][4];
#pragma unroll
            for (int kq = 0; kq < 4; ++kq) {
                if constexpr ((ABL & 2) == 0) {
                    const uint32_t e = __byte_perm(vlo[kq], 0u, ap ? 0x4342 : 0x4140);
                    tcv_piece(x[kq], e, sm_hs[(vhi[kq] >> (8 * ap)) & 0xffu], v_tab[kq]);
                } else {
                    x[kq][0] = vlo[kq]; x[kq][1] = vhi[kq]; x[kq][2] = v_tab[kq].lp; x[kq][3] = v_tab[kq].hp;
                }
            }
#pragma unroll
            for (int nl = 0; nl < 8; ++nl) {
                const int idx = (nl >> 2) * 2 + ((nl >> 1) & 1);
                const int psel = (nl & 1) ? 0x7632 : 0x5410;
                const uint32_t b0 = __byte_perm(x[0][idx], x[1][idx], psel);
                const uint32_t b1 = __byte_perm(x[2][idx], x[3][idx], psel);
                if constexpr ((ABL & 16) == 0) {
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        mma_bf16_m16n8k16(acc[mt][8 * ap + nl], pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], b0, b1);
                        if constexpr (P2) mma_bf16_m16n8k16(acc[mt][8 * ap + nl], pl[mt][0], pl[mt][1], pl[mt][2], pl[mt][3], b0, b1);
                    }
                } else {
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) sink_bits ^= b0 ^ b1 ^ pa[mt][nl & 3] ^ pl[mt][nl & 3];
                }
            }
        }
        rs = (rs == R - 1) ? 0 : rs + 1;
        rs_f = (rs_f == R - 1) ? 0 : rs_f + 1;
    }
    if constexpr (ABL != 0) acc[0][0][0] += static_cast<float>(sink_bits & 1u);

    // ---- merge of the W chains of the CTA, in warp order ----
    // Row g + 8 i of the CTA: accumulators acc[i >> 1][nn][2 (i & 1) + e].
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (t == 0) sm_ml[warp * MR + g + 8 * i] = make_float2(m[i], l[i]);
    }
    __syncthreads();
    float mf[NI], lf[NI];
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        mf[i] = -INFINITY;
        lf[i] = 0.0f;
#pragma unroll 1
        for (int w = 0; w < W; ++w) {
            const float2 e = sm_ml[w * MR + g + 8 * i];
            if (e.y > 0.0f) mf[i] = fmaxf(mf[i], e.x);
        }
#pragma unroll 1
        for (int w = 0; w < W; ++w) {
            const float2 e = sm_ml[w * MR + g + 8 * i];
            if (e.y > 0.0f) lf[i] = __fmaf_rn(e.y, expf(e.x - mf[i]), lf[i]);
        }
        const float ws = (l[i] > 0.0f) ? expf(m[i] - mf[i]) : 0.0f;
#pragma unroll
        for (int nn = 0; nn < 16; ++nn) {
            acc[i >> 1][nn][2 * (i & 1)] *= ws;
            acc[i >> 1][nn][2 * (i & 1) + 1] *= ws;
        }
    }
#pragma unroll 1
    for (int r = 0; r < W; ++r) {
        if (warp == r) {
#pragma unroll
            for (int i = 0; i < NI; ++i) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c = 2 * (i & 1) + e;
#pragma unroll
                    for (int n4 = 0; n4 < 4; ++n4) {
                        float4* p = reinterpret_cast<float4*>(sm_sum + (g + 8 * i) * 128 + 32 * t + 16 * e + 4 * n4);
                        if (r > 0) {
                            const float4 s = *p;
                            acc[i >> 1][4 * n4 + 0][c] = s.x + acc[i >> 1][4 * n4 + 0][c];
                            acc[i >> 1][4 * n4 + 1][c] = s.y + acc[i >> 1][4 * n4 + 1][c];
                            acc[i >> 1][4 * n4 + 2][c] = s.z + acc[i >> 1][4 * n4 + 2][c];
                            acc[i >> 1][4 * n4 + 3][c] = s.w + acc[i >> 1][4 * n4 + 3][c];
                        }
                        if (r < W - 1) {
                            *p = make_float4(acc[i >> 1][4 * n4 + 0][c], acc[i >> 1][4 * n4 + 1][c],
                                             acc[i >> 1][4 * n4 + 2][c], acc[i >> 1][4 * n4 + 3][c]);
                        }
                    }
                }
            }
        }
        if (r < W - 1) __syncthreads();
    }
    if (warp != W - 1) return;

    // ---- epilogue (last warp): back from the rotated domain, one split entry per (row, q head) ----
    // acc[i >> 1][nn][2 (i & 1) + e] = dim 32 t + 16 e + nn of row g + 8 i: bits 0..4 of the dim are local, bits 5, 6 = t.
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        float v[32];
#pragma unroll
        for (int nn = 0; nn < 16; ++nn) {
            v[nn] = acc[i >> 1][nn][2 * (i & 1)];
            v[16 + nn] = acc[i >> 1][nn][2 * (i & 1) + 1];
        }
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if ((j & h) == 0) {
                    const float x0 = v[j], x1 = v[j + h];
                    v[j] = x0 + x1;
                    v[j + h] = x0 - x1;
                }
            }
        }
#pragma unroll
        for (int mm = 1; mm <= 2; mm <<= 1) {
            const bool hi = (lane & mm) != 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float p = __shfl_xor_sync(0xffffffffu, v[j], mm);
                v[j] = hi ? (p - v[j]) : (v[j] + p);
            }
        }
        if (ok[i]) {
            const size_t idx = prow[i] * kAttnMaxSplits + split;
            float* dst = a.s[strm].part_o + idx * 128 + 32 * t;
#pragma unroll
            for (int j = 0; j < 32; ++j) dst[j] = v[j] * 0.08838834764831845f * kv_rot_sign(32 * t + j);
            if (t == 0) a.s[strm].part_ml[idx] = make_float2(mf[i], lf[i]);
        }
    }
}

// =============================================================================
// 10c-n. The tensor-core verify kernel of 10c with the mma operand roles swapped (n-tile kernel). Same output bits.
// =============================================================================
// In 10c the q vectors are the 16 rows of the A operand of Q K^T, and P is the A operand of P V. So 6..8 rows
// (18..24 q vectors) need two row tiles: 32 mma rows, of them 8..14 not used. Here the q vectors are the 8 columns
// of the n side of both products: K is the A operand of Q K^T (16 keys x 16 dims per step, Q is B) and V is the A
// operand of P V (16 dims x 16 keys, P is B). NT n-tiles hold 8 NT q vectors: NT = 1 for 1..2 rows, 2 for 3..5 rows,
// 3 for 6..8 rows. HMMA per 16-key tile with Q and P as BF16 pairs: 32 NT (10c: 64 for 1..5 rows, 128 for 6..8).
// Fetch, chains, K / V decode, softmax formulas, merge and output are those of 10c.
//
// Same bits as 10c (tests/test_attn_global_fast.cu compares all bits for each shape; the comparison must run after
// each compiler change):
//   Q K^T : element (key, q vector) gets, per mma step, the products K[dim] * Q[dim] of the same 16 dims at the
//           same k index as in 10c, and the steps come in the same order (high step 2 q, high step 2 q + 1, low
//           step 2 q, low step 2 q + 1 for q = 0..3). Only the operand that holds each factor differs.
//   scores: thread (g, t) of the C fragment holds keys g, g + 8 x q vectors 2 t, 2 t + 1. A lane exchange
//           (8 shuffles per n-tile) gives the row layout of 10c: q vector g of each n-tile x keys 2 t, 2 t + 1,
//           8 + 2 t, 9 + 2 t. Scale, mask, rel bias, max, expf, the BF16 pairs of P and the sum l then run with the
//           statements of 10c in the same order per q vector.
//   P V   : element (dim, q vector) gets, per 16-key tile, the products V[key] * P[key] at the same k index
//           (k = key in the tile), high part and then low part, after the same rescale by alpha.
//   merge : the same chain weights, the same sums in warp order, the same inverse rotation stages (dim bits 0..3 in
//           the thread, bits 4..6 across lanes) and the same final scale.
// The three places where the machine code of 10c has a contracted or a separate multiply-add are written with
// intrinsics here: tau = fma(alpha_log, log, 1), l = fma(l, alpha, first pair sum) and then + second pair sum,
// acc * ws and the chain sum as two operations.
// Thread (g, t) = lane 4 g + t. Fragments:
//   K (A of Q K^T): rows g, g + 8 = keys g, 8 + g; k index 2 t + e, 8 + 2 t + e of step kk = dims 32 t + 4 kk + e,
//                   32 t + 4 kk + 2 + e (the decode of 10c: b[j][0..3] of step pair q, j = key half)
//   Q (B)         : column g = q vector 8 nt + g, same dims. sm_qf[((part * NT + nt) * 4 + q) * 32 + lane] holds
//                   the dims 32 t + 8 q .. + 7 (steps 2 q and 2 q + 1); part 0 = high, part 1 = low
//   V (A of P V)  : row g = dim 16 g + 2 md, row g + 8 = dim 16 g + 2 md + 1 (md = 0..7); k index = key 2 t + e,
//                   8 + 2 t + e (the decode of 10c)
//   P (B)         : column g = q vector 8 nt + g, keys 2 t, 2 t + 1 and 8 + 2 t, 9 + 2 t (the row layout)
//   acc[nt][md][c]: dim 16 g + 2 md + (c >> 1) of q vector 8 nt + 2 t + (c & 1)
// ABL as in 10c (micro-benchmark only, 0 in production).
__host__ __device__ constexpr int tcn_fixed_bytes(int nt) { return nt * 8 * 128 * 4 + 256 * 4 + 128 * 8; }   // merge sum / Q fragments, tables
constexpr int tcn_smem_bytes(int w, int lead, int nt) {
    return tcn_fixed_bytes(nt) + w * nt * 8 * 8 + w * (lead + 1) * 16 * kTcvRawTok;
}

template <int W, int LEAD, int MODE, int ABL, int NT>
__global__ void __launch_bounds__(W * 32, 1) attn_k3v3_global_verify_tcn_kernel(
    const AttnTcVerifyArgs a,
    const __nv_bfloat16* __restrict__ q_scale,
    const uint8_t* __restrict__ kv_base,
    int num_splits, int visit_sub_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha_log) {
    constexpr int G = 3;
    constexpr int R = LEAD + 1;                     // ring slots (raw tiles)
    constexpr bool Q2 = (MODE & 1) != 0;
    constexpr bool P2 = (MODE & 2) != 0;
    constexpr int MR = 8 * NT;                      // q vectors of the CTA
    static_assert(W >= 4 && W <= 16, "128..512 threads");
    static_assert(NT >= 1 && NT <= 3, "1..3 n-tiles of 8 q vectors");
    extern __shared__ __align__(16) uint8_t tcn_sm[];
    float* const sm_sum = reinterpret_cast<float*>(tcn_sm);                               // [MR][128], epilogue
    uint4* const sm_qf = reinterpret_cast<uint4*>(tcn_sm);                                // [2][NT][4][32], key loop
    uint32_t* const sm_hs = reinterpret_cast<uint32_t*>(tcn_sm + MR * 512);               // [256]
    uint2* const sm_sc = reinterpret_cast<uint2*>(tcn_sm + MR * 512 + 1024);              // [128]
    constexpr int kFixed = tcn_fixed_bytes(NT);
    float2* const sm_ml = reinterpret_cast<float2*>(tcn_sm + kFixed);                     // [W][MR]
    uint8_t* const sm_raw = tcn_sm + kFixed + W * MR * 8;                                 // [W][R][16][kTcvRawTok]

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int strm = static_cast<int>(blockIdx.z);
    const __nv_bfloat16* const q_raw = a.s[strm].q_raw;
    const __nv_bfloat16* const rel_tab = a.s[strm].rel_tab;
    const int32_t* const block_table = a.s[strm].block_table;
    const DecodeStepMeta* const d_meta = a.s[strm].meta;
    const int rows = a.s[strm].rows;
    const int eff_pos0 = d_meta ? d_meta->pos : a.s[strm].pos0;
    const int NQ = rows * G;
    const int total_keys = eff_pos0 + rows;

    // Tables (as in 10c): sm_hs[h] = tcv_hi_sel(h), sm_sc[s] = low and high bytes of BF16((k + 0.5) * scale(s)).
    for (int i = tid; i < 256; i += W * 32) sm_hs[i] = tcv_hi_sel(static_cast<uint32_t>(i));
    for (int i = tid; i < 128; i += W * 32) {
        const float sc = e4m3_pos_decode(static_cast<uint32_t>(i));
        const uint32_t b0 = static_cast<uint32_t>(__float_as_int(0.5f * sc));
        const uint32_t b1 = static_cast<uint32_t>(__float_as_int(1.5f * sc));
        const uint32_t b2 = static_cast<uint32_t>(__float_as_int(2.5f * sc));
        const uint32_t b3 = static_cast<uint32_t>(__float_as_int(3.5f * sc));
        sm_sc[i] = make_uint2(((b0 >> 16) & 0xffu) | (((b1 >> 16) & 0xffu) << 8) | (((b2 >> 16) & 0xffu) << 16) | (((b3 >> 16) & 0xffu) << 24),
                              (b0 >> 24) | ((b1 >> 24) << 8) | ((b2 >> 24) << 16) | ((b3 >> 24) << 24));
    }
    // Q vectors mr = row * G + q head of this KV head, prepared with the steps of 10c (lanes = dims here), then
    // written as B fragments: the dims 4 lane .. 4 lane + 3 of q vector mr go to thread (mr & 7, lane >> 3) of
    // n-tile mr >> 3, step pair (lane & 7) >> 1, half lane & 1.
    for (int mr = warp; mr < MR; mr += W) {
        uint2 q_hi = make_uint2(0u, 0u), q_lo = make_uint2(0u, 0u);
        if (mr < NQ) {
            const int lr = mr / G;
            const int h = kvh * G + (mr - lr * G);
            const __nv_bfloat16* qr = q_raw + (static_cast<size_t>(lr) * heads + h) * 128;
            float qv[4];
            float q_ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] = bf_f(__ldg(qr + lane * 4 + i)) * bf_f(__ldg(q_scale + h * 128 + lane * 4 + i));
                q_ss = __fmaf_rn(qv[i], qv[i], q_ss);
            }
            const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
            const float tau = __fmaf_rn(alpha_log, logf(fmaxf(static_cast<float>(eff_pos0 + lr + 1) / floor_pos, 1.0f)), 1.0f);
            float qf[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qc = bf_round(qv[i] * q_fac);
                qf[i] = bf_round(qc * tau);
            }
            kv_rotate_fwd(qf, lane);   // rotated-domain keys (global k3v3)
            float ql[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qh = bf_round(qf[i]);
                ql[i] = qf[i] - qh;
                qf[i] = qh;
            }
            q_hi = make_uint2(pack_bf16_pair(qf[0], qf[1]), pack_bf16_pair(qf[2], qf[3]));
            q_lo = make_uint2(pack_bf16_pair(ql[0], ql[1]), pack_bf16_pair(ql[2], ql[3]));
        }
        const int fi = ((mr >> 3) * 4 + ((lane & 7) >> 1)) * 32 + (mr & 7) * 4 + (lane >> 3);
        reinterpret_cast<uint2*>(sm_qf + fi)[lane & 1] = q_hi;
        if constexpr (Q2) reinterpret_cast<uint2*>(sm_qf + NT * 128 + fi)[lane & 1] = q_lo;
    }
    __syncthreads();

    // Row layout of this thread: q vector g of each n-tile (softmax state, scores, P)
    int pos[NT];
    bool ok[NT];
    size_t prow[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        const int mr = g + 8 * i;
        ok[i] = mr < NQ;
        const int lr = ok[i] ? mr / G : 0;
        pos[i] = ok[i] ? eff_pos0 + lr : -1;
        prow[i] = static_cast<size_t>(lr) * heads + kvh * G + (ok[i] ? mr - lr * G : 0);
    }

    const int NC = num_splits * W;
    const int chain = split * W + warp;
    const int tile_last = (total_keys - 1) >> 4;
    const int ntiles = (chain <= tile_last) ? (tile_last - chain) / NC + 1 : 0;
    uint8_t* const raw_w = sm_raw + warp * (R * 16 * kTcvRawTok);

    // Fetch of tile n of the chain into ring slot rs: lane = key * 2 + (0: K pieces, 1: V pieces).
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * 104;
    const size_t visit_stride = 16ULL * tok_bytes;
    const int f_key = lane >> 1;
    const int f_v = lane & 1;
    const int f_lo = f_v ? kv_heads * 48 + kvh * 32 : kvh * 32;
    const int f_hi = f_v ? kv_heads * 80 + kvh * 16 : kv_heads * 32 + kvh * 16;
    const int f_sc = (f_v ? kv_heads * 100 : kv_heads * 96) + kvh * 4;
    auto fetch = [&](int n, int rs) {
        if constexpr ((ABL & 1) == 0) {
            if (n < ntiles) {
                const int32_t phys_blk = __ldg(block_table + chain + n * NC);
                const uint8_t* tok = kv_base +
                                     (static_cast<size_t>(phys_blk) * num_global_visits + visit_sub_idx) * visit_stride +
                                     static_cast<size_t>(f_key) * tok_bytes;
                const uint32_t dst = smem_u32(raw_w + (rs * 16 + f_key) * kTcvRawTok);
                const uint32_t d0 = dst + f_v * 48;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d0), "l"(tok + f_lo) : "memory");
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d0 + 16), "l"(tok + f_lo + 16) : "memory");
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d0 + 32), "l"(tok + f_hi) : "memory");
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst + 96 + f_v * 4), "l"(tok + f_sc) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc[NT][8][4];
    float m[NT], l[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int md = 0; md < 8; ++md) acc[i][md][0] = acc[i][md][1] = acc[i][md][2] = acc[i][md][3] = 0.0f;
        m[i] = -INFINITY;
        l[i] = 0.0f;
    }
    uint32_t sink_bits = 0u;   // ABL only: keeps the decode alive when its mma is switched off
    const float attn_scale = rsqrtf(128.0f);
    // Lane exchange of the scores: thread (g, t) takes q vector g at the keys 2 t (and 8 + 2 t) from thread
    // (2 t, g >> 1) and at the keys 2 t + 1 (and 9 + 2 t) from thread (2 t + 1, g >> 1); element g & 1 of the pair.
    const int x_src = 8 * t + (g >> 1);
    const bool x_odd = (g & 1) != 0;

#pragma unroll
    for (int n = 0; n < LEAD; ++n) fetch(n, n);
    int rs = 0, rs_f = LEAD;
    for (int n = 0; n < ntiles; ++n) {
        fetch(n + LEAD, rs_f);
        tcv_wait_group<LEAD>();   // tile n has landed
        const int kt = (chain + n * NC) * 16;
        const uint8_t* const raw = raw_w + rs * (16 * kTcvRawTok);

        // 1. Q K^T: 16 keys x 8 q vectors per n-tile, K decoded in registers between the HMMA
        float sc[NT][4];
        {
            uint2 klo[2];
            uint32_t khi[2];
            TcvTab kt_tab[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint8_t* rk = raw + (8 * j + g) * kTcvRawTok;
                klo[j] = *reinterpret_cast<const uint2*>(rk + 8 * t);
                khi[j] = *reinterpret_cast<const uint32_t*>(rk + 32 + 4 * t);
                kt_tab[j] = tcv_tab(sm_sc[rk[96 + t] & 0x7fu]);
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t b[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if constexpr ((ABL & 2) == 0) {
                        const uint32_t e = __byte_perm((q & 2) ? klo[j].y : klo[j].x, 0u, (q & 1) ? 0x4342 : 0x4140);
                        tcv_piece(b[j], e, sm_hs[(khi[j] >> (8 * q)) & 0xffu], kt_tab[j]);
                    } else {
                        b[j][0] = klo[j].x; b[j][1] = klo[j].y; b[j][2] = khi[j]; b[j][3] = kt_tab[j].lp;
                    }
                }
                if constexpr ((ABL & 4) == 0) {
#pragma unroll
                    for (int i = 0; i < NT; ++i) {
                        const uint4 qh = sm_qf[(i * 4 + q) * 32 + lane];
                        mma_bf16_m16n8k16(sc[i], b[0][0], b[1][0], b[0][1], b[1][1], qh.x, qh.y);
                        mma_bf16_m16n8k16(sc[i], b[0][2], b[1][2], b[0][3], b[1][3], qh.z, qh.w);
                        if constexpr (Q2) {
                            const uint4 ql = sm_qf[((NT + i) * 4 + q) * 32 + lane];
                            mma_bf16_m16n8k16(sc[i], b[0][0], b[1][0], b[0][1], b[1][1], ql.x, ql.y);
                            mma_bf16_m16n8k16(sc[i], b[0][2], b[1][2], b[0][3], b[1][3], ql.z, ql.w);
                        }
                    }
                } else {
                    sink_bits ^= b[0][0] ^ b[0][1] ^ b[0][2] ^ b[0][3] ^ b[1][0] ^ b[1][1] ^ b[1][2] ^ b[1][3];
                }
            }
        }

        // 2. Scores in the row layout: s[i][ks] = q vector 8 i + g at key 8 (ks >> 1) + 2 t + (ks & 1). Scale, causal
        //    mask, rel table, tile max: score = fl(fl(dot * attn_scale) + bias), bias = +0 outside the rel table.
        uint32_t pb[NT][2], pl[NT][2];
        float alpha[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) alpha[i] = 1.0f;
        if constexpr ((ABL & 8) == 0) {
            float s[NT][4];
            float mx[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                const float a0 = __shfl_sync(0xffffffffu, sc[i][0], x_src);
                const float a1 = __shfl_sync(0xffffffffu, sc[i][1], x_src);
                const float a2 = __shfl_sync(0xffffffffu, sc[i][2], x_src);
                const float a3 = __shfl_sync(0xffffffffu, sc[i][3], x_src);
                const float c0 = __shfl_sync(0xffffffffu, sc[i][0], x_src + 4);
                const float c1 = __shfl_sync(0xffffffffu, sc[i][1], x_src + 4);
                const float c2 = __shfl_sync(0xffffffffu, sc[i][2], x_src + 4);
                const float c3 = __shfl_sync(0xffffffffu, sc[i][3], x_src + 4);
                s[i][0] = x_odd ? a1 : a0;
                s[i][1] = x_odd ? c1 : c0;
                s[i][2] = x_odd ? a3 : a2;
                s[i][3] = x_odd ? c3 : c2;
                mx[i] = -INFINITY;
            }
            const bool plain = kt + 15 + (rel_tab ? rel_extent : 0) <= eff_pos0;   // all keys visible to all rows, no rel term
            if (plain) {
#pragma unroll
                for (int i = 0; i < NT; ++i) {
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        s[i][ks] = __fadd_rn(__fmul_rn(s[i][ks], attn_scale), 0.0f);
                        mx[i] = fmaxf(mx[i], s[i][ks]);
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < NT; ++i) {
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int kp = kt + 8 * (ks >> 1) + 2 * t + (ks & 1);
                        const bool live = ok[i] && kp <= pos[i];
                        const int d = pos[i] - kp;
                        const float bias = (live && rel_tab && d < rel_extent)
                                               ? bf_f(__ldg(rel_tab + prow[i] * rel_extent + d))
                                               : 0.0f;
                        s[i][ks] = live ? __fadd_rn(__fmul_rn(s[i][ks], attn_scale), bias) : -INFINITY;
                        mx[i] = fmaxf(mx[i], s[i][ks]);
                    }
                }
            }
            // 3. P = expf(score - max) as BF16 B fragments (a masked key has P = 0 exactly), sum l
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                const float mu = (mn == -INFINITY) ? 0.0f : mn;
                // expf(+-0) == 1 exactly (the test probes it on the device): no expf while the max does not move
                const float dm = m[i] - mu;
                alpha[i] = (m[i] == -INFINITY) ? 0.0f : (dm == 0.0f) ? 1.0f : expf(dm);
                m[i] = mn;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float p0 = expf(s[i][2 * j] - mu);
                    const float p1 = expf(s[i][2 * j + 1] - mu);
                    const float h0 = bf_round(p0);
                    const float h1 = bf_round(p1);
                    pb[i][j] = pack_bf16_pair(h0, h1);
                    float ps;
                    if constexpr (P2) {
                        const float l0 = bf_round(p0 - h0);
                        const float l1 = bf_round(p1 - h1);
                        pl[i][j] = pack_bf16_pair(l0, l1);
                        ps = __fadd_rn(__fadd_rn(h0, l0), __fadd_rn(h1, l1));
                    } else {
                        pl[i][j] = 0u;
                        ps = __fadd_rn(h0, h1);
                    }
                    l[i] = (j == 0) ? __fmaf_rn(l[i], alpha[i], ps) : __fadd_rn(l[i], ps);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < NT; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    pb[i][j] = static_cast<uint32_t>(__float_as_int(sc[i][2 * j])) ^ (static_cast<uint32_t>(__float_as_int(sc[i][2 * j + 1])) >> 16);
                    pl[i][j] = pb[i][j];
                }
            }
        }
        // Rescale of the accumulators of q vector 8 i + 2 t + e by its alpha (x * 1.0f == x: no rescale when the
        // max of both q vectors did not move)
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            const float aq0 = __shfl_sync(0xffffffffu, alpha[i], 8 * t);
            const float aq1 = __shfl_sync(0xffffffffu, alpha[i], 8 * t + 4);
            if (aq0 != 1.0f || aq1 != 1.0f) {
#pragma unroll
                for (int md = 0; md < 8; ++md) {
                    acc[i][md][0] = __fmul_rn(acc[i][md][0], aq0);
                    acc[i][md][1] = __fmul_rn(acc[i][md][1], aq1);
                    acc[i][md][2] = __fmul_rn(acc[i][md][2], aq0);
                    acc[i][md][3] = __fmul_rn(acc[i][md][3], aq1);
                }
            }
        }

        // 4. P V: 128 dims x 8 q vectors per n-tile, V decoded in registers between the HMMA
        uint32_t vlo[4], vhi[4];
        TcvTab v_tab[4];
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
            const uint8_t* rv = raw + ((kq >> 1) * 8 + 2 * t + (kq & 1)) * kTcvRawTok;
            vlo[kq] = *reinterpret_cast<const uint32_t*>(rv + 48 + 4 * g);
            vhi[kq] = *reinterpret_cast<const uint16_t*>(rv + 80 + 2 * g);
            v_tab[kq] = tcv_tab(sm_sc[rv[100 + (g >> 1)] & 0x7fu]);
        }
#pragma unroll
        for (int ap = 0; ap < 2; ++ap) {
            uint32_t x[4][4];
#pragma unroll
            for (int kq = 0; kq < 4; ++kq) {
                if constexpr ((ABL & 2) == 0) {
                    const uint32_t e = __byte_perm(vlo[kq], 0u, ap ? 0x4342 : 0x4140);
                    tcv_piece(x[kq], e, sm_hs[(vhi[kq] >> (8 * ap)) & 0xffu], v_tab[kq]);
                } else {
                    x[kq][0] = vlo[kq]; x[kq][1] = vhi[kq]; x[kq][2] = v_tab[kq].lp; x[kq][3] = v_tab[kq].hp;
                }
            }
#pragma unroll
            for (int ml = 0; ml < 4; ++ml) {
                const int md = 4 * ap + ml;   // rows g, g + 8 = dims 16 g + 2 md, 16 g + 2 md + 1
                const uint32_t a0 = __byte_perm(x[0][ml], x[1][ml], 0x5410);
                const uint32_t a1 = __byte_perm(x[0][ml], x[1][ml], 0x7632);
                const uint32_t a2 = __byte_perm(x[2][ml], x[3][ml], 0x5410);
                const uint32_t a3 = __byte_perm(x[2][ml], x[3][ml], 0x7632);
                if constexpr ((ABL & 16) == 0) {
#pragma unroll
                    for (int i = 0; i < NT; ++i) {
                        mma_bf16_m16n8k16(acc[i][md], a0, a1, a2, a3, pb[i][0], pb[i][1]);
                        if constexpr (P2) mma_bf16_m16n8k16(acc[i][md], a0, a1, a2, a3, pl[i][0], pl[i][1]);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < NT; ++i) sink_bits ^= a0 ^ a1 ^ a2 ^ a3 ^ pb[i][0] ^ pb[i][1] ^ pl[i][0] ^ pl[i][1];
                }
            }
        }
        rs = (rs == R - 1) ? 0 : rs + 1;
        rs_f = (rs_f == R - 1) ? 0 : rs_f + 1;
    }
    if constexpr (ABL != 0) acc[0][0][0] += static_cast<float>(sink_bits & 1u);

    // ---- merge of the W chains of the CTA, in warp order ----
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (t == 0) sm_ml[warp * MR + g + 8 * i] = make_float2(m[i], l[i]);
    }
    __syncthreads();
    // The accumulators of this thread belong to the q vectors qv = 8 i + 2 t + e.
    float mf[NT][2], lf[NT][2];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int qv = 8 * i + 2 * t + e;
            float mfv = -INFINITY, lfv = 0.0f;
#pragma unroll 1
            for (int w = 0; w < W; ++w) {
                const float2 ml = sm_ml[w * MR + qv];
                if (ml.y > 0.0f) mfv = fmaxf(mfv, ml.x);
            }
#pragma unroll 1
            for (int w = 0; w < W; ++w) {
                const float2 ml = sm_ml[w * MR + qv];
                if (ml.y > 0.0f) lfv = __fmaf_rn(ml.y, expf(ml.x - mfv), lfv);
            }
            const float2 own = sm_ml[warp * MR + qv];
            const float ws = (own.y > 0.0f) ? expf(own.x - mfv) : 0.0f;
#pragma unroll
            for (int md = 0; md < 8; ++md) {
                acc[i][md][e] = __fmul_rn(acc[i][md][e], ws);
                acc[i][md][2 + e] = __fmul_rn(acc[i][md][2 + e], ws);
            }
            mf[i][e] = mfv;
            lf[i][e] = lfv;
        }
    }
    // All warps are past the key loop (barrier above): the Q fragment buffer is now the merge sum.
#pragma unroll 1
    for (int r = 0; r < W; ++r) {
        if (warp == r) {
#pragma unroll
            for (int i = 0; i < NT; ++i) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
#pragma unroll
                    for (int k4 = 0; k4 < 4; ++k4) {
                        // dims 16 g + 4 k4 .. + 3 of q vector 8 i + 2 t + e
                        float4* p = reinterpret_cast<float4*>(sm_sum + (8 * i + 2 * t + e) * 128 + 16 * g + 4 * k4);
                        if (r > 0) {
                            const float4 sv = *p;
                            acc[i][2 * k4][e] = __fadd_rn(sv.x, acc[i][2 * k4][e]);
                            acc[i][2 * k4][2 + e] = __fadd_rn(sv.y, acc[i][2 * k4][2 + e]);
                            acc[i][2 * k4 + 1][e] = __fadd_rn(sv.z, acc[i][2 * k4 + 1][e]);
                            acc[i][2 * k4 + 1][2 + e] = __fadd_rn(sv.w, acc[i][2 * k4 + 1][2 + e]);
                        }
                        if (r < W - 1) {
                            *p = make_float4(acc[i][2 * k4][e], acc[i][2 * k4][2 + e], acc[i][2 * k4 + 1][e], acc[i][2 * k4 + 1][2 + e]);
                        }
                    }
                }
            }
        }
        if (r < W - 1) __syncthreads();
    }
    if (warp != W - 1) return;

    // ---- epilogue (last warp): back from the rotated domain, one split entry per (row, q head) ----
    // Bits 0..3 of the dim are in the thread, bits 4..6 = g.
#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int qv = 8 * i + 2 * t + e;
            float v[16];
#pragma unroll
            for (int md = 0; md < 8; ++md) {
                v[2 * md] = acc[i][md][e];
                v[2 * md + 1] = acc[i][md][2 + e];
            }
#pragma unroll
            for (int h = 1; h < 16; h <<= 1) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((j & h) == 0) {
                        const float x0 = v[j], x1 = v[j + h];
                        v[j] = x0 + x1;
                        v[j + h] = x0 - x1;
                    }
                }
            }
#pragma unroll
            for (int mm = 1; mm <= 4; mm <<= 1) {
                const bool hi = (g & mm) != 0;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float p = __shfl_xor_sync(0xffffffffu, v[j], 4 * mm);
                    v[j] = hi ? (p - v[j]) : (v[j] + p);
                }
            }
            if (qv < NQ) {
                const int lr = qv / G;
                const size_t idx = (static_cast<size_t>(lr) * heads + kvh * G + (qv - lr * G)) * kAttnMaxSplits + split;
                float* dst = a.s[strm].part_o + idx * 128 + 16 * g;
#pragma unroll
                for (int j = 0; j < 16; ++j) dst[j] = v[j] * 0.08838834764831845f * kv_rot_sign(16 * g + j);
                if (g == 0) a.s[strm].part_ml[idx] = make_float2(mf[i][e], lf[i][e]);
            }
        }
    }
}

// =============================================================================
// 11. Batched Prefill Dense GEMM (sm_89 BF16 Tensor Core m16n8k16: BM=64, BN=64, BK_STAGE=128/64/32)
// =============================================================================
__device__ __forceinline__ void tc_load_x_tile_64x32(
    const __nv_bfloat16* __restrict__ x, int t0, int rows, int k0, int K,
    uint16_t (&sx)[64][40]) {
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = threadIdx.x + pass * 128;
        const int lt = idx >> 2;       // 0..63
        const int lk = (idx & 3) * 8;  // 0, 8, 16, 24
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (t0 + lt < rows && k0 + lk < K) {
            v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(t0 + lt) * K + k0 + lk));
        }
        *reinterpret_cast<uint4*>(&sx[lt][lk]) = v;
    }
}

__device__ __forceinline__ void tc_load_x_indexed_64x32(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ sm_idx, int cnt, int k0, int K,
    uint16_t (&sx)[64][40]) {
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = threadIdx.x + pass * 128;
        const int lt = idx >> 2;       // 0..63
        const int lk = (idx & 3) * 8;  // 0, 8, 16, 24
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (lt < cnt && k0 + lk < K) {
            v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(sm_idx[lt]) * K + k0 + lk));
        }
        *reinterpret_cast<uint4*>(&sx[lt][lk]) = v;
    }
}

__device__ __forceinline__ void tc_load_a_frags_64(
    const uint16_t (&sx)[64][40], int mt, int g, int t,
    uint32_t (&a_lo)[4], uint32_t (&a_hi)[4]) {
    const int r0 = mt * 16 + g;
    const int r1 = r0 + 8;
    a_lo[0] = *reinterpret_cast<const uint32_t*>(&sx[r0][2 * t]);
    a_lo[1] = *reinterpret_cast<const uint32_t*>(&sx[r1][2 * t]);
    a_lo[2] = *reinterpret_cast<const uint32_t*>(&sx[r0][2 * t + 8]);
    a_lo[3] = *reinterpret_cast<const uint32_t*>(&sx[r1][2 * t + 8]);
    a_hi[0] = *reinterpret_cast<const uint32_t*>(&sx[r0][16 + 2 * t]);
    a_hi[1] = *reinterpret_cast<const uint32_t*>(&sx[r1][16 + 2 * t]);
    a_hi[2] = *reinterpret_cast<const uint32_t*>(&sx[r0][16 + 2 * t + 8]);
    a_hi[3] = *reinterpret_cast<const uint32_t*>(&sx[r1][16 + 2 * t + 8]);
}

__device__ __forceinline__ void tc_store_dense_epilogue_64(
    const float (&acc)[4][2][4], __nv_bfloat16* out_bf16, float* out_fp32,
    int t0, int rows, int n_warp_base, int N, int g, int t) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int r0 = t0 + mt * 16 + g;
        const int r1 = r0 + 8;
        if (r0 >= rows && r1 >= rows) continue;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = n_warp_base + nt * 8 + 2 * t;
            if (c0 + 1 < N) {
                if (r0 < rows) {
                    const size_t idx0 = static_cast<size_t>(r0) * N + c0;
                    if (out_bf16) {
                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + idx0) =
                            __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
                    }
                    if (out_fp32) {
                        out_fp32[idx0] = acc[mt][nt][0];
                        out_fp32[idx0 + 1] = acc[mt][nt][1];
                    }
                }
                if (r1 < rows) {
                    const size_t idx1 = static_cast<size_t>(r1) * N + c0;
                    if (out_bf16) {
                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + idx1) =
                            __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
                    }
                    if (out_fp32) {
                        out_fp32[idx1] = acc[mt][nt][2];
                        out_fp32[idx1 + 1] = acc[mt][nt][3];
                    }
                }
            } else if (c0 < N) {
                if (r0 < rows) {
                    const size_t idx0 = static_cast<size_t>(r0) * N + c0;
                    if (out_bf16) out_bf16[idx0] = to_bf(acc[mt][nt][0]);
                    if (out_fp32) out_fp32[idx0] = acc[mt][nt][0];
                }
                if (r1 < rows) {
                    const size_t idx1 = static_cast<size_t>(r1) * N + c0;
                    if (out_bf16) out_bf16[idx1] = to_bf(acc[mt][nt][2]);
                    if (out_fp32) out_fp32[idx1] = acc[mt][nt][2];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128) gemm_q6_g32_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ lo4,
    const uint8_t* __restrict__ hi2,
    const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int rows, int N, int K) {
    __shared__ __align__(16) uint16_t sx[64][40];
    __shared__ __align__(16) uint8_t sw_lo4[64][80];   // 64 B active per row (4 groups x 16 B), stride 80 B = 0 bank conflicts
    __shared__ __align__(16) uint8_t sw_hi2[64][48];   // 32 B active per row (4 groups x 8 B), stride 48 B = 0 bank conflicts
    __shared__ __align__(16) __half sw_sc[64][8];      // 4 scales per row

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (t0 >= rows || n_blk_base >= N) return;
    const int n_warp_base = n_blk_base + warp * 16;

    const int num_groups = K >> 5;
    const size_t lo4_stride = static_cast<size_t>(K >> 1);
    const size_t hi2_stride = static_cast<size_t>(K >> 2);

    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 128) {
        const int g_base = k_base >> 5;
        const int k_steps = min(4, (K - k_base) >> 5);

        // Coalesced uint4 staging of 64 rows x k_steps groups (up to 64 B lo4, 32 B hi2, 8 B scales per row)
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = threadIdx.x + pass * 128;
            const int lr = idx >> 2;
            const int c16 = idx & 3;
            uint4 lv = make_uint4(0u, 0u, 0u, 0u);
            if (n_blk_base + lr < N && c16 < k_steps) {
                const size_t off = static_cast<size_t>(n_blk_base + lr) * lo4_stride + static_cast<size_t>(g_base + c16) * 16;
                lv = __ldg(reinterpret_cast<const uint4*>(lo4 + off));
            }
            *reinterpret_cast<uint4*>(&sw_lo4[lr][c16 * 16]) = lv;
        }
        {
            const int lr = threadIdx.x >> 1;
            const int c16 = threadIdx.x & 1;
            uint4 hv = make_uint4(0u, 0u, 0u, 0u);
            if (n_blk_base + lr < N && c16 * 2 < k_steps) {
                const size_t off = static_cast<size_t>(n_blk_base + lr) * hi2_stride + static_cast<size_t>(g_base + c16 * 2) * 8;
                if (c16 * 2 + 1 < k_steps && ((hi2_stride & 15u) == 0u)) {
                    hv = __ldg(reinterpret_cast<const uint4*>(hi2 + off));
                } else {
                    const uint2 h0 = __ldg(reinterpret_cast<const uint2*>(hi2 + off));
                    const uint2 h1 = (c16 * 2 + 1 < k_steps) ? __ldg(reinterpret_cast<const uint2*>(hi2 + off + 8)) : make_uint2(0u, 0u);
                    hv = make_uint4(h0.x, h0.y, h1.x, h1.y);
                }
            }
            *reinterpret_cast<uint4*>(&sw_hi2[lr][c16 * 16]) = hv;
        }
        if (threadIdx.x < 64) {
            const int lr = threadIdx.x;
            if (n_blk_base + lr < N) {
                const __half* sp = scales + static_cast<size_t>(n_blk_base + lr) * num_groups + g_base;
                if (k_steps == 4 && ((num_groups & 3) == 0)) {
                    *reinterpret_cast<uint2*>(&sw_sc[lr][0]) = __ldg(reinterpret_cast<const uint2*>(sp));
                } else {
                    for (int s = 0; s < k_steps; ++s) sw_sc[lr][s] = __ldg(sp + s);
                }
            } else {
                *reinterpret_cast<uint2*>(&sw_sc[lr][0]) = make_uint2(0u, 0u);
            }
        }

        for (int gg = 0; gg < k_steps; ++gg) {
            tc_load_x_tile_64x32(x, t0, rows, k_base + gg * 32, K, sx);
            __syncthreads();

            uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lr = warp * 16 + nt * 8 + g;
                const float sc = __half2float(sw_sc[lr][gg]);
                const uint8_t* lg = &sw_lo4[lr][gg * 16];
                const uint8_t* hg = &sw_hi2[lr][gg * 8];
                auto dec_pair = [&](int idx) -> uint32_t {
                    const uint32_t lb = lg[idx];
                    const uint32_t hb = hg[idx >> 1];
                    const int sh = (idx & 1) * 4;
                    const int q0 = static_cast<int>((lb & 0xfu) | (((hb >> sh) & 3u) << 4)) - 32;
                    const int q1 = static_cast<int>((lb >> 4) | (((hb >> (sh + 2)) & 3u) << 4)) - 32;
                    return pack_bf16_pair(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc);
                };
                b_lo[nt][0] = dec_pair(t);
                b_lo[nt][1] = dec_pair(t + 4);
                b_hi[nt][0] = dec_pair(t + 8);
                b_hi[nt][1] = dec_pair(t + 12);
            }

#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (t0 + mt * 16 >= rows) break;
                uint32_t a_lo[4], a_hi[4];
                tc_load_a_frags_64(sx, mt, g, t, a_lo, a_hi);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_bf16_m16n8k16(acc[mt][nt], a_lo[0], a_lo[1], a_lo[2], a_lo[3], b_lo[nt][0], b_lo[nt][1]);
                    mma_bf16_m16n8k16(acc[mt][nt], a_hi[0], a_hi[1], a_hi[2], a_hi[3], b_hi[nt][0], b_hi[nt][1]);
                }
            }
            __syncthreads();
        }
    }

    tc_store_dense_epilogue_64(acc, out_bf16, out_fp32, t0, rows, n_warp_base, N, g, t);
}

// 11b. Wide-tile Q6_G32 prefill GEMM (P4 / P5): same output bits as gemm_q6_g32_prefill_kernel.
// CTA tile BM x BN, warp tile BM x 16 (all CTA rows, 16 own columns), k64 stages with cp.async (x swizzled, raw
// Q6 bytes), B decoded once per warp in registers (SWAR + one FFMA per value), A via ldmatrix. Per output element
// the mma sequence equals gemm_q6_g32_prefill_kernel: acc = 0, then for each 32-group in increasing k:
// m16n8k16 on k 0..15 of the group, then on k 16..31, with the same A and B fragment values. Output rows are
// independent, so the M tiling does not change bits. One launch can run up to kQ6GroupMax matrices.
struct Q6PfGroup {
    Q6LinearDesc d[kQ6GroupMax];
    int tile0[kQ6GroupMax + 1];
    int n;
    int rows;
    int K;
};

__device__ __forceinline__ void q6pf_cp16(uint32_t s, const void* g, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(bytes));
}
__device__ __forceinline__ void q6pf_cp4(uint32_t s, const void* g, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(g), "r"(bytes));
}
__device__ __forceinline__ void q6pf_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N_>
__device__ __forceinline__ void q6pf_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N_)); }

// Decodes the B fragments of one 32-group for lane (g, t): out[w] = bf16x2 of k = 8w + 2t, 8w + 2t + 1, i.e. the
// values of q6_dec_pair_bf16(lo byte 4w + t, hi byte 2w + (t >> 1), shift 4 (t & 1)).
// lv: the 16 lo4 bytes of the group, h0/h1: the 8 hi2 bytes, sc: the group scale.
// Value bits are built as 0x3F0000 | q << 16 = 0.5 + q / 256 (exact) and turned into (q - 32) * sc with one FFMA:
// fma(0.5 + q / 256, 256 sc, -160 sc) has the exact product (q - 32) sc before its single rounding, so it equals
// float(q - 32) * sc (also exact) for every finite sc. Only the sign of an exact zero differs: (q - 32) * sc with
// q = 32 is -0 when sc has its sign bit set; such groups (and inf / NaN scales) take the reference arithmetic.
__device__ __forceinline__ void q6pf_decode_group(const uint4 lv, uint32_t h0, uint32_t h1, uint32_t sch,
                                                uint32_t selg, int hsh, uint32_t magic, bool fast, uint32_t (&out)[4]) {
    const uint32_t G = __byte_perm(__byte_perm(lv.x, lv.y, selg), __byte_perm(lv.z, lv.w, selg), 0x5410);
    const uint32_t Hn = __byte_perm(h0 >> hsh, h1 >> hsh, 0x6420);
    const uint32_t E = (G & 0x0F0F0F0Fu) | ((Hn << 4) & 0x30303030u);          // q of k = 8w + 2t
    const uint32_t O = ((G >> 4) & 0x0F0F0F0Fu) | ((Hn << 2) & 0x30303030u);   // q of k = 8w + 2t + 1
    const __half_raw hr{static_cast<unsigned short>(sch)};
    const float sc = __half2float(__half(hr));
    if (fast) {   // 0 < sc < inf (checked by the caller for the whole stage)
        const float s256 = sc * 256.0f;
        const float c160 = sc * -160.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            // magic = 0x3F000000 in a register (opaque to the compiler) so the selector stays an immediate
            const float f0 = __fmaf_rn(__uint_as_float(__byte_perm(E, magic, 0x7044u | (w << 8))), s256, c160);
            const float f1 = __fmaf_rn(__uint_as_float(__byte_perm(O, magic, 0x7044u | (w << 8))), s256, c160);
            out[w] = pack_bf16_pair(f0, f1);
        }
    } else {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int q0 = static_cast<int>((E >> (8 * w)) & 0xffu) - 32;
            const int q1 = static_cast<int>((O >> (8 * w)) & 0xffu) - 32;
            out[w] = pack_bf16_pair(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc);
        }
    }
}

template <int NW, int MT>
struct Q6PfCfg {
    static constexpr int BM = MT * 16;
    static constexpr int BN = NW * 16;
    static constexpr int XS = BM * 128;   // x stage bytes (BM rows x 64 bf16, 16 B chunks XOR-swizzled by row & 7)
    static constexpr int WLO = BN * 32;   // 2 groups x 16 B lo4 per column
    static constexpr int WHI = BN * 16;   // 2 groups x 8 B hi2
    static constexpr int WSC = BN * 4;    // 2 half scales
    static constexpr int STAGE = XS + WLO + WHI + WSC;
    static constexpr int XCP = BM * 8 / (NW * 32);   // x 16 B copies per thread and stage
};

template <int NW, int MT, int S, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) gemm_q6_g32_pf_wide_kernel(const Q6PfGroup G) {
    using C = Q6PfCfg<NW, MT>;
    static_assert(C::XCP >= 1 && (C::BM * 8) % (NW * 32) == 0, "x copy split");
    extern __shared__ __align__(128) uint8_t q6pf_smem[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int tile = static_cast<int>(blockIdx.x);
    int mi = 0;
#pragma unroll
    for (int j = 1; j < kQ6GroupMax; ++j)
        if (j < G.n && tile >= G.tile0[j]) mi = j;
    const __nv_bfloat16* x = G.d[0].x;
    const uint8_t* lo4 = G.d[0].lo4;
    const uint8_t* hi2 = G.d[0].hi2;
    const __half* scales = G.d[0].scales;
    __nv_bfloat16* out_bf16 = G.d[0].out_bf16;
    float* out_fp32 = G.d[0].out_fp32;
    int N = G.d[0].N;
    int tile0 = G.tile0[0];
#pragma unroll
    for (int j = 1; j < kQ6GroupMax; ++j) {
        if (j == mi) {
            x = G.d[j].x; lo4 = G.d[j].lo4; hi2 = G.d[j].hi2; scales = G.d[j].scales;
            out_bf16 = G.d[j].out_bf16; out_fp32 = G.d[j].out_fp32; N = G.d[j].N; tile0 = G.tile0[j];
        }
    }
    const int rows = G.rows;
    const int K = G.K;
    const int mtiles = (rows + C::BM - 1) / C::BM;
    const int lt = tile - tile0;
    const int n_tile = lt / mtiles;
    const int m0 = (lt - n_tile * mtiles) * C::BM;
    const int n0 = n_tile * C::BN;
    const int nk = K >> 6;

    const uint32_t sbase = smem_u32(q6pf_smem);

    // Per-thread copy plan (fixed over k): x rows r0 + i * (NW * 4), chunk tid & 7; weight column tid / 4 (+ NW * 8),
    // part tid & 3 (0, 1: lo4 16 B halves, 2: hi2 16 B, 3: two scales).
    const __nv_bfloat16* xsrc[C::XCP];
    int xbytes[C::XCP];
    const int xr0 = tid >> 3;
    const int xch = tid & 7;
    const uint32_t xdst = static_cast<uint32_t>(xr0 * 128 + ((xch ^ (xr0 & 7)) << 4));
#pragma unroll
    for (int i = 0; i < C::XCP; ++i) {
        const int gr = m0 + xr0 + i * (NW * 4);
        xbytes[i] = gr < rows ? 16 : 0;
        xsrc[i] = x + static_cast<size_t>(gr < rows ? gr : 0) * K + xch * 8;
    }
    const int part = tid & 3;
    const uint8_t* wsrc[2];
    int wbytes[2];
    uint32_t wdst[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = (tid >> 2) + i * (NW * 8);
        const int gn = n0 + col;
        const size_t nr = static_cast<size_t>(gn < N ? gn : 0);
        const bool ok = gn < N;
        if (part < 2) {
            wsrc[i] = lo4 + nr * static_cast<size_t>(K >> 1) + part * 16;
            wdst[i] = C::XS + col * 32 + part * 16;
            wbytes[i] = ok ? 16 : 0;
        } else if (part == 2) {
            wsrc[i] = hi2 + nr * static_cast<size_t>(K >> 2);
            wdst[i] = C::XS + C::WLO + col * 16;
            wbytes[i] = ok ? 16 : 0;
        } else {
            wsrc[i] = reinterpret_cast<const uint8_t*>(scales + nr * static_cast<size_t>(K >> 5));
            wdst[i] = C::XS + C::WLO + C::WHI + col * 4;
            wbytes[i] = ok ? 4 : 0;
        }
    }
    const int wstep = part < 2 ? 32 : (part == 2 ? 16 : 4);   // bytes per k64 stage

    auto load_stage = [&](int slot, int kt) {
        const uint32_t sb = sbase + slot * C::STAGE;
#pragma unroll
        for (int i = 0; i < C::XCP; ++i) { q6pf_cp16(sb + xdst + i * (NW * 4 * 128), xsrc[i], xbytes[i]); xsrc[i] += 64; }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (part == 3) q6pf_cp4(sb + wdst[i], wsrc[i], wbytes[i]);
            else q6pf_cp16(sb + wdst[i], wsrc[i], wbytes[i]);
            wsrc[i] += wstep;
        }
        (void)kt;
    };

    float acc[MT][2][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

#pragma unroll
    for (int s = 0; s < S - 1; ++s) {
        if (s < nk) load_stage(s, s);
        q6pf_commit();
    }

    const uint32_t selg = static_cast<uint32_t>(t | ((t + 4) << 4));
    const uint32_t magic = 0x3F000000u | (static_cast<uint32_t>(K) >> 31);   // K >= 0: always 0x3F000000
    const int hsh = 4 * t;
    // ldmatrix lane offsets for (group gg, k16 half h): row lane & 15, 16 B chunk 4 gg + 2 h + (lane >> 4), swizzled.
    const int a_row = lane & 15;
    uint32_t a_off[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) a_off[c] = static_cast<uint32_t>(a_row * 128 + (((2 * c + (lane >> 4)) ^ (a_row & 7)) << 4));
    const int mt_n = min(MT, (rows - m0 + 15) >> 4);   // m16 tiles with at least one valid row
    const uint32_t wcol0 = static_cast<uint32_t>(C::XS + (warp * 16 + g) * 32);
    const uint32_t hcol0 = static_cast<uint32_t>(C::XS + C::WLO + (warp * 16 + g) * 16);
    const uint32_t scol0 = static_cast<uint32_t>(C::XS + C::WLO + C::WHI + (warp * 16 + g) * 4);

    uint4 lv[2][2];
    uint4 hv[2];
    uint32_t sv[2];
    auto compute = [&](int slot, auto full_tag, bool fast) {
        constexpr bool FULL = decltype(full_tag)::value;
        const uint32_t xs = sbase + slot * C::STAGE;
#pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
            uint32_t b[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                q6pf_decode_group(lv[nt][gg], gg ? hv[nt].z : hv[nt].x, gg ? hv[nt].w : hv[nt].y,
                                            gg ? (sv[nt] >> 16) : (sv[nt] & 0xffffu), selg, hsh, magic, fast, b[nt]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (!FULL && mt >= mt_n) break;
                uint32_t alo[4], ahi[4];
                ldmatrix4(alo, xs + a_off[2 * gg] + mt * 2048);
                ldmatrix4(ahi, xs + a_off[2 * gg + 1] + mt * 2048);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_bf16_m16n8k16(acc[mt][nt], alo[0], alo[1], alo[2], alo[3], b[nt][0], b[nt][1]);
                    mma_bf16_m16n8k16(acc[mt][nt], ahi[0], ahi[1], ahi[2], ahi[3], b[nt][2], b[nt][3]);
                }
            }
        }
    };

    auto main_loop = [&](auto full_tag) {
        int slot = 0;
#pragma unroll 1
        for (int kt = 0; kt < nk; ++kt) {
            q6pf_wait<S - 2>();
            __syncthreads();
            {
                const int nx = kt + S - 1;
                int ns = slot + S - 1;
                if (ns >= S) ns -= S;
                if (nx < nk) load_stage(ns, nx);
                q6pf_commit();
            }
            const uint8_t* ws = q6pf_smem + slot * C::STAGE;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                lv[nt][0] = *reinterpret_cast<const uint4*>(ws + wcol0 + nt * 256);
                lv[nt][1] = *reinterpret_cast<const uint4*>(ws + wcol0 + nt * 256 + 16);
                hv[nt] = *reinterpret_cast<const uint4*>(ws + hcol0 + nt * 128);
                sv[nt] = *reinterpret_cast<const uint32_t*>(ws + scol0 + nt * 32);
            }
            // fast decode when all 4 scales of this lane are in (0, inf): halves 0x0001..0x7BFF
            const bool fast = ((sv[0] & 0xffffu) - 1u < 0x7BFFu) & ((sv[0] >> 16) - 1u < 0x7BFFu) &
                              ((sv[1] & 0xffffu) - 1u < 0x7BFFu) & ((sv[1] >> 16) - 1u < 0x7BFFu);
            compute(slot, full_tag, fast);
            slot = (slot + 1 == S) ? 0 : slot + 1;
        }
    };
    if (mt_n == MT) main_loop(std::true_type{});
    else main_loop(std::false_type{});
    q6pf_wait<0>();

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = m0 + mt * 16 + g;
        const int r1 = r0 + 8;
        if (r0 >= rows) break;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = n0 + warp * 16 + nt * 8 + 2 * t;
            if (c0 + 1 < N) {
                const size_t idx0 = static_cast<size_t>(r0) * N + c0;
                if (out_bf16) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + idx0) = __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
                if (out_fp32) { out_fp32[idx0] = acc[mt][nt][0]; out_fp32[idx0 + 1] = acc[mt][nt][1]; }
                if (r1 < rows) {
                    const size_t idx1 = static_cast<size_t>(r1) * N + c0;
                    if (out_bf16) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + idx1) = __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
                    if (out_fp32) { out_fp32[idx1] = acc[mt][nt][2]; out_fp32[idx1 + 1] = acc[mt][nt][3]; }
                }
            } else if (c0 < N) {
                const size_t idx0 = static_cast<size_t>(r0) * N + c0;
                if (out_bf16) out_bf16[idx0] = to_bf(acc[mt][nt][0]);
                if (out_fp32) out_fp32[idx0] = acc[mt][nt][0];
                if (r1 < rows) {
                    const size_t idx1 = static_cast<size_t>(r1) * N + c0;
                    if (out_bf16) out_bf16[idx1] = to_bf(acc[mt][nt][2]);
                    if (out_fp32) out_fp32[idx1] = acc[mt][nt][2];
                }
            }
        }
    }
}


// Small-M (2 <= rows <= 16) Q6_G32 GEMM for joint verify: one warp per n8 output tile over the full K.
// It issues the same mma.m16n8k16 sequence with the same A/B fragment values as gemm_q6_g32_prefill_kernel
// (mt = 0, per 32-group: lo k16 then hi k16), so the output is bit-identical to that kernel. Difference: no
// shared-memory staging or __syncthreads, 4x more warps per output, and UF groups of weights loaded ahead,
// so the kernel streams weights near DRAM bandwidth instead of being latency bound at 36-96 blocks.
__device__ __forceinline__ uint32_t q6_dec_pair_bf16(uint32_t lb, uint32_t hb, int sh, float sc) {
    const int q0 = static_cast<int>((lb & 0xfu) | (((hb >> sh) & 3u) << 4)) - 32;
    const int q1 = static_cast<int>(((lb >> 4) & 0xfu) | (((hb >> (sh + 2)) & 3u) << 4)) - 32;
    return pack_bf16_pair(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc);
}

// Output stores of the m16 Q6 kernels (rows g and g + 8 of the n8 tile at n_base).
__device__ __forceinline__ void q6_m16_store(const float (&acc)[4], __nv_bfloat16* __restrict__ out_bf16,
                                             float* __restrict__ out_fp32, int rows, int N, int n_base, int g, int t) {
    const int c0 = n_base + 2 * t;
    const int r0 = g;
    const int r1 = g + 8;
    if (c0 + 1 < N) {
        if (r0 < rows) {
            const size_t idx0 = static_cast<size_t>(r0) * N + c0;
            if (out_bf16) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + idx0) = __floats2bfloat162_rn(acc[0], acc[1]);
            if (out_fp32) { out_fp32[idx0] = acc[0]; out_fp32[idx0 + 1] = acc[1]; }
        }
        if (r1 < rows) {
            const size_t idx1 = static_cast<size_t>(r1) * N + c0;
            if (out_bf16) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + idx1) = __floats2bfloat162_rn(acc[2], acc[3]);
            if (out_fp32) { out_fp32[idx1] = acc[2]; out_fp32[idx1 + 1] = acc[3]; }
        }
    } else if (c0 < N) {
        if (r0 < rows) {
            const size_t idx0 = static_cast<size_t>(r0) * N + c0;
            if (out_bf16) out_bf16[idx0] = to_bf(acc[0]);
            if (out_fp32) out_fp32[idx0] = acc[0];
        }
        if (r1 < rows) {
            const size_t idx1 = static_cast<size_t>(r1) * N + c0;
            if (out_bf16) out_bf16[idx1] = to_bf(acc[2]);
            if (out_fp32) out_fp32[idx1] = acc[2];
        }
    }
}

template <int UF>
__global__ void __launch_bounds__(128) gemm_q6_g32_m16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ lo4,
    const uint8_t* __restrict__ hi2,
    const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int rows, int N, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 8;
    if (n_base >= N) return;
    const int n = n_base + g;
    const size_t nrow = static_cast<size_t>(n < N ? n : n_base);
    const int ng = K >> 5;
    const uint4* rl = reinterpret_cast<const uint4*>(lo4 + nrow * static_cast<size_t>(K >> 1));
    const uint2* rh = reinterpret_cast<const uint2*>(hi2 + nrow * static_cast<size_t>(K >> 2));
    const __half* rs = scales + nrow * static_cast<size_t>(ng);
    const bool r0_ok = g < rows;
    const bool r1_ok = g + 8 < rows;
    const uint32_t* x0 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r0_ok ? g : 0) * K);
    const uint32_t* x1 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r1_ok ? g + 8 : 0) * K);
    const int bsh = 8 * t;
    const int hsh0 = 8 * (t >> 1);
    const int hsh1 = hsh0 + 16;
    const int sh = (t & 1) * 4;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto do_group = [&](int gi, const uint4& lv, const uint2& hv, float sc) {
        const int xo = gi * 16 + t;  // uint32 index of k = gi*32 + 2t
        const uint32_t a0 = r0_ok ? __ldg(x0 + xo) : 0u;
        const uint32_t a1 = r1_ok ? __ldg(x1 + xo) : 0u;
        const uint32_t a2 = r0_ok ? __ldg(x0 + xo + 4) : 0u;
        const uint32_t a3 = r1_ok ? __ldg(x1 + xo + 4) : 0u;
        const uint32_t a4 = r0_ok ? __ldg(x0 + xo + 8) : 0u;
        const uint32_t a5 = r1_ok ? __ldg(x1 + xo + 8) : 0u;
        const uint32_t a6 = r0_ok ? __ldg(x0 + xo + 12) : 0u;
        const uint32_t a7 = r1_ok ? __ldg(x1 + xo + 12) : 0u;
        // pair idx t, t+4, t+8, t+12: lo4 byte idx = byte t of word idx>>2; hi2 byte idx>>1; shift (idx&1)*4
        const uint32_t b0 = q6_dec_pair_bf16((lv.x >> bsh) & 0xffu, (hv.x >> hsh0) & 0xffu, sh, sc);
        const uint32_t b1 = q6_dec_pair_bf16((lv.y >> bsh) & 0xffu, (hv.x >> hsh1) & 0xffu, sh, sc);
        const uint32_t b2 = q6_dec_pair_bf16((lv.z >> bsh) & 0xffu, (hv.y >> hsh0) & 0xffu, sh, sc);
        const uint32_t b3 = q6_dec_pair_bf16((lv.w >> bsh) & 0xffu, (hv.y >> hsh1) & 0xffu, sh, sc);
        mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        mma_bf16_m16n8k16(acc, a4, a5, a6, a7, b2, b3);
    };

    int gi = 0;
    for (; gi + UF <= ng; gi += UF) {
        uint4 lv[UF];
        uint2 hv[UF];
        float sc[UF];
#pragma unroll
        for (int u = 0; u < UF; ++u) {
            lv[u] = __ldg(rl + gi + u);
            hv[u] = __ldg(rh + gi + u);
            sc[u] = __half2float(__ldg(rs + gi + u));
        }
#pragma unroll
        for (int u = 0; u < UF; ++u) do_group(gi + u, lv[u], hv[u], sc[u]);
    }
    for (; gi < ng; ++gi) do_group(gi, __ldg(rl + gi), __ldg(rh + gi), __half2float(__ldg(rs + gi)));

    q6_m16_store(acc, out_bf16, out_fp32, rows, N, n_base, g, t);
}

// Same tile as gemm_q6_g32_m16_kernel, but each warp first copies the next 8 groups of its 8 weight rows (lo4 128 B,
// hi2 64 B, scales 16 B per row) into its own shared-memory stage with coalesced 16 B cp.async (double buffered),
// then every lane reads the same lo4/hi2/scale values from shared memory that the original kernel loads from global
// memory. Fragments and the mma sequence are unchanged, so outputs are bit-identical. The original kernel loads 8
// distinct 16 B pieces per warp instruction from three arrays and streams ~120 GB/s on sm_89; this path ~180-225.
// Needs K % 256 == 0 and 16 B aligned lo4/hi2/scales (q6_m16_smem_ok).
constexpr int kQ6SmLo = 144, kQ6SmHi = 80, kQ6SmSc = 16;  // bytes per row per stage, padded against bank conflicts
constexpr int kQ6SmStage = 8 * (kQ6SmLo + kQ6SmHi + kQ6SmSc);

__device__ __forceinline__ void q6_cp16(void* smem, const void* gmem) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem));
}

__device__ __forceinline__ void q6_m16_tile_smem(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ lo4,
                                                 const uint8_t* __restrict__ hi2, const __half* __restrict__ scales,
                                                 __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_fp32,
                                                 int rows, int N, int K, int n_base, int lane, uint8_t* sm) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int ng = K >> 5;
    auto rowp = [&](int r) { const int n = n_base + r; return static_cast<size_t>(n < N ? n : n_base); };
    // copy assignment: lo4 chunks lane and lane + 32 (row c >> 3, 16 B part c & 7), hi2 row lane >> 2 part lane & 3,
    // scales row lane (lanes 0..7)
    const int lr = lane >> 3, lp = lane & 7, hr = lane >> 2, hp = lane & 3;
    const uint8_t* lo_g0 = lo4 + rowp(lr) * static_cast<size_t>(K >> 1) + lp * 16;
    const uint8_t* lo_g1 = lo4 + rowp(lr + 4) * static_cast<size_t>(K >> 1) + lp * 16;
    const uint8_t* hi_g = hi2 + rowp(hr) * static_cast<size_t>(K >> 2) + hp * 16;
    const uint8_t* sc_g = reinterpret_cast<const uint8_t*>(scales) + rowp(lane & 7) * static_cast<size_t>(ng * 2);
    auto issue = [&](int gi, int st) {
        uint8_t* b = sm + st * kQ6SmStage;
        q6_cp16(b + lr * kQ6SmLo + lp * 16, lo_g0 + gi * 16);
        q6_cp16(b + (lr + 4) * kQ6SmLo + lp * 16, lo_g1 + gi * 16);
        q6_cp16(b + 8 * kQ6SmLo + hr * kQ6SmHi + hp * 16, hi_g + gi * 8);
        if (lane < 8) q6_cp16(b + 8 * kQ6SmLo + 8 * kQ6SmHi + lane * kQ6SmSc, sc_g + gi * 2);
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const bool r0_ok = g < rows;
    const bool r1_ok = g + 8 < rows;
    const uint32_t* x0 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r0_ok ? g : 0) * K);
    const uint32_t* x1 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r1_ok ? g + 8 : 0) * K);
    const int bsh = 8 * t;
    const int hsh0 = 8 * (t >> 1);
    const int hsh1 = hsh0 + 16;
    const int sh = (t & 1) * 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue(0, 0);
    int st = 0;
    for (int gi = 0; gi < ng; gi += 8, st ^= 1) {
        if (gi + 8 < ng) {
            issue(gi + 8, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncwarp();
        const uint8_t* b = sm + st * kQ6SmStage;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint4 lv = *reinterpret_cast<const uint4*>(b + g * kQ6SmLo + u * 16);
            const uint2 hv = *reinterpret_cast<const uint2*>(b + 8 * kQ6SmLo + g * kQ6SmHi + u * 8);
            const float sc = __half2float(*reinterpret_cast<const __half*>(b + 8 * kQ6SmLo + 8 * kQ6SmHi + g * kQ6SmSc + u * 2));
            const int xo = (gi + u) * 16 + t;  // uint32 index of k = (gi + u) * 32 + 2t
            const uint32_t a0 = r0_ok ? __ldg(x0 + xo) : 0u;
            const uint32_t a1 = r1_ok ? __ldg(x1 + xo) : 0u;
            const uint32_t a2 = r0_ok ? __ldg(x0 + xo + 4) : 0u;
            const uint32_t a3 = r1_ok ? __ldg(x1 + xo + 4) : 0u;
            const uint32_t a4 = r0_ok ? __ldg(x0 + xo + 8) : 0u;
            const uint32_t a5 = r1_ok ? __ldg(x1 + xo + 8) : 0u;
            const uint32_t a6 = r0_ok ? __ldg(x0 + xo + 12) : 0u;
            const uint32_t a7 = r1_ok ? __ldg(x1 + xo + 12) : 0u;
            const uint32_t b0 = q6_dec_pair_bf16((lv.x >> bsh) & 0xffu, (hv.x >> hsh0) & 0xffu, sh, sc);
            const uint32_t b1 = q6_dec_pair_bf16((lv.y >> bsh) & 0xffu, (hv.x >> hsh1) & 0xffu, sh, sc);
            const uint32_t b2 = q6_dec_pair_bf16((lv.z >> bsh) & 0xffu, (hv.y >> hsh0) & 0xffu, sh, sc);
            const uint32_t b3 = q6_dec_pair_bf16((lv.w >> bsh) & 0xffu, (hv.y >> hsh1) & 0xffu, sh, sc);
            mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
            mma_bf16_m16n8k16(acc, a4, a5, a6, a7, b2, b3);
        }
        __syncwarp();
    }
    q6_m16_store(acc, out_bf16, out_fp32, rows, N, n_base, g, t);
}

template <int WPB>
__global__ void __launch_bounds__(32 * WPB) gemm_q6_g32_m16_smem_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ lo4, const uint8_t* __restrict__ hi2,
    const __half* __restrict__ scales, __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_fp32,
    int rows, int N, int K) {
    __shared__ __align__(16) uint8_t sm[WPB][2 * kQ6SmStage];
    const int warp = threadIdx.x >> 5;
    const int n_base = (static_cast<int>(blockIdx.x) * WPB + warp) * 8;
    if (n_base >= N) return;
    q6_m16_tile_smem(x, lo4, hi2, scales, out_bf16, out_fp32, rows, N, K, n_base, threadIdx.x & 31, sm[warp]);
}

// Several Q6 linears with the same rows and K in one launch: warp w of the grid owns n8 tile w of the matrices
// numbered consecutively (tile0[i] = first tile of matrix i). Per tile the work equals gemm_q6_g32_m16_smem_kernel.
struct Q6M16GroupParams {
    Q6LinearDesc d[kQ6GroupMax];
    int tile0[kQ6GroupMax];
    int n, rows, K;
};

template <int WPB>
__global__ void __launch_bounds__(32 * WPB) gemm_q6_g32_m16_group_kernel(const Q6M16GroupParams P) {
    __shared__ __align__(16) uint8_t sm[WPB][2 * kQ6SmStage];
    const int warp = threadIdx.x >> 5;
    const int tile = static_cast<int>(blockIdx.x) * WPB + warp;
    int i = 0;
    while (i + 1 < P.n && tile >= P.tile0[i + 1]) ++i;
    const Q6LinearDesc& d = P.d[i];
    const int n_base = (tile - P.tile0[i]) * 8;
    if (n_base >= d.N) return;
    q6_m16_tile_smem(d.x, d.lo4, d.hi2, d.scales, d.out_bf16, d.out_fp32, P.rows, d.N, P.K, n_base,
                     threadIdx.x & 31, sm[warp]);
}

__global__ void __launch_bounds__(128) gemm_q8_g32_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int rows, int N, int K) {
    __shared__ __align__(16) uint16_t sx[64][40];
    __shared__ __align__(16) int8_t sw_codes[64][80];  // 64 B active (2 groups x 32 B), stride 80 B
    __shared__ __align__(16) __half sw_sc[64][4];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (t0 >= rows || n_blk_base >= N) return;
    const int n_warp_base = n_blk_base + warp * 16;

    const int num_groups = K >> 5;

    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 64) {
        const int g_base = k_base >> 5;
        const int k_steps = min(2, (K - k_base) >> 5);

#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = threadIdx.x + pass * 128;
            const int lr = idx >> 2;
            const int c16 = idx & 3;
            uint4 cv = make_uint4(0u, 0u, 0u, 0u);
            if (n_blk_base + lr < N && c16 < k_steps * 2) {
                const size_t off = static_cast<size_t>(n_blk_base + lr) * K + k_base + c16 * 16;
                cv = __ldg(reinterpret_cast<const uint4*>(codes + off));
            }
            *reinterpret_cast<uint4*>(&sw_codes[lr][c16 * 16]) = cv;
        }
        if (threadIdx.x < 64) {
            const int lr = threadIdx.x;
            if (n_blk_base + lr < N) {
                const __half* sp = scales + static_cast<size_t>(n_blk_base + lr) * num_groups + g_base;
                sw_sc[lr][0] = __ldg(sp);
                sw_sc[lr][1] = (k_steps > 1) ? __ldg(sp + 1) : __float2half(0.0f);
            } else {
                sw_sc[lr][0] = sw_sc[lr][1] = __float2half(0.0f);
            }
        }

        for (int gg = 0; gg < k_steps; ++gg) {
            tc_load_x_tile_64x32(x, t0, rows, k_base + gg * 32, K, sx);
            __syncthreads();

            uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lr = warp * 16 + nt * 8 + g;
                const float sc = __half2float(sw_sc[lr][gg]);
                const int8_t* cg = &sw_codes[lr][gg * 32];
                auto dec_pair = [&](int col) -> uint32_t {
                    return pack_bf16_pair(static_cast<float>(cg[col]) * sc,
                                          static_cast<float>(cg[col + 1]) * sc);
                };
                b_lo[nt][0] = dec_pair(2 * t);
                b_lo[nt][1] = dec_pair(2 * t + 8);
                b_hi[nt][0] = dec_pair(16 + 2 * t);
                b_hi[nt][1] = dec_pair(16 + 2 * t + 8);
            }

#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (t0 + mt * 16 >= rows) break;
                uint32_t a_lo[4], a_hi[4];
                tc_load_a_frags_64(sx, mt, g, t, a_lo, a_hi);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_bf16_m16n8k16(acc[mt][nt], a_lo[0], a_lo[1], a_lo[2], a_lo[3], b_lo[nt][0], b_lo[nt][1]);
                    mma_bf16_m16n8k16(acc[mt][nt], a_hi[0], a_hi[1], a_hi[2], a_hi[3], b_hi[nt][0], b_hi[nt][1]);
                }
            }
            __syncthreads();
        }
    }

    tc_store_dense_epilogue_64(acc, out_bf16, out_fp32, t0, rows, n_warp_base, N, g, t);
}

__global__ void __launch_bounds__(128) gemm_bf16_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int rows, int N, int K) {
    __shared__ __align__(16) uint16_t sx[64][40];
    __shared__ __align__(16) uint16_t sw[64][40];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (t0 >= rows || n_blk_base >= N) return;
    const int n_warp_base = n_blk_base + warp * 16;

    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 32) {
        tc_load_x_tile_64x32(x, t0, rows, k0, K, sx);
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = threadIdx.x + pass * 128;
            const int lr = idx >> 2;
            const int lk = (idx & 3) * 8;
            uint4 wv = make_uint4(0u, 0u, 0u, 0u);
            if (n_blk_base + lr < N && k0 + lk < K) {
                wv = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(n_blk_base + lr) * K + k0 + lk));
            }
            *reinterpret_cast<uint4*>(&sw[lr][lk]) = wv;
        }
        __syncthreads();

        uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int wr = warp * 16 + nt * 8 + g;
            b_lo[nt][0] = *reinterpret_cast<const uint32_t*>(&sw[wr][2 * t]);
            b_lo[nt][1] = *reinterpret_cast<const uint32_t*>(&sw[wr][2 * t + 8]);
            b_hi[nt][0] = *reinterpret_cast<const uint32_t*>(&sw[wr][16 + 2 * t]);
            b_hi[nt][1] = *reinterpret_cast<const uint32_t*>(&sw[wr][16 + 2 * t + 8]);
        }

#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (t0 + mt * 16 >= rows) break;
            uint32_t a_lo[4], a_hi[4];
            tc_load_a_frags_64(sx, mt, g, t, a_lo, a_hi);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                mma_bf16_m16n8k16(acc[mt][nt], a_lo[0], a_lo[1], a_lo[2], a_lo[3], b_lo[nt][0], b_lo[nt][1]);
                mma_bf16_m16n8k16(acc[mt][nt], a_hi[0], a_hi[1], a_hi[2], a_hi[3], b_hi[nt][0], b_hi[nt][1]);
            }
        }
        __syncthreads();
    }

    tc_store_dense_epilogue_64(acc, out_bf16, out_fp32, t0, rows, n_warp_base, N, g, t);
}

// =============================================================================
// 12. Batched Expert-Grouped MoE Prefill (sm_89 BF16 Tensor Core m16n8k16, BM=64, BN=64, BK_STAGE=128!)
// =============================================================================
__global__ void __launch_bounds__(256) moe_plan_kernel(
    const int32_t* __restrict__ pick,
    int32_t* __restrict__ items,
    int32_t* __restrict__ members,
    int32_t* __restrict__ item_count,
    int rows, int top_k, int E, int tile) {
    __shared__ uint16_t wc[8 * 256];
    __shared__ int cnts[256];
    __shared__ int firsts[256];
    __shared__ int tile_offs[256];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pairs = rows * top_k;
    const int span = (pairs + 7) / 8;
    const int lo = warp * span;
    const int hi = min(pairs, lo + span);
    const unsigned below = (1u << lane) - 1u;

    for (int i = threadIdx.x; i < 8 * E; i += 256) wc[i] = 0;
    __syncthreads();

    // Pass 1: warp-parallel __match_any_sync histogram
    for (int i0 = lo; i0 < hi; i0 += 32) {
        const int i = i0 + lane;
        const int e = (i < hi) ? __ldg(pick + i) : -1;
        const unsigned m = __match_any_sync(0xffffffffu, e);
        if (e >= 0 && e < E && (m & below) == 0) {
            wc[warp * E + e] += static_cast<uint16_t>(__popc(m));
        }
        // Order this iteration's wc updates before the next iteration's read-modify-write of the same counter by
        // another lane (__match_any_sync gives no memory ordering; racecheck reports the hazard without it).
        __syncwarp();
    }
    __syncthreads();

    // Prefix sum across 8 warps per expert
    if (threadIdx.x < E) {
        const int e = threadIdx.x;
        int c = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int t = wc[w * E + e];
            wc[w * E + e] = static_cast<uint16_t>(c);
            c += t;
        }
        cnts[e] = c;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int m_off = 0;
        int it_off = 0;
        for (int i = 0; i < E; ++i) {
            firsts[i] = m_off;
            tile_offs[i] = it_off;
            m_off += cnts[i];
            it_off += (cnts[i] + tile - 1) / tile;
        }
        *item_count = it_off;
    }
    __syncthreads();

    if (threadIdx.x < E && cnts[threadIdx.x] > 0) {
        const int e = threadIdx.x;
        int it = tile_offs[e];
        for (int off = 0; off < cnts[e]; off += tile) {
            items[3 * it + 0] = e;
            items[3 * it + 1] = firsts[e] + off;
            items[3 * it + 2] = min(tile, cnts[e] - off);
            ++it;
        }
    }

    // Pass 2: scatter members in exact ascending pair order per expert
    for (int i0 = lo; i0 < hi; i0 += 32) {
        const int i = i0 + lane;
        const int pe = (i < hi) ? __ldg(pick + i) : -1;
        const unsigned m = __match_any_sync(0xffffffffu, pe);
        if (pe >= 0 && pe < E) {
            const int rank = wc[warp * E + pe] + __popc(m & below);
            members[firsts[pe] + rank] = i;
        }
        __syncwarp();
        if (pe >= 0 && pe < E && (m & below) == 0) {
            wc[warp * E + pe] += static_cast<uint16_t>(__popc(m));
        }
        __syncwarp();
    }
}

// Table decode of weight fragments (used by the prefill and the m16 MoE kernels). The 8 positive products
// bf16(__fmul_rn(v, sc)) of a group are built once per group; each bf16 pair is then 3 byte permutes plus a sign
// flip. RN rounding and IEEE multiplication are sign-symmetric, so for finite scales the pairs are bit-identical to
// pack_bf16_pair(__fmul_rn(decode(q0), sc), __fmul_rn(decode(q1), sc)). A non-finite scale (E4M3 byte 0x7F / 0xFF
// or a non-finite outer scale) gives NaN fragments on both paths, but the NaN sign bit can differ.
__device__ __forceinline__ uint32_t bf162_bits(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

struct Lut8 {
    uint32_t lo0, lo1, hi0, hi1;  // low / high bytes of table entries 0..3 and 4..7
    // pair = entries sel&7 (low half) and (sel>>4)&7 (high half) of the table
    __device__ __forceinline__ uint32_t pair(uint32_t sel) const {
        const uint32_t lb = __byte_perm(lo0, lo1, sel);
        const uint32_t hb = __byte_perm(hi0, hi1, sel);
        return __byte_perm(lb, hb, 0x5140);
    }
};

// NF3 entries q=0..7: -1, -m2, -m1, -m0, m0, m1, m2, 1 (times sc), as nf3_decode_reg.
__device__ __forceinline__ Lut8 nf3_lut(float sc) {
    const uint32_t p45 = bf162_bits(__fmul_rn(0.1128678f, sc), __fmul_rn(0.3489056f, sc));
    const uint32_t p67 = bf162_bits(__fmul_rn(0.6197732f, sc), __fmul_rn(1.0000000f, sc));
    Lut8 L;
    L.lo1 = __byte_perm(p45, p67, 0x6420);
    L.hi1 = __byte_perm(p45, p67, 0x7531);
    L.lo0 = __byte_perm(L.lo1, 0u, 0x0123);
    L.hi0 = __byte_perm(L.hi1, 0u, 0x0123) ^ 0x80808080u;
    return L;
}
// selector for the NF3 pair whose low 2-bit codes are xx bits 0..3 and whose bit-2 codes are hh bits 0..1
__device__ __forceinline__ uint32_t nf3_sel(uint32_t xx, uint32_t hh) {
    return (xx & 3u) | ((xx & 0xcu) << 2) | ((hh & 1u) << 2) | ((hh & 2u) << 5);
}

// E2M1 entries n=0..7 (positive half) times sc, as e2m1_dev; bit 3 of each nibble is the sign.
__device__ __forceinline__ Lut8 e2m1_lut(float sc) {
    const uint32_t p01 = bf162_bits(__fmul_rn(0.0f, sc), __fmul_rn(0.5f, sc));
    const uint32_t p23 = bf162_bits(__fmul_rn(1.0f, sc), __fmul_rn(1.5f, sc));
    const uint32_t p45 = bf162_bits(__fmul_rn(2.0f, sc), __fmul_rn(3.0f, sc));
    const uint32_t p67 = bf162_bits(__fmul_rn(4.0f, sc), __fmul_rn(6.0f, sc));
    Lut8 L;
    L.lo0 = __byte_perm(p01, p23, 0x6420);
    L.hi0 = __byte_perm(p01, p23, 0x7531);
    L.lo1 = __byte_perm(p45, p67, 0x6420);
    L.hi1 = __byte_perm(p45, p67, 0x7531);
    return L;
}
__device__ __forceinline__ uint32_t e2m1_pair(const Lut8& L, uint32_t p) {
    const uint32_t sel = p & 0x77u;
    const uint32_t lb = __byte_perm(L.lo0, L.lo1, sel);
    const uint32_t hb = __byte_perm(L.hi0, L.hi1, sel) ^ (((p & 0x08u) << 4) | ((p & 0x80u) << 8));
    return __byte_perm(lb, hb, 0x5140);
}
// Two E2M1 pairs from one pair of table lookups: pb = code byte of b0 | code byte of b1 << 8 (nibbles n0..n3).
// Byte j of lb / hb is the low / high byte of table entry n_j & 7 and bit 3 of n_j goes to bit 7 of byte j of hb,
// so b0 = e2m1_pair(L, pb & 0xff) and b1 = e2m1_pair(L, pb >> 8 & 0xff). Bits 16..31 of pb are ignored.
__device__ __forceinline__ void e2m1_pair2(const Lut8& L, uint32_t pb, uint32_t& b0, uint32_t& b1) {
    const uint32_t sel = pb & 0x7777u;
    const uint32_t lb = __byte_perm(L.lo0, L.lo1, sel);
    const uint32_t y = __byte_perm(pb, 0u, 0x1100);   // code bytes 0, 0, 1, 1
    const uint32_t hb = __byte_perm(L.hi0, L.hi1, sel) ^ (((y << 4) & 0x00800080u) | (y & 0x80008000u));
    b0 = __byte_perm(lb, hb, 0x5140);
    b1 = __byte_perm(lb, hb, 0x7362);
}
// Two NF3 pairs from one pair of table lookups: b0 = L.pair(nf3_sel(lo, hh)), b1 = L.pair(nf3_sel(lo >> 16, hh >> 8)).
__device__ __forceinline__ void nf3_pair2(const Lut8& L, uint32_t lo, uint32_t hh, uint32_t& b0, uint32_t& b1) {
    const uint32_t u = (lo & 0x00030003u) | ((lo & 0x000c000cu) << 2);
    const uint32_t sel = (u & 0x33u) | ((u >> 8) & 0x3300u) | ((hh & 0x0101u) << 2) | ((hh & 0x0202u) << 5);
    const uint32_t lb = __byte_perm(L.lo0, L.lo1, sel);
    const uint32_t hb = __byte_perm(L.hi0, L.hi1, sel);
    b0 = __byte_perm(lb, hb, 0x5140);
    b1 = __byte_perm(lb, hb, 0x7362);
}

__device__ __forceinline__ void tc_store_w13_swiglu_epilogue_64(
    const float (&acc)[4][2][4], const int32_t* __restrict__ sm_pair, int cnt,
    __nv_bfloat16* __restrict__ act_out, int n_warp_base, int M,
    float gate_cap, float up_cap, int g, int t) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int i0 = mt * 16 + g;
        const int i1 = i0 + 8;
        if (i0 >= cnt && i1 >= cnt) continue;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int m = (n_warp_base + nt * 8) / 2 + t;
            if (m >= M) continue;
            if (i0 < cnt) {
                const float g_bf = bf_round(acc[mt][nt][0]);
                const float u_bf = bf_round(acc[mt][nt][1]);
                const float gv = gate_cap * tanhf(g_bf / gate_cap);
                const float uv = up_cap * tanhf(u_bf / up_cap);
                const float sig = 1.0f / (1.0f + expf(-g_bf));
                act_out[static_cast<size_t>(sm_pair[i0]) * M + m] = to_bf(gv * sig * uv);
            }
            if (i1 < cnt) {
                const float g_bf = bf_round(acc[mt][nt][2]);
                const float u_bf = bf_round(acc[mt][nt][3]);
                const float gv = gate_cap * tanhf(g_bf / gate_cap);
                const float uv = up_cap * tanhf(u_bf / up_cap);
                const float sig = 1.0f / (1.0f + expf(-g_bf));
                act_out[static_cast<size_t>(sm_pair[i1]) * M + m] = to_bf(gv * sig * uv);
            }
        }
    }
}

__device__ __forceinline__ void tc_store_w2_epilogue_64(
    const float (&acc)[4][2][4], const int32_t* __restrict__ sm_pair, int cnt,
    __nv_bfloat16* __restrict__ scratch_w2, int n_warp_base, int N, int g, int t) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int i0 = mt * 16 + g;
        const int i1 = i0 + 8;
        if (i0 >= cnt && i1 >= cnt) continue;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = n_warp_base + nt * 8 + 2 * t;
            if (c0 + 1 < N) {
                if (i0 < cnt) {
                    *reinterpret_cast<__nv_bfloat162*>(scratch_w2 + static_cast<size_t>(sm_pair[i0]) * N + c0) =
                        __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
                }
                if (i1 < cnt) {
                    *reinterpret_cast<__nv_bfloat162*>(scratch_w2 + static_cast<size_t>(sm_pair[i1]) * N + c0) =
                        __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
                }
            }
        }
    }
}

// Epilogues of the transposed remainder tile of the MoE prefill kernels (see moe_*_prefill_kernel, TR): the
// 16 output columns of the warp are the m16 side and the last 1..8 rows of the item the n8 side, so lane (g, t)
// holds acc[0], acc[1] = column n_warp_base + g of rows row0 + 2t, row0 + 2t + 1 and acc[2], acc[3] = column
// n_warp_base + 8 + g of the same rows. Same per-element math and stores as the 64-row epilogues.
__device__ __forceinline__ void tc_store_w13_swiglu_epilogue_t8(
    const float (&acc)[4], const int32_t* __restrict__ sm_pair, int cnt, int row0,
    __nv_bfloat16* __restrict__ act_out, int n_warp_base, int M,
    float gate_cap, float up_cap, int g, int t) {
    // gate = even column, up = the next column: held by the lane with g + 1
    float up[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) up[e] = __shfl_xor_sync(0xffffffffu, acc[e], 4);
    if (g & 1) return;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int m = (n_warp_base + h * 8 + g) / 2;
        if (m >= M) continue;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int i = row0 + 2 * t + e;
            if (i >= cnt) continue;
            const float g_bf = bf_round(acc[2 * h + e]);
            const float u_bf = bf_round(up[2 * h + e]);
            const float gv = gate_cap * tanhf(g_bf / gate_cap);
            const float uv = up_cap * tanhf(u_bf / up_cap);
            const float sig = 1.0f / (1.0f + expf(-g_bf));
            act_out[static_cast<size_t>(sm_pair[i]) * M + m] = to_bf(gv * sig * uv);
        }
    }
}

__device__ __forceinline__ void tc_store_w2_epilogue_t8(
    const float (&acc)[4], const int32_t* __restrict__ sm_pair, int cnt, int row0,
    __nv_bfloat16* __restrict__ scratch_w2, int n_warp_base, int N, int g, int t) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int c = n_warp_base + h * 8 + g;
        if ((c | 1) >= N) continue;  // the 64-row epilogue stores column pairs (even, odd) only when both exist
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int i = row0 + 2 * t + e;
            if (i >= cnt) continue;
            scratch_w2[static_cast<size_t>(sm_pair[i]) * N + c] = __float2bfloat16_rn(acc[2 * h + e]);
        }
    }
}

__device__ __forceinline__ void stage_nvfp4_64x128(
    int tid,  // thread index inside the 128-thread column group (tid in the 128-thread kernels)
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    int e, int n_blk_base, int N, int k_base, int K, int k_steps,
    uint8_t (&sw_codes)[64][80], uint8_t (&sw_sc)[64][8]) {
    const size_t code_stride = static_cast<size_t>(K >> 1);
    const size_t num_g16 = static_cast<size_t>(K >> 4);
    const size_t g16_base = static_cast<size_t>(k_base >> 4);
    const size_t e_base = static_cast<size_t>(e) * N;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int lr = idx >> 2;
        const int c16 = idx & 3;
        uint4 cv = make_uint4(0u, 0u, 0u, 0u);
        if (n_blk_base + lr < N && c16 < k_steps) {
            const size_t er = e_base + static_cast<size_t>(n_blk_base + lr);
            cv = __ldg(reinterpret_cast<const uint4*>(codes + er * code_stride + (g16_base + static_cast<size_t>(c16) * 2) * 8));
        }
        *reinterpret_cast<uint4*>(&sw_codes[lr][c16 * 16]) = cv;
    }
    if (tid < 64) {
        const int lr = tid;
        if (n_blk_base + lr < N) {
            const size_t er = e_base + static_cast<size_t>(n_blk_base + lr);
            const uint8_t* sp = scales + er * num_g16 + g16_base;
            if (k_steps == 4 && ((num_g16 & 7u) == 0u)) {
                *reinterpret_cast<uint2*>(&sw_sc[lr][0]) = __ldg(reinterpret_cast<const uint2*>(sp));
            } else {
                for (int s = 0; s < k_steps * 2; ++s) sw_sc[lr][s] = __ldg(sp + s);
            }
        } else {
            *reinterpret_cast<uint2*>(&sw_sc[lr][0]) = make_uint2(0u, 0u);
        }
    }
}

__device__ __forceinline__ void decode_nvfp4_smem_frags(
    const uint8_t (&sw_codes)[64][80], const uint8_t (&sw_sc)[64][8],
    int lr, int gg, float outer, int t,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi, bool lut = false) {
    const float sc0 = __fmul_rn(e4m3_dev(sw_sc[lr][2 * gg]), outer);
    const float sc1 = __fmul_rn(e4m3_dev(sw_sc[lr][2 * gg + 1]), outer);
    const uint8_t* c0p = &sw_codes[lr][gg * 16];
    const uint8_t* c1p = c0p + 8;
    const uint32_t p0 = c0p[t];
    const uint32_t p1 = c0p[t + 4];
    const uint32_t p2 = c1p[t];
    const uint32_t p3 = c1p[t + 4];
    if (lut) {
        const Lut8 L0 = e2m1_lut(sc0), L1 = e2m1_lut(sc1);
        b0_lo = e2m1_pair(L0, p0);
        b1_lo = e2m1_pair(L0, p1);
        b0_hi = e2m1_pair(L1, p2);
        b1_hi = e2m1_pair(L1, p3);
        return;
    }
    b0_lo = pack_bf16_pair(__fmul_rn(e2m1_dev(p0 & 15u), sc0), __fmul_rn(e2m1_dev(p0 >> 4), sc0));
    b1_lo = pack_bf16_pair(__fmul_rn(e2m1_dev(p1 & 15u), sc0), __fmul_rn(e2m1_dev(p1 >> 4), sc0));
    b0_hi = pack_bf16_pair(__fmul_rn(e2m1_dev(p2 & 15u), sc1), __fmul_rn(e2m1_dev(p2 >> 4), sc1));
    b1_hi = pack_bf16_pair(__fmul_rn(e2m1_dev(p3 & 15u), sc1), __fmul_rn(e2m1_dev(p3 >> 4), sc1));
}

// LUT = table decode of the weight fragments (bit-identical, see Lut8); false is the reference decode.
template <bool LUT, bool TR>
__global__ void __launch_bounds__(128) moe_nvfp4_w13_swiglu_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ amax,
    const float* __restrict__ outer_den,
    __nv_bfloat16* __restrict__ act_out,
    int top_k, int M, int K, float gate_cap, float up_cap) {
    __shared__ __align__(16) uint16_t sx[64][40];
    __shared__ __align__(16) uint8_t sw_codes[64][80];
    __shared__ __align__(16) uint8_t sw_sc[64][8];
    __shared__ int32_t sm_pair[64];
    __shared__ int32_t sm_row[64];

    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;

    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int N2 = 2 * M;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (n_blk_base >= N2) return;
    const int n_warp_base = n_blk_base + warp * 16;

    if (threadIdx.x < cnt) {
        const int pair = __ldg(members + first + threadIdx.x);
        sm_pair[threadIdx.x] = pair;
        sm_row[threadIdx.x] = pair / top_k;
    }
    __syncthreads();

    const float outer = __fdiv_rn(bf_round(__ldg(amax + e)), bf_round(__ldg(outer_den)));
    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    // TR: the last 1..8 rows of the item run as one transposed tile (the 16 columns of the warp as m16, the rows
    // as n8) instead of a 16-row tile that is at least half padding: half the mma work for those rows.
    const int row_t = cnt & ~15;
    const bool tr = TR && (cnt & 15) != 0 && (cnt & 15) <= 8;
    const int cnt_m16 = tr ? row_t : cnt;  // rows that run as 16-row tiles
    float acc_t[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_base = 0; k_base < K; k_base += 128) {
        const int k_steps = min(4, (K - k_base) >> 5);
        stage_nvfp4_64x128(static_cast<int>(threadIdx.x), codes, scales, e, n_blk_base, N2, k_base, K, k_steps, sw_codes, sw_sc);

        for (int gg = 0; gg < k_steps; ++gg) {
            tc_load_x_indexed_64x32(x, sm_row, cnt, k_base + gg * 32, K, sx);
            __syncthreads();

            uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lr = warp * 16 + nt * 8 + g;
                decode_nvfp4_smem_frags(sw_codes, sw_sc, lr, gg, outer, t,
                                        b_lo[nt][0], b_lo[nt][1], b_hi[nt][0], b_hi[nt][1], LUT);
            }

#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 16 >= cnt_m16) break;
                uint32_t a_lo[4], a_hi[4];
                tc_load_a_frags_64(sx, mt, g, t, a_lo, a_hi);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_bf16_m16n8k16(acc[mt][nt], a_lo[0], a_lo[1], a_lo[2], a_lo[3], b_lo[nt][0], b_lo[nt][1]);
                    mma_bf16_m16n8k16(acc[mt][nt], a_hi[0], a_hi[1], a_hi[2], a_hi[3], b_hi[nt][0], b_hi[nt][1]);
                }
            }
            if (tr) {
                // A = the weight fragments of the 16 columns (the two n8 fragment sets are rows g and g + 8 of the
                // m16 fragment), B = x rows row_t + g. Each element sums the same products in the same k order.
                const uint16_t* xr = &sx[row_t + g][2 * t];
                mma_bf16_m16n8k16(acc_t, b_lo[0][0], b_lo[1][0], b_lo[0][1], b_lo[1][1],
                                  *reinterpret_cast<const uint32_t*>(xr), *reinterpret_cast<const uint32_t*>(xr + 8));
                mma_bf16_m16n8k16(acc_t, b_hi[0][0], b_hi[1][0], b_hi[0][1], b_hi[1][1],
                                  *reinterpret_cast<const uint32_t*>(xr + 16), *reinterpret_cast<const uint32_t*>(xr + 24));
            }
            __syncthreads();
        }
    }

    tc_store_w13_swiglu_epilogue_64(acc, sm_pair, cnt_m16, act_out, n_warp_base, M, gate_cap, up_cap, g, t);
    if (tr) tc_store_w13_swiglu_epilogue_t8(acc_t, sm_pair, cnt, row_t, act_out, n_warp_base, M, gate_cap, up_cap, g, t);
}

// LUT = table decode of the weight fragments (bit-identical, see Lut8); false is the reference decode.
template <bool LUT, bool TR>
__global__ void __launch_bounds__(128) moe_nvfp4_w2_prefill_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ amax,
    const float* __restrict__ outer_den,
    __nv_bfloat16* __restrict__ scratch_w2,
    int N, int K) {
    __shared__ __align__(16) uint16_t sx[64][40];
    __shared__ __align__(16) uint8_t sw_codes[64][80];
    __shared__ __align__(16) uint8_t sw_sc[64][8];
    __shared__ int32_t sm_pair[64];

    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;

    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (n_blk_base >= N) return;
    const int n_warp_base = n_blk_base + warp * 16;

    if (threadIdx.x < cnt) sm_pair[threadIdx.x] = __ldg(members + first + threadIdx.x);
    __syncthreads();

    const float outer = __fdiv_rn(bf_round(__ldg(amax + e)), bf_round(__ldg(outer_den)));
    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    // TR: the last 1..8 rows of the item run as one transposed tile (the 16 columns of the warp as m16, the rows
    // as n8) instead of a 16-row tile that is at least half padding: half the mma work for those rows.
    const int row_t = cnt & ~15;
    const bool tr = TR && (cnt & 15) != 0 && (cnt & 15) <= 8;
    const int cnt_m16 = tr ? row_t : cnt;  // rows that run as 16-row tiles
    float acc_t[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_base = 0; k_base < K; k_base += 128) {
        const int k_steps = min(4, (K - k_base) >> 5);
        stage_nvfp4_64x128(static_cast<int>(threadIdx.x), codes, scales, e, n_blk_base, N, k_base, K, k_steps, sw_codes, sw_sc);

        for (int gg = 0; gg < k_steps; ++gg) {
            tc_load_x_indexed_64x32(act, sm_pair, cnt, k_base + gg * 32, K, sx);
            __syncthreads();

            uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lr = warp * 16 + nt * 8 + g;
                decode_nvfp4_smem_frags(sw_codes, sw_sc, lr, gg, outer, t,
                                        b_lo[nt][0], b_lo[nt][1], b_hi[nt][0], b_hi[nt][1], LUT);
            }

#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 16 >= cnt_m16) break;
                uint32_t a_lo[4], a_hi[4];
                tc_load_a_frags_64(sx, mt, g, t, a_lo, a_hi);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_bf16_m16n8k16(acc[mt][nt], a_lo[0], a_lo[1], a_lo[2], a_lo[3], b_lo[nt][0], b_lo[nt][1]);
                    mma_bf16_m16n8k16(acc[mt][nt], a_hi[0], a_hi[1], a_hi[2], a_hi[3], b_hi[nt][0], b_hi[nt][1]);
                }
            }
            if (tr) {
                // A = the weight fragments of the 16 columns (the two n8 fragment sets are rows g and g + 8 of the
                // m16 fragment), B = x rows row_t + g. Each element sums the same products in the same k order.
                const uint16_t* xr = &sx[row_t + g][2 * t];
                mma_bf16_m16n8k16(acc_t, b_lo[0][0], b_lo[1][0], b_lo[0][1], b_lo[1][1],
                                  *reinterpret_cast<const uint32_t*>(xr), *reinterpret_cast<const uint32_t*>(xr + 8));
                mma_bf16_m16n8k16(acc_t, b_hi[0][0], b_hi[1][0], b_hi[0][1], b_hi[1][1],
                                  *reinterpret_cast<const uint32_t*>(xr + 16), *reinterpret_cast<const uint32_t*>(xr + 24));
            }
            __syncthreads();
        }
    }

    tc_store_w2_epilogue_64(acc, sm_pair, cnt_m16, scratch_w2, n_warp_base, N, g, t);
    if (tr) tc_store_w2_epilogue_t8(acc_t, sm_pair, cnt, row_t, scratch_w2, n_warp_base, N, g, t);
}

// =============================================================================
// Native Blackwell sm_120a NVFP4 Block-Scaled Tensor Core Path (m16n8k64)
// Uses hardware mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X
// with UE4M3 group-16 scales (exact match to Inkling-2 NVFP4 weight layout!).
// Runtime-dispatched for CC >= 12.0; fallback controlled via INK4060_DISABLE_SM120_FP4=1.
// =============================================================================
static bool use_sm120_nvfp4_mma() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    const char* disable_env = std::getenv("INK4060_DISABLE_SM120_FP4");
    if (disable_env && std::strcmp(disable_env, "1") == 0) {
        cached.store(0, std::memory_order_relaxed);
        return false;
    }
    int dev = 0;
    int major = 0;
    bool ok = false;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
        ok = (major >= 12);
    }
    cached.store(ok ? 1 : 0, std::memory_order_relaxed);
    return ok;
}

__device__ __forceinline__ uint32_t cvt_f32x8_to_e2m1x8_sm120(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7) {
    uint32_t res = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(res)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
#endif
    return res;
}

__device__ __forceinline__ uint8_t cvt_f32_to_ue4m3_sm120(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint16_t packed = 0;
    const float clamped = fminf(fmaxf(v, 0.0f), 448.0f);
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n"
                 : "=h"(packed)
                 : "f"(0.0f), "f"(clamped));
    return static_cast<uint8_t>(packed & 0x7Fu);
#else
    (void)v;
    return 0;
#endif
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64_sm120(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
          "r"(sfb), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Quantize a [64 x 64] BF16 activation slice on the fly into NVFP4 codes [64][32] + UE4M3 scales [64][4]
__device__ __forceinline__ void stage_x_quant_nvfp4_64x64_sm120(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ row_idx,
    int cnt, int k_off, int K,
    uint8_t (&sa_codes)[64][32], uint8_t (&sa_sc)[64][4]) {
    // 128 threads x 2 passes = 256 groups of 16 elements (64 rows x 4 groups/row)
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int gidx = threadIdx.x + pass * 128;
        const int r = gidx >> 2;
        const int grp = gidx & 3;
        const int col0 = k_off + grp * 16;
        if (r < cnt && col0 + 16 <= K) {
            const __nv_bfloat16* xp = x + static_cast<size_t>(row_idx[r]) * K + col0;
            const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(xp));
            const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
            float vals[16];
            const uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float f0 = bf_u16(static_cast<uint16_t>(ws[i] & 0xFFFFu));
                const float f1 = bf_u16(static_cast<uint16_t>(ws[i] >> 16));
                vals[2 * i + 0] = f0;
                vals[2 * i + 1] = f1;
                amax = fmaxf(amax, fmaxf(fabsf(f0), fabsf(f1)));
            }
            const uint8_t sc_u8 = (amax > 0.0f) ? cvt_f32_to_ue4m3_sm120(amax * (1.0f / 6.0f)) : 0u;
            const float sc_q = e4m3_dev(sc_u8);
            const float inv_sc = (sc_q > 0.0f) ? __frcp_rn(sc_q) : 0.0f;
            const uint32_t c0 = cvt_f32x8_to_e2m1x8_sm120(
                vals[0] * inv_sc, vals[1] * inv_sc, vals[2] * inv_sc, vals[3] * inv_sc,
                vals[4] * inv_sc, vals[5] * inv_sc, vals[6] * inv_sc, vals[7] * inv_sc);
            const uint32_t c1 = cvt_f32x8_to_e2m1x8_sm120(
                vals[8] * inv_sc, vals[9] * inv_sc, vals[10] * inv_sc, vals[11] * inv_sc,
                vals[12] * inv_sc, vals[13] * inv_sc, vals[14] * inv_sc, vals[15] * inv_sc);
            *reinterpret_cast<uint32_t*>(&sa_codes[r][grp * 8 + 0]) = c0;
            *reinterpret_cast<uint32_t*>(&sa_codes[r][grp * 8 + 4]) = c1;
            sa_sc[r][grp] = sc_u8;
        } else {
            *reinterpret_cast<uint32_t*>(&sa_codes[r][grp * 8 + 0]) = 0u;
            *reinterpret_cast<uint32_t*>(&sa_codes[r][grp * 8 + 4]) = 0u;
            sa_sc[r][grp] = 0u;
        }
    }
}

__global__ void __launch_bounds__(128) moe_nvfp4_w13_swiglu_prefill_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ amax,
    const float* __restrict__ outer_den,
    __nv_bfloat16* __restrict__ act_out,
    int top_k, int M, int K, float gate_cap, float up_cap) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __shared__ __align__(16) uint8_t sa_codes[64][32];
    __shared__ __align__(16) uint8_t sa_sc[64][4];
    __shared__ __align__(16) uint8_t sw_codes[64][80];
    __shared__ __align__(16) uint8_t sw_sc[64][8];
    __shared__ int32_t sm_pair[64];
    __shared__ int32_t sm_row[64];

    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;

    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int N2 = 2 * M;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (n_blk_base >= N2) return;
    const int n_warp_base = n_blk_base + warp * 16;

    if (threadIdx.x < cnt) {
        const int pair = __ldg(members + first + threadIdx.x);
        sm_pair[threadIdx.x] = pair;
        sm_row[threadIdx.x] = pair / top_k;
    }
    __syncthreads();

    const float outer = __fdiv_rn(bf_round(__ldg(amax + e)), bf_round(__ldg(outer_den)));
    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 128) {
        const int k_steps = min(4, (K - k_base) >> 5);
        stage_nvfp4_64x128(static_cast<int>(threadIdx.x), codes, scales, e, n_blk_base, N2, k_base, K, k_steps, sw_codes, sw_sc);
        const int k_halves = (k_steps + 1) >> 1;

        for (int kh = 0; kh < k_halves; ++kh) {
            stage_x_quant_nvfp4_64x64_sm120(x, sm_row, cnt, k_base + kh * 64, K, sa_codes, sa_sc);
            __syncthreads();

            uint32_t b0[2], b1[2], sfb[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lr = warp * 16 + nt * 8 + g;
                b0[nt] = *reinterpret_cast<const uint32_t*>(&sw_codes[lr][kh * 32 + t * 4]);
                b1[nt] = *reinterpret_cast<const uint32_t*>(&sw_codes[lr][kh * 32 + 16 + t * 4]);
                sfb[nt] = *reinterpret_cast<const uint32_t*>(&sw_sc[lr][kh * 4]);
            }

#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 16 >= cnt) break;
                const int r0 = mt * 16 + g;
                const int r1 = r0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sa_codes[r0][t * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sa_codes[r1][t * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sa_codes[r0][16 + t * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sa_codes[r1][16 + t * 4]);
                const int rs = mt * 16 + g + ((t & 1) ? 8 : 0);
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&sa_sc[rs][0]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_nvfp4_m16n8k64_sm120(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa, sfb[nt]);
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = __fmul_rn(acc[mt][nt][i], outer);

    tc_store_w13_swiglu_epilogue_64(acc, sm_pair, cnt, act_out, n_warp_base, M, gate_cap, up_cap, g, t);
#else
    (void)x; (void)items; (void)item_count; (void)members; (void)codes; (void)scales;
    (void)amax; (void)outer_den; (void)act_out; (void)top_k; (void)M; (void)K; (void)gate_cap; (void)up_cap;
#endif
}

__global__ void __launch_bounds__(128) moe_nvfp4_w2_prefill_sm120_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ amax,
    const float* __restrict__ outer_den,
    __nv_bfloat16* __restrict__ scratch_w2,
    int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __shared__ __align__(16) uint8_t sa_codes[64][32];
    __shared__ __align__(16) uint8_t sa_sc[64][4];
    __shared__ __align__(16) uint8_t sw_codes[64][80];
    __shared__ __align__(16) uint8_t sw_sc[64][8];
    __shared__ int32_t sm_pair[64];

    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;

    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (n_blk_base >= N) return;
    const int n_warp_base = n_blk_base + warp * 16;

    if (threadIdx.x < cnt) sm_pair[threadIdx.x] = __ldg(members + first + threadIdx.x);
    __syncthreads();

    const float outer = __fdiv_rn(bf_round(__ldg(amax + e)), bf_round(__ldg(outer_den)));
    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 128) {
        const int k_steps = min(4, (K - k_base) >> 5);
        stage_nvfp4_64x128(static_cast<int>(threadIdx.x), codes, scales, e, n_blk_base, N, k_base, K, k_steps, sw_codes, sw_sc);
        const int k_halves = (k_steps + 1) >> 1;

        for (int kh = 0; kh < k_halves; ++kh) {
            stage_x_quant_nvfp4_64x64_sm120(act, sm_pair, cnt, k_base + kh * 64, K, sa_codes, sa_sc);
            __syncthreads();

            uint32_t b0[2], b1[2], sfb[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lr = warp * 16 + nt * 8 + g;
                b0[nt] = *reinterpret_cast<const uint32_t*>(&sw_codes[lr][kh * 32 + t * 4]);
                b1[nt] = *reinterpret_cast<const uint32_t*>(&sw_codes[lr][kh * 32 + 16 + t * 4]);
                sfb[nt] = *reinterpret_cast<const uint32_t*>(&sw_sc[lr][kh * 4]);
            }

#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 16 >= cnt) break;
                const int r0 = mt * 16 + g;
                const int r1 = r0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sa_codes[r0][t * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sa_codes[r1][t * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sa_codes[r0][16 + t * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sa_codes[r1][16 + t * 4]);
                const int rs = mt * 16 + g + ((t & 1) ? 8 : 0);
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&sa_sc[rs][0]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_nvfp4_m16n8k64_sm120(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa, sfb[nt]);
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = __fmul_rn(acc[mt][nt][i], outer);

    tc_store_w2_epilogue_64(acc, sm_pair, cnt, scratch_w2, n_warp_base, N, g, t);
#else
    (void)act; (void)items; (void)item_count; (void)members; (void)codes; (void)scales;
    (void)amax; (void)outer_den; (void)scratch_w2; (void)N; (void)K;
#endif
}

__device__ __forceinline__ void stage_nf3_64x128(
    int tid,  // thread index inside the 128-thread column group (tid in the 128-thread kernels)
    const uint32_t* __restrict__ lo2, const uint32_t* __restrict__ hi1, const uint8_t* __restrict__ scales,
    int e, int n_blk_base, int N, int k_base, int K, int k_steps,
    uint32_t (&sw_lo2)[64][12], uint32_t (&sw_hi1)[64][4], uint8_t (&sw_sc)[64][4]) {
    const size_t gpr = static_cast<size_t>(K >> 5);
    const size_t g_base = static_cast<size_t>(k_base >> 5);
    const size_t e_base = static_cast<size_t>(e) * N;
    {
        const int lr = tid >> 1;
        const int c16 = tid & 1;  // 0 or 1 -> 2 groups (4 u32 = 16 B) each
        uint4 lv = make_uint4(0u, 0u, 0u, 0u);
        if (n_blk_base + lr < N && c16 * 2 < k_steps) {
            const size_t er = e_base + static_cast<size_t>(n_blk_base + lr);
            const uint32_t* lp = lo2 + (er * gpr + g_base + static_cast<size_t>(c16) * 2) * 2;
            if (c16 * 2 + 1 < k_steps && ((gpr & 1u) == 0u)) {
                lv = __ldg(reinterpret_cast<const uint4*>(lp));
            } else {
                const uint2 l0 = __ldg(reinterpret_cast<const uint2*>(lp));
                const uint2 l1 = (c16 * 2 + 1 < k_steps) ? __ldg(reinterpret_cast<const uint2*>(lp + 2)) : make_uint2(0u, 0u);
                lv = make_uint4(l0.x, l0.y, l1.x, l1.y);
            }
        }
        *reinterpret_cast<uint4*>(&sw_lo2[lr][c16 * 4]) = lv;
    }
    if (tid < 64) {
        const int lr = tid;
        uint4 hv = make_uint4(0u, 0u, 0u, 0u);
        if (n_blk_base + lr < N) {
            const size_t er = e_base + static_cast<size_t>(n_blk_base + lr);
            const uint32_t* hp = hi1 + er * gpr + g_base;
            if (k_steps == 4 && ((gpr & 3u) == 0u)) {
                hv = __ldg(reinterpret_cast<const uint4*>(hp));
            } else {
                uint32_t tmp[4] = {0u, 0u, 0u, 0u};
                for (int s = 0; s < k_steps; ++s) tmp[s] = __ldg(hp + s);
                hv = make_uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
            }
        }
        *reinterpret_cast<uint4*>(&sw_hi1[lr][0]) = hv;
    } else {
        const int lr = tid - 64;
        if (n_blk_base + lr < N) {
            const size_t er = e_base + static_cast<size_t>(n_blk_base + lr);
            const uint8_t* sp = scales + er * gpr + g_base;
            if (k_steps == 4 && ((gpr & 3u) == 0u)) {
                *reinterpret_cast<uint32_t*>(&sw_sc[lr][0]) = __ldg(reinterpret_cast<const uint32_t*>(sp));
            } else {
                for (int s = 0; s < k_steps; ++s) sw_sc[lr][s] = __ldg(sp + s);
            }
        } else {
            *reinterpret_cast<uint32_t*>(&sw_sc[lr][0]) = 0u;
        }
    }
}

__device__ __forceinline__ void decode_nf3_smem_frags(
    const uint32_t (&sw_lo2)[64][12], const uint32_t (&sw_hi1)[64][4], const uint8_t (&sw_sc)[64][4],
    int lr, int gg, float outer, int t,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi, bool lut = false) {
    const float sc = __fmul_rn(e4m3_dev(sw_sc[lr][gg]), outer);
    const uint32_t lo_x = sw_lo2[lr][2 * gg];
    const uint32_t lo_y = sw_lo2[lr][2 * gg + 1];
    const uint32_t hi = sw_hi1[lr][gg];
    if (lut) {
        const Lut8 L = nf3_lut(sc);
        const uint32_t xx = lo_x >> (4 * t), yy = lo_y >> (4 * t), hh = hi >> (2 * t);
        b0_lo = L.pair(nf3_sel(xx, hh));
        b1_lo = L.pair(nf3_sel(xx >> 16, hh >> 8));
        b0_hi = L.pair(nf3_sel(yy, hh >> 16));
        b1_hi = L.pair(nf3_sel(yy >> 16, hh >> 24));
        return;
    }
    auto dec_lo = [&](int i) -> float {
        const uint32_t q = ((lo_x >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
        return __fmul_rn(nf3_decode_reg(q), sc);
    };
    auto dec_hi = [&](int i) -> float {
        const uint32_t q = ((lo_y >> (2 * i)) & 3u) | (((hi >> (16 + i)) & 1u) << 2);
        return __fmul_rn(nf3_decode_reg(q), sc);
    };
    b0_lo = pack_bf16_pair(dec_lo(2 * t), dec_lo(2 * t + 1));
    b1_lo = pack_bf16_pair(dec_lo(2 * t + 8), dec_lo(2 * t + 9));
    b0_hi = pack_bf16_pair(dec_hi(2 * t), dec_hi(2 * t + 1));
    b1_hi = pack_bf16_pair(dec_hi(2 * t + 8), dec_hi(2 * t + 9));
}

// LUT = table decode of the weight fragments (bit-identical, see Lut8); false is the reference decode.
template <bool LUT, bool TR>
__global__ void __launch_bounds__(128) moe_nf3_w13_swiglu_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint32_t* __restrict__ lo2,
    const uint32_t* __restrict__ hi1,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ outer_arr,
    __nv_bfloat16* __restrict__ act_out,
    int top_k, int M, int K, float gate_cap, float up_cap) {
    __shared__ __align__(16) uint16_t sx[64][40];
    __shared__ __align__(16) uint32_t sw_lo2[64][12];
    __shared__ __align__(16) uint32_t sw_hi1[64][4];
    __shared__ __align__(16) uint8_t sw_sc[64][4];
    __shared__ int32_t sm_pair[64];
    __shared__ int32_t sm_row[64];

    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;

    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int N2 = 2 * M;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (n_blk_base >= N2) return;
    const int n_warp_base = n_blk_base + warp * 16;

    if (threadIdx.x < cnt) {
        const int pair = __ldg(members + first + threadIdx.x);
        sm_pair[threadIdx.x] = pair;
        sm_row[threadIdx.x] = pair / top_k;
    }
    __syncthreads();

    const float outer = __ldg(outer_arr + e);
    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    // TR: the last 1..8 rows of the item run as one transposed tile (the 16 columns of the warp as m16, the rows
    // as n8) instead of a 16-row tile that is at least half padding: half the mma work for those rows.
    const int row_t = cnt & ~15;
    const bool tr = TR && (cnt & 15) != 0 && (cnt & 15) <= 8;
    const int cnt_m16 = tr ? row_t : cnt;  // rows that run as 16-row tiles
    float acc_t[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_base = 0; k_base < K; k_base += 128) {
        const int k_steps = min(4, (K - k_base) >> 5);
        stage_nf3_64x128(static_cast<int>(threadIdx.x), lo2, hi1, scales, e, n_blk_base, N2, k_base, K, k_steps, sw_lo2, sw_hi1, sw_sc);

        for (int gg = 0; gg < k_steps; ++gg) {
            tc_load_x_indexed_64x32(x, sm_row, cnt, k_base + gg * 32, K, sx);
            __syncthreads();

            uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lr = warp * 16 + nt * 8 + g;
                decode_nf3_smem_frags(sw_lo2, sw_hi1, sw_sc, lr, gg, outer, t,
                                      b_lo[nt][0], b_lo[nt][1], b_hi[nt][0], b_hi[nt][1], LUT);
            }

#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 16 >= cnt_m16) break;
                uint32_t a_lo[4], a_hi[4];
                tc_load_a_frags_64(sx, mt, g, t, a_lo, a_hi);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_bf16_m16n8k16(acc[mt][nt], a_lo[0], a_lo[1], a_lo[2], a_lo[3], b_lo[nt][0], b_lo[nt][1]);
                    mma_bf16_m16n8k16(acc[mt][nt], a_hi[0], a_hi[1], a_hi[2], a_hi[3], b_hi[nt][0], b_hi[nt][1]);
                }
            }
            if (tr) {
                // A = the weight fragments of the 16 columns (the two n8 fragment sets are rows g and g + 8 of the
                // m16 fragment), B = x rows row_t + g. Each element sums the same products in the same k order.
                const uint16_t* xr = &sx[row_t + g][2 * t];
                mma_bf16_m16n8k16(acc_t, b_lo[0][0], b_lo[1][0], b_lo[0][1], b_lo[1][1],
                                  *reinterpret_cast<const uint32_t*>(xr), *reinterpret_cast<const uint32_t*>(xr + 8));
                mma_bf16_m16n8k16(acc_t, b_hi[0][0], b_hi[1][0], b_hi[0][1], b_hi[1][1],
                                  *reinterpret_cast<const uint32_t*>(xr + 16), *reinterpret_cast<const uint32_t*>(xr + 24));
            }
            __syncthreads();
        }
    }

    tc_store_w13_swiglu_epilogue_64(acc, sm_pair, cnt_m16, act_out, n_warp_base, M, gate_cap, up_cap, g, t);
    if (tr) tc_store_w13_swiglu_epilogue_t8(acc_t, sm_pair, cnt, row_t, act_out, n_warp_base, M, gate_cap, up_cap, g, t);
}

// LUT = table decode of the weight fragments (bit-identical, see Lut8); false is the reference decode.
template <bool LUT, bool TR>
__global__ void __launch_bounds__(128) moe_nf3_w2_prefill_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint32_t* __restrict__ lo2,
    const uint32_t* __restrict__ hi1,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ outer_arr,
    __nv_bfloat16* __restrict__ scratch_w2,
    int N, int K) {
    __shared__ __align__(16) uint16_t sx[64][40];
    __shared__ __align__(16) uint32_t sw_lo2[64][12];
    __shared__ __align__(16) uint32_t sw_hi1[64][4];
    __shared__ __align__(16) uint8_t sw_sc[64][4];
    __shared__ int32_t sm_pair[64];

    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;

    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (n_blk_base >= N) return;
    const int n_warp_base = n_blk_base + warp * 16;

    if (threadIdx.x < cnt) sm_pair[threadIdx.x] = __ldg(members + first + threadIdx.x);
    __syncthreads();

    const float outer = __ldg(outer_arr + e);
    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    // TR: the last 1..8 rows of the item run as one transposed tile (the 16 columns of the warp as m16, the rows
    // as n8) instead of a 16-row tile that is at least half padding: half the mma work for those rows.
    const int row_t = cnt & ~15;
    const bool tr = TR && (cnt & 15) != 0 && (cnt & 15) <= 8;
    const int cnt_m16 = tr ? row_t : cnt;  // rows that run as 16-row tiles
    float acc_t[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_base = 0; k_base < K; k_base += 128) {
        const int k_steps = min(4, (K - k_base) >> 5);
        stage_nf3_64x128(static_cast<int>(threadIdx.x), lo2, hi1, scales, e, n_blk_base, N, k_base, K, k_steps, sw_lo2, sw_hi1, sw_sc);

        for (int gg = 0; gg < k_steps; ++gg) {
            tc_load_x_indexed_64x32(act, sm_pair, cnt, k_base + gg * 32, K, sx);
            __syncthreads();

            uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lr = warp * 16 + nt * 8 + g;
                decode_nf3_smem_frags(sw_lo2, sw_hi1, sw_sc, lr, gg, outer, t,
                                      b_lo[nt][0], b_lo[nt][1], b_hi[nt][0], b_hi[nt][1], LUT);
            }

#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 16 >= cnt_m16) break;
                uint32_t a_lo[4], a_hi[4];
                tc_load_a_frags_64(sx, mt, g, t, a_lo, a_hi);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_bf16_m16n8k16(acc[mt][nt], a_lo[0], a_lo[1], a_lo[2], a_lo[3], b_lo[nt][0], b_lo[nt][1]);
                    mma_bf16_m16n8k16(acc[mt][nt], a_hi[0], a_hi[1], a_hi[2], a_hi[3], b_hi[nt][0], b_hi[nt][1]);
                }
            }
            if (tr) {
                // A = the weight fragments of the 16 columns (the two n8 fragment sets are rows g and g + 8 of the
                // m16 fragment), B = x rows row_t + g. Each element sums the same products in the same k order.
                const uint16_t* xr = &sx[row_t + g][2 * t];
                mma_bf16_m16n8k16(acc_t, b_lo[0][0], b_lo[1][0], b_lo[0][1], b_lo[1][1],
                                  *reinterpret_cast<const uint32_t*>(xr), *reinterpret_cast<const uint32_t*>(xr + 8));
                mma_bf16_m16n8k16(acc_t, b_hi[0][0], b_hi[1][0], b_hi[0][1], b_hi[1][1],
                                  *reinterpret_cast<const uint32_t*>(xr + 16), *reinterpret_cast<const uint32_t*>(xr + 24));
            }
            __syncthreads();
        }
    }

    tc_store_w2_epilogue_64(acc, sm_pair, cnt_m16, scratch_w2, n_warp_base, N, g, t);
    if (tr) tc_store_w2_epilogue_t8(acc_t, sm_pair, cnt, row_t, scratch_w2, n_warp_base, N, g, t);
}

// =============================================================================
// Wide MoE prefill kernel (sm_89 NVFP4 and NF3, W13 + SwiGLU and W2): same output bits as the kernels above.
// One block = 8 warps = two column groups of 64 output columns; each group is what one block of the 128-thread
// kernels computes (same weight stage, same fragments, same mma sequence per accumulator, same epilogue).
//  * The x tile (64 rows x 32 k) is loaded once for both groups: half of the tile loads per output column.
//  * The 256 scale-byte decode tables (Lut8 of fmul(e4m3(byte), outer)) of the expert are built once per block in
//    shared memory; a weight group then reads its table in place of building it (same function, same inputs).
//  * The A fragments come from 2 ldmatrix per 16-row tile and 32 k in place of 8 word loads (same words).
//  * __launch_bounds__(256, 4): 64 registers, so 4 blocks (32 warps) are resident on an SM.
// Row r of an item is in the same m16 tile row and each column in the same n8 tile as in the kernels above.
// =============================================================================
struct MoePfNvfp4 {
    struct W { const uint8_t* codes; const uint8_t* scales; const float* amax; const float* outer_den; };
    struct S { uint8_t codes[64][80]; uint8_t sc[64][8]; };
    __device__ static __forceinline__ float outer(const W& w, int e) {
        return __fdiv_rn(bf_round(__ldg(w.amax + e)), bf_round(__ldg(w.outer_den)));
    }
    __device__ static __forceinline__ void stage(int tid, const W& w, int e, int nb, int N, int kb, int K, int ks, S& s) {
        stage_nvfp4_64x128(tid, w.codes, w.scales, e, nb, N, kb, K, ks, s.codes, s.sc);
    }
    __device__ static __forceinline__ Lut8 lut(uint32_t byte, float outer) {
        return e2m1_lut(__fmul_rn(e4m3_dev(static_cast<uint8_t>(byte)), outer));
    }
    // as decode_nvfp4_smem_frags(lut = true), with the two tables read from tab
    __device__ static __forceinline__ void decode(const S& s, const Lut8* tab, int lr, int gg, int t,
                                                  uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
        const Lut8 L0 = tab[s.sc[lr][2 * gg]], L1 = tab[s.sc[lr][2 * gg + 1]];
        const uint8_t* c0p = &s.codes[lr][gg * 16];
        const uint8_t* c1p = c0p + 8;
        b0_lo = e2m1_pair(L0, c0p[t]);
        b1_lo = e2m1_pair(L0, c0p[t + 4]);
        b0_hi = e2m1_pair(L1, c1p[t]);
        b1_hi = e2m1_pair(L1, c1p[t + 4]);
    }
    // the same fragments with one 16-byte load of the codes, one 2-byte load of the scales and e2m1_pair2
    __device__ static __forceinline__ void decode4(const S& s, const Lut8* tab, int lr, int gg, int t,
                                                   uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
        const uint4 cv = *reinterpret_cast<const uint4*>(&s.codes[lr][gg * 16]);
        const uint32_t sc2 = *reinterpret_cast<const uint16_t*>(&s.sc[lr][2 * gg]);
        const uint32_t selt = static_cast<uint32_t>(t | ((t + 4) << 4));   // byte t of the first and of the second word
        e2m1_pair2(tab[sc2 & 0xffu], __byte_perm(cv.x, cv.y, selt), b0_lo, b1_lo);
        e2m1_pair2(tab[sc2 >> 8], __byte_perm(cv.z, cv.w, selt), b0_hi, b1_hi);
    }
};

struct MoePfNf3 {
    struct W { const uint32_t* lo2; const uint32_t* hi1; const uint8_t* scales; const float* outer; };
    struct S { uint32_t lo2[64][12]; uint32_t hi1[64][4]; uint8_t sc[64][4]; };
    __device__ static __forceinline__ float outer(const W& w, int e) { return __ldg(w.outer + e); }
    __device__ static __forceinline__ void stage(int tid, const W& w, int e, int nb, int N, int kb, int K, int ks, S& s) {
        stage_nf3_64x128(tid, w.lo2, w.hi1, w.scales, e, nb, N, kb, K, ks, s.lo2, s.hi1, s.sc);
    }
    __device__ static __forceinline__ Lut8 lut(uint32_t byte, float outer) {
        return nf3_lut(__fmul_rn(e4m3_dev(static_cast<uint8_t>(byte)), outer));
    }
    // as decode_nf3_smem_frags(lut = true), with the table read from tab
    __device__ static __forceinline__ void decode(const S& s, const Lut8* tab, int lr, int gg, int t,
                                                  uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
        const Lut8 L = tab[s.sc[lr][gg]];
        const uint32_t lo_x = s.lo2[lr][2 * gg], lo_y = s.lo2[lr][2 * gg + 1], hi = s.hi1[lr][gg];
        const uint32_t xx = lo_x >> (4 * t), yy = lo_y >> (4 * t), hh = hi >> (2 * t);
        b0_lo = L.pair(nf3_sel(xx, hh));
        b1_lo = L.pair(nf3_sel(xx >> 16, hh >> 8));
        b0_hi = L.pair(nf3_sel(yy, hh >> 16));
        b1_hi = L.pair(nf3_sel(yy >> 16, hh >> 24));
    }
    // the same fragments with one 8-byte load of the low code bits and nf3_pair2
    __device__ static __forceinline__ void decode4(const S& s, const Lut8* tab, int lr, int gg, int t,
                                                   uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
        const Lut8 L = tab[s.sc[lr][gg]];
        const uint2 lo = *reinterpret_cast<const uint2*>(&s.lo2[lr][2 * gg]);
        const uint32_t hh = s.hi1[lr][gg] >> (2 * t);
        nf3_pair2(L, lo.x >> (4 * t), hh, b0_lo, b1_lo);
        nf3_pair2(L, lo.y >> (4 * t), hh >> 16, b0_hi, b1_hi);
    }
};

// W13: x = hidden rows [rows][K], out = act [pairs][M], N = 2 M. W2: x = act [pairs][K], out = [pairs][N].
// D4: the fragments come from F::decode4 (two pairs per table lookup, wide loads of the staged bytes): fewer
// integer instructions between the mma, same fragment words.
template <class F, bool W13, bool D4>
__global__ void __launch_bounds__(256, 4) moe_prefill_wide_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    typename F::W w,
    __nv_bfloat16* __restrict__ out,
    int top_k, int N, int K, int M, float gate_cap, float up_cap) {
    __shared__ __align__(16) uint16_t sx[64][40];
    __shared__ __align__(16) typename F::S sw[2];
    __shared__ __align__(16) Lut8 tab[256];
    __shared__ int32_t sm_pair[64];
    __shared__ int32_t sm_row[64];

    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;
    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);

    const int h = static_cast<int>(threadIdx.x) >> 7;     // column group of this thread
    const int tid = static_cast<int>(threadIdx.x) & 127;  // thread index inside the column group
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 128;
    if (n_blk_base >= N) return;
    const int n_grp_base = n_blk_base + h * 64;
    const bool grp_on = n_grp_base < N;  // false: the second group of the last block when N % 128 is 1..64
    const int n_warp_base = n_grp_base + warp * 16;

    if (static_cast<int>(threadIdx.x) < cnt) {
        const int pair = __ldg(members + first + threadIdx.x);
        sm_pair[threadIdx.x] = pair;
        sm_row[threadIdx.x] = pair / top_k;
    }
    const float outer = F::outer(w, e);
    tab[threadIdx.x] = F::lut(threadIdx.x, outer);
    __syncthreads();
    const int32_t* sm_idx = W13 ? sm_row : sm_pair;

    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 128) {
        const int k_steps = min(4, (K - k_base) >> 5);
        if (grp_on) F::stage(tid, w, e, n_grp_base, N, k_base, K, k_steps, sw[h]);

        for (int gg = 0; gg < k_steps; ++gg) {
            {
                // as tc_load_x_indexed_64x32: 256 16-byte words, one per thread
                const int lt = static_cast<int>(threadIdx.x) >> 2;
                const int lk = (static_cast<int>(threadIdx.x) & 3) * 8;
                const int k0 = k_base + gg * 32;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (lt < cnt && k0 + lk < K) {
                    v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(sm_idx[lt]) * K + k0 + lk));
                }
                *reinterpret_cast<uint4*>(&sx[lt][lk]) = v;
            }
            __syncthreads();

            if (grp_on) {
                uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int lr = warp * 16 + nt * 8 + g;
                    if (D4) F::decode4(sw[h], tab, lr, gg, t, b_lo[nt][0], b_lo[nt][1], b_hi[nt][0], b_hi[nt][1]);
                    else F::decode(sw[h], tab, lr, gg, t, b_lo[nt][0], b_lo[nt][1], b_hi[nt][0], b_hi[nt][1]);
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt * 16 >= cnt) break;
                    // as tc_load_a_frags_64: lane (j, i) gives the address of row i of 8 x 8 matrix j; matrices
                    // 0..3 = rows mt*16 + 0..7 / + 8..15 of k 0..7, then of k 8..15; a_hi = the next 16 k
                    uint32_t a_lo[4], a_hi[4];
                    const int j = lane >> 3, i = lane & 7;
                    const uint32_t addr = smem_u32(&sx[mt * 16 + (j & 1) * 8 + i][(j >> 1) * 8]);
                    ldmatrix4(a_lo, addr);
                    ldmatrix4(a_hi, addr + 32u);
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        mma_bf16_m16n8k16(acc[mt][nt], a_lo[0], a_lo[1], a_lo[2], a_lo[3], b_lo[nt][0], b_lo[nt][1]);
                        mma_bf16_m16n8k16(acc[mt][nt], a_hi[0], a_hi[1], a_hi[2], a_hi[3], b_hi[nt][0], b_hi[nt][1]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (!grp_on) return;
    if (W13) tc_store_w13_swiglu_epilogue_64(acc, sm_pair, cnt, out, n_warp_base, M, gate_cap, up_cap, g, t);
    else tc_store_w2_epilogue_64(acc, sm_pair, cnt, out, n_warp_base, N, g, t);
}

// =============================================================================
// 12b. Native Checkpoint MXFP8 (E4M3 codes + E8M0 group-32 scales) MoE Kernels
// =============================================================================
__global__ void __launch_bounds__(128) moe_mxfp8_w13_swiglu_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int top_k, int M, int K, float gate_cap, float up_cap) {
    const int s = static_cast<int>(blockIdx.y);
    if (s >= top_k) return;
    const int e = __ldg(expert_ids + s);
    if (e < 0) return;

    const int sub = threadIdx.x >> 3;  // 0..15
    const int l = threadIdx.x & 7;     // 0..7
    const int m = static_cast<int>(blockIdx.x) * 16 + sub;
    if (m >= M) return;

    const size_t N2 = static_cast<size_t>(2 * M);
    const size_t num_g = static_cast<size_t>(K >> 5);
    const size_t rg = static_cast<size_t>(e) * N2 + static_cast<size_t>(2 * m);
    const size_t ru = rg + 1;
    const uint8_t* cg_row = codes + rg * K;
    const uint8_t* cu_row = codes + ru * K;
    const uint8_t* sg_row = scales + rg * num_g;
    const uint8_t* su_row = scales + ru * num_g;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int k = 0; k < K; k += 32) {
        const int g_idx = k >> 5;
        const float sc_g = e8m0_dev(__ldg(sg_row + g_idx));
        const float sc_u = e8m0_dev(__ldg(su_row + g_idx));
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + k + l * 4));
        const float x0 = bf_u16(static_cast<uint16_t>(xv.x & 0xffffu));
        const float x1 = bf_u16(static_cast<uint16_t>(xv.x >> 16));
        const float x2 = bf_u16(static_cast<uint16_t>(xv.y & 0xffffu));
        const float x3 = bf_u16(static_cast<uint16_t>(xv.y >> 16));

        const uint32_t cg = __ldg(reinterpret_cast<const uint32_t*>(cg_row + k + l * 4));
        float dg = __fmul_rn(e4m3_dev(cg & 0xffu), x0);
        dg = __fmaf_rn(e4m3_dev((cg >> 8) & 0xffu), x1, dg);
        dg = __fmaf_rn(e4m3_dev((cg >> 16) & 0xffu), x2, dg);
        dg = __fmaf_rn(e4m3_dev((cg >> 24) & 0xffu), x3, dg);
        acc_g = __fmaf_rn(dg, sc_g, acc_g);

        const uint32_t cu = __ldg(reinterpret_cast<const uint32_t*>(cu_row + k + l * 4));
        float du = __fmul_rn(e4m3_dev(cu & 0xffu), x0);
        du = __fmaf_rn(e4m3_dev((cu >> 8) & 0xffu), x1, du);
        du = __fmaf_rn(e4m3_dev((cu >> 16) & 0xffu), x2, du);
        du = __fmaf_rn(e4m3_dev((cu >> 24) & 0xffu), x3, du);
        acc_u = __fmaf_rn(du, sc_u, acc_u);
    }

    const unsigned sub_mask = 0xffu << ((threadIdx.x & 24));
    acc_g = subwarp_sum<8>(acc_g, sub_mask);
    acc_u = subwarp_sum<8>(acc_u, sub_mask);
    if (l == 0) {
        const float g_bf = bf_round(acc_g);
        const float u_bf = bf_round(acc_u);
        const float gv = gate_cap * tanhf(g_bf / gate_cap);
        const float uv = up_cap * tanhf(u_bf / up_cap);
        const float sig = 1.0f / (1.0f + expf(-g_bf));
        out[static_cast<size_t>(s) * M + m] = to_bf(gv * sig * uv);
    }
}

__global__ void __launch_bounds__(128) moe_mxfp8_w2_decode_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int32_t* __restrict__ expert_ids,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ scratch_w2,
    int top_k, int N, int K) {
    const int s = static_cast<int>(blockIdx.y);
    if (s >= top_k) return;
    const int e = __ldg(expert_ids + s);
    if (e < 0) return;

    const int sub = threadIdx.x >> 3;
    const int l = threadIdx.x & 7;
    const int n = static_cast<int>(blockIdx.x) * 16 + sub;
    if (n >= N) return;

    const size_t num_g = static_cast<size_t>(K >> 5);
    const size_t r = static_cast<size_t>(e) * N + static_cast<size_t>(n);
    const uint8_t* c_row = codes + r * K;
    const uint8_t* s_row = scales + r * num_g;
    const __nv_bfloat16* a_row = act + static_cast<size_t>(s) * K;

    float acc = 0.0f;
    for (int k = 0; k < K; k += 32) {
        const float sc = e8m0_dev(__ldg(s_row + (k >> 5)));
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(a_row + k + l * 4));
        const float x0 = bf_u16(static_cast<uint16_t>(xv.x & 0xffffu));
        const float x1 = bf_u16(static_cast<uint16_t>(xv.x >> 16));
        const float x2 = bf_u16(static_cast<uint16_t>(xv.y & 0xffffu));
        const float x3 = bf_u16(static_cast<uint16_t>(xv.y >> 16));

        const uint32_t cw = __ldg(reinterpret_cast<const uint32_t*>(c_row + k + l * 4));
        float d = __fmul_rn(e4m3_dev(cw & 0xffu), x0);
        d = __fmaf_rn(e4m3_dev((cw >> 8) & 0xffu), x1, d);
        d = __fmaf_rn(e4m3_dev((cw >> 16) & 0xffu), x2, d);
        d = __fmaf_rn(e4m3_dev((cw >> 24) & 0xffu), x3, d);
        acc = __fmaf_rn(d, sc, acc);
    }

    const unsigned sub_mask = 0xffu << ((threadIdx.x & 24));
    acc = subwarp_sum<8>(acc, sub_mask);
    if (l == 0) scratch_w2[static_cast<size_t>(s) * N + n] = to_bf(acc);
}

__device__ __forceinline__ void stage_mxfp8_64x64(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    int e, int n_blk_base, int N, int k_base, int K, int k_steps,
    uint8_t (&sw_codes)[64][80], uint8_t (&sw_sc)[64][4]) {
    const size_t num_g = static_cast<size_t>(K >> 5);
    const size_t g_base = static_cast<size_t>(k_base >> 5);
    const size_t e_base = static_cast<size_t>(e) * N;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = threadIdx.x + pass * 128;
        const int lr = idx >> 2;       // 0..63
        const int c16 = idx & 3;       // 0..3 -> 16 bytes each = 64 bytes
        uint4 cv = make_uint4(0u, 0u, 0u, 0u);
        if (n_blk_base + lr < N && c16 < k_steps * 2) {
            const size_t er = e_base + static_cast<size_t>(n_blk_base + lr);
            cv = __ldg(reinterpret_cast<const uint4*>(codes + er * K + k_base + c16 * 16));
        }
        *reinterpret_cast<uint4*>(&sw_codes[lr][c16 * 16]) = cv;
    }
    if (threadIdx.x < 64) {
        const int lr = threadIdx.x;
        if (n_blk_base + lr < N) {
            const size_t er = e_base + static_cast<size_t>(n_blk_base + lr);
            const uint8_t* sp = scales + er * num_g + g_base;
            sw_sc[lr][0] = __ldg(sp + 0);
            sw_sc[lr][1] = (k_steps > 1) ? __ldg(sp + 1) : 0;
        } else {
            sw_sc[lr][0] = 0;
            sw_sc[lr][1] = 0;
        }
    }
}

__device__ __forceinline__ void decode_mxfp8_smem_frags(
    const uint8_t (&sw_codes)[64][80], const uint8_t (&sw_sc)[64][4],
    int lr, int gg, int t,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi) {
    const float sc = e8m0_dev(sw_sc[lr][gg]);
    const uint8_t* cp = &sw_codes[lr][gg * 32];
    b0_lo = pack_bf16_pair(__fmul_rn(e4m3_dev(cp[2 * t]), sc), __fmul_rn(e4m3_dev(cp[2 * t + 1]), sc));
    b1_lo = pack_bf16_pair(__fmul_rn(e4m3_dev(cp[2 * t + 8]), sc), __fmul_rn(e4m3_dev(cp[2 * t + 9]), sc));
    b0_hi = pack_bf16_pair(__fmul_rn(e4m3_dev(cp[2 * t + 16]), sc), __fmul_rn(e4m3_dev(cp[2 * t + 17]), sc));
    b1_hi = pack_bf16_pair(__fmul_rn(e4m3_dev(cp[2 * t + 24]), sc), __fmul_rn(e4m3_dev(cp[2 * t + 25]), sc));
}

__global__ void __launch_bounds__(128) moe_mxfp8_w13_swiglu_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ act_out,
    int top_k, int M, int K, float gate_cap, float up_cap) {
    __shared__ __align__(16) uint16_t sx[64][40];
    __shared__ __align__(16) uint8_t sw_codes[64][80];
    __shared__ __align__(16) uint8_t sw_sc[64][4];
    __shared__ int32_t sm_pair[64];
    __shared__ int32_t sm_row[64];

    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;

    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    const int N2 = 2 * M;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (n_blk_base >= N2) return;
    const int n_warp_base = n_blk_base + warp * 16;

    if (threadIdx.x < cnt) {
        const int pair = __ldg(members + first + threadIdx.x);
        sm_pair[threadIdx.x] = pair;
        sm_row[threadIdx.x] = pair / top_k;
    }
    __syncthreads();

    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 64) {
        const int k_steps = min(2, (K - k_base) >> 5);
        stage_mxfp8_64x64(codes, scales, e, n_blk_base, N2, k_base, K, k_steps, sw_codes, sw_sc);

        for (int gg = 0; gg < k_steps; ++gg) {
            tc_load_x_indexed_64x32(x, sm_row, cnt, k_base + gg * 32, K, sx);
            __syncthreads();

            uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lr = warp * 16 + nt * 8 + g;
                decode_mxfp8_smem_frags(sw_codes, sw_sc, lr, gg, t,
                                        b_lo[nt][0], b_lo[nt][1], b_hi[nt][0], b_hi[nt][1]);
            }

#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 16 >= cnt) break;
                uint32_t a_lo[4], a_hi[4];
                tc_load_a_frags_64(sx, mt, g, t, a_lo, a_hi);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_bf16_m16n8k16(acc[mt][nt], a_lo[0], a_lo[1], a_lo[2], a_lo[3], b_lo[nt][0], b_lo[nt][1]);
                    mma_bf16_m16n8k16(acc[mt][nt], a_hi[0], a_hi[1], a_hi[2], a_hi[3], b_hi[nt][0], b_hi[nt][1]);
                }
            }
            __syncthreads();
        }
    }

    tc_store_w13_swiglu_epilogue_64(acc, sm_pair, cnt, act_out, n_warp_base, M, gate_cap, up_cap, g, t);
}

__global__ void __launch_bounds__(128) moe_mxfp8_w2_prefill_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ scratch_w2,
    int N, int K) {
    __shared__ __align__(16) uint16_t sx[64][40];
    __shared__ __align__(16) uint8_t sw_codes[64][80];
    __shared__ __align__(16) uint8_t sw_sc[64][4];
    __shared__ int32_t sm_pair[64];

    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;

    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (n_blk_base >= N) return;
    const int n_warp_base = n_blk_base + warp * 16;

    if (threadIdx.x < cnt) sm_pair[threadIdx.x] = __ldg(members + first + threadIdx.x);
    __syncthreads();

    float acc[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 64) {
        const int k_steps = min(2, (K - k_base) >> 5);
        stage_mxfp8_64x64(codes, scales, e, n_blk_base, N, k_base, K, k_steps, sw_codes, sw_sc);

        for (int gg = 0; gg < k_steps; ++gg) {
            tc_load_x_indexed_64x32(act, sm_pair, cnt, k_base + gg * 32, K, sx);
            __syncthreads();

            uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lr = warp * 16 + nt * 8 + g;
                decode_mxfp8_smem_frags(sw_codes, sw_sc, lr, gg, t,
                                        b_lo[nt][0], b_lo[nt][1], b_hi[nt][0], b_hi[nt][1]);
            }

#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt * 16 >= cnt) break;
                uint32_t a_lo[4], a_hi[4];
                tc_load_a_frags_64(sx, mt, g, t, a_lo, a_hi);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_bf16_m16n8k16(acc[mt][nt], a_lo[0], a_lo[1], a_lo[2], a_lo[3], b_lo[nt][0], b_lo[nt][1]);
                    mma_bf16_m16n8k16(acc[mt][nt], a_hi[0], a_hi[1], a_hi[2], a_hi[3], b_hi[nt][0], b_hi[nt][1]);
                }
            }
            __syncthreads();
        }
    }

    tc_store_w2_epilogue_64(acc, sm_pair, cnt, scratch_w2, n_warp_base, N, g, t);
}

// Fast order-invariant MoE combine: sorts top_k experts ONCE per row in shared memory (eliminates 2304x redundant sort!)
__global__ void __launch_bounds__(256) moe_combine_batch_kernel(
    const __nv_bfloat16* __restrict__ scratch_w2,
    const int32_t* __restrict__ pick,
    const float* __restrict__ wts,
    __nv_bfloat16* __restrict__ out,
    int rows, int top_k, int N) {
    __shared__ int32_t s_pair[32];
    __shared__ float s_wt[32];
    __shared__ int s_cnt;

    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    const int clamped_k = (top_k > 32) ? 32 : top_k;

    if (threadIdx.x == 0) {
        uint32_t seen = 0u;
        int cnt = 0;
        for (int n = 0; n < clamped_k; ++n) {
            int best = -1;
            int32_t best_id = 0;
            for (int s = 0; s < clamped_k; ++s) {
                if (seen & (1u << s)) continue;
                const int32_t eid = __ldg(pick + r * top_k + s);
                if (eid < 0) continue;
                if (best < 0 || eid < best_id) {
                    best = s;
                    best_id = eid;
                }
            }
            if (best < 0) break;
            seen |= (1u << best);
            const int pair = r * top_k + best;
            s_pair[cnt] = pair;
            s_wt[cnt] = __ldg(wts + pair);
            ++cnt;
        }
        s_cnt = cnt;
    }
    __syncthreads();

    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= N) return;
    const int cnt = s_cnt;
    float total = 0.0f;
    for (int n = 0; n < cnt; ++n) {
        const float term = __fmul_rn(s_wt[n], bf_f(__ldg(scratch_w2 + static_cast<size_t>(s_pair[n]) * N + c)));
        total = __fadd_rn(total, term);
    }
    out[static_cast<size_t>(r) * N + c] = to_bf(total);
}

// =============================================================================
// 13. Final Softcap & Greedy Top-1 (Inkling-2-Mini logits contract)
// =============================================================================
__global__ void __launch_bounds__(256) softcap_fp32_kernel(float* __restrict__ x, int64_t n, float cap) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

__device__ __forceinline__ bool top1_better(float v, int i, float bv, int bi) {
    return (v > bv) || (v == bv && i < bi);
}

__global__ void __launch_bounds__(512) top1_fp32_kernel(
    const float* __restrict__ x, int64_t stride, int n,
    float* __restrict__ out_val, int32_t* __restrict__ out_id) {
    __shared__ float sv[16];
    __shared__ int si[16];
    const float* r = x + static_cast<size_t>(blockIdx.x) * stride;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = r[i];
        if (top1_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (top1_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    const int nw = blockDim.x >> 5;
    bv = (lane < nw) ? sv[lane] : -INFINITY;
    bi = (lane < nw) ? si[lane] : 0x7fffffff;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (top1_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        if (out_val) out_val[blockIdx.x] = bv;
        out_id[blockIdx.x] = (bi == 0x7fffffff) ? 0 : bi;
    }
}

}  // namespace

// =============================================================================
// Public Launch Wrappers
// =============================================================================
// perf/node-d10 routing (section 14 at the end of this file). Each returns true when it launched the fast path.
static bool d10_try_attn_res(AttnResBlocks blocks, int n_blocks, const void* partial, int partial_bf16,
                             const float* query, float* out_fp32, int nq, int rows, int C, float eps, cudaStream_t stream);
static bool d10_try_topk(const float* scores, const float* bias, int32_t* pick, float* wts,
                         int rows, int E, int K, float route_scale, cudaStream_t stream);
static bool d10_try_plan(const int32_t* pick, int32_t* items, int32_t* members, int32_t* item_count,
                         int rows, int top_k, int E, int tile, cudaStream_t stream);
static bool d10_try_combine(const __nv_bfloat16* scratch_w2, const int32_t* pick, const float* wts,
                            __nv_bfloat16* out, int rows, int top_k, int N, cudaStream_t stream);
static bool d10_try_rel_table(const __nv_bfloat16* rel_raw, const __nv_bfloat16* rel_scale, const __nv_bfloat16* rel_proj,
                              const RelMultiArgs& a, int total_rows, __nv_bfloat16* rel_tab,
                              int heads, int d_rel, int rel_extent, int is_global, float rel_clip, float floor_pos,
                              float alpha, cudaStream_t stream);
static bool d10_try_gate_down_tc(const __nv_bfloat16* x_2c, const __nv_bfloat16* down, __nv_bfloat16* zeta,
                                 int rows, int rank, int K, cudaStream_t stream);
static bool d10_try_gate_up_tc(const float* h, const float* m, const __nv_bfloat16* zeta, const __nv_bfloat16* forget,
                               const __nv_bfloat16* gain, float* out, int rows, int C, int rank, cudaStream_t stream);
// perf/node-speck routing (section 15 at the end of this file). speck_class_rows: this launch of 17..32 rows is a
// row of a fused verify round and must use the kernels of the 16-row launch class. speck_fused_rows: the fused
// small-kernel launches (perf/node-d10) may also take it.
static bool speck_class_rows(int rows);
static bool speck_fused_rows(int rows);
static void speck_count(int bit);

void launch_rms_norm_bf16(
    const __nv_bfloat16* in_bf16, const float* in_fp32, const __nv_bfloat16* w_bf16,
    __nv_bfloat16* out_bf16, int rows, int C, float eps, cudaStream_t stream) {
    if (rows <= 0 || C <= 0) return;
    rms_norm_bf16_kernel<<<rows, 256, 0, stream>>>(in_bf16, in_fp32, w_bf16, out_bf16, C, eps);
}

void launch_attn_res_ar(
    AttnResBlocks blocks, int n_blocks, const void* partial, int partial_bf16,
    const float* query, float* out_fp32, int nq, int rows, int C, float eps, cudaStream_t stream) {
    if (rows <= 0 || C <= 0) return;
    if (d10_try_attn_res(blocks, n_blocks, partial, partial_bf16, query, out_fp32, nq, rows, C, eps, stream)) return;
    if (n_blocks <= 4 && C <= 2304) {
        attn_res_ar_decode_fast_kernel<<<rows, 256, 0, stream>>>(blocks, n_blocks, partial, partial_bf16, query, out_fp32, nq, rows, C, eps);
        return;
    }
    attn_res_ar_kernel<<<rows, 256, 0, stream>>>(blocks, n_blocks, partial, partial_bf16, query, out_fp32, nq, rows, C, eps);
}

void launch_loop_messages(
    const __nv_bfloat16* bank0, const __nv_bfloat16* bank1,
    const float* qm, const float* qkv, float* out_fp32,
    int rows, int core_layers, int C, float eps, cudaStream_t stream) {
    if (rows <= 0 || core_layers <= 0 || C <= 0) return;
    dim3 grid(rows, 4);
    loop_messages_kernel<<<grid, 256, 0, stream>>>(bank0, bank1, qm, qkv, out_fp32, rows, core_layers, C, eps);
}

void launch_loop_messages_role(
    const __nv_bfloat16* bank0, const __nv_bfloat16* bank1,
    const float* query_vec, float* out_fp32,
    int rows, int C, float eps, cudaStream_t stream) {
    if (rows <= 0 || C <= 0) return;
    loop_messages_role_kernel<<<rows, 256, 0, stream>>>(bank0, bank1, query_vec, out_fp32, C, eps);
}

void launch_loop_gate(
    const float* h_fp32, const float* m_fp32,
    const __nv_bfloat16* down_bf16, const __nv_bfloat16* forget_bf16, const __nv_bfloat16* gain_bf16,
    __nv_bfloat16* zeta_bf16, float* out_fp32,
    int rows, int C, int rank, float eps, cudaStream_t stream,
    __nv_bfloat16* norm_concat_2c_scratch) {
    if (rows <= 0 || C <= 0 || rank <= 0) return;
    if (speck_class_rows(rows) && norm_concat_2c_scratch != nullptr && ((C & 7) == 0) && ((rank & 7) == 0) && rank <= 128) {
        // perf/node-speck: 17..32 rows of a fused verify round. Above 16 rows the code below uses the tensor-core
        // kernels of the prefill (other output bits). Here each row tile gets the launch sequence of a round of
        // <= 16 rows (the batch kernels: a row's output does not depend on the other rows of the launch). No part
        // has 1 row (a 1-row launch uses the single-row kernels).
        speck_count(kSpeckClass);
        const int n0 = (rows == 17) ? 15 : 16;
        const size_t c0 = static_cast<size_t>(n0) * C;
        launch_loop_gate(h_fp32, m_fp32, down_bf16, forget_bf16, gain_bf16, zeta_bf16, out_fp32, n0, C, rank, eps, stream,
                         norm_concat_2c_scratch);
        launch_loop_gate(h_fp32 + c0, m_fp32 + c0, down_bf16, forget_bf16, gain_bf16,
                         zeta_bf16 + static_cast<size_t>(n0) * rank, out_fp32 + c0, rows - n0, C, rank, eps, stream,
                         norm_concat_2c_scratch + 2 * c0);
        return;
    }
    // Row-class switch: 1 row uses the batch kernels (the per-row arithmetic of 2..16 rows), not the scalar kernels.
    const bool batch_shape = norm_concat_2c_scratch != nullptr && ((C & 7) == 0) && ((rank & 7) == 0) && rank <= 128;
    if (batch_shape && rows <= 16 && (rows >= 2 || rowclass16_route())) {
        loop_gate_norm_concat_kernel<<<rows, 256, 0, stream>>>(h_fp32, m_fp32, norm_concat_2c_scratch, C, eps);
        const unsigned up_blocks = static_cast<unsigned>((C + 63) / 64);
#define LAUNCH_LOOP_BATCH(R)                                                                                           \
    case R:                                                                                                            \
        loop_gate_down_batch_kernel<R><<<rank, 128, 0, stream>>>(norm_concat_2c_scratch, down_bf16, zeta_bf16, C, rank); \
        loop_gate_up_batch_kernel<R><<<up_blocks, 64, 0, stream>>>(h_fp32, m_fp32, zeta_bf16, forget_bf16, gain_bf16, out_fp32, C, rank); \
        return;
        switch (rows) {
            LAUNCH_LOOP_BATCH(1)
            LAUNCH_LOOP_BATCH(2)
            LAUNCH_LOOP_BATCH(3)
            LAUNCH_LOOP_BATCH(4)
            LAUNCH_LOOP_BATCH(5)
            LAUNCH_LOOP_BATCH(6)
            LAUNCH_LOOP_BATCH(7)
            LAUNCH_LOOP_BATCH(8)
            LAUNCH_LOOP_BATCH(9)
            LAUNCH_LOOP_BATCH(10)
            LAUNCH_LOOP_BATCH(11)
            LAUNCH_LOOP_BATCH(12)
            LAUNCH_LOOP_BATCH(13)
            LAUNCH_LOOP_BATCH(14)
            LAUNCH_LOOP_BATCH(15)
            LAUNCH_LOOP_BATCH(16)
        }
#undef LAUNCH_LOOP_BATCH
    }
    if (rows > 8 && norm_concat_2c_scratch != nullptr && ((2 * C) % 32 == 0)) {
        loop_gate_norm_concat_kernel<<<rows, 256, 0, stream>>>(h_fp32, m_fp32, norm_concat_2c_scratch, C, eps);
        if (!d10_try_gate_down_tc(norm_concat_2c_scratch, down_bf16, zeta_bf16, rows, rank, 2 * C, stream)) {
            dim3 grid_gemm((rank + 63) / 64, (rows + 63) / 64);
            gemm_bf16_prefill_kernel<<<grid_gemm, 128, 0, stream>>>(
                norm_concat_2c_scratch, down_bf16, zeta_bf16, nullptr, rows, rank, 2 * C);
        }
    } else {
        dim3 grid_down(rows, (rank + 1) / 2);
        loop_gate_down_kernel<<<grid_down, 256, 0, stream>>>(h_fp32, m_fp32, down_bf16, zeta_bf16, C, rank, eps);
    }
    if (rows > 8 && (rank % 32 == 0)) {
        if (d10_try_gate_up_tc(h_fp32, m_fp32, zeta_bf16, forget_bf16, gain_bf16, out_fp32, rows, C, rank, stream)) return;
        dim3 grid_up_tc((C + 63) / 64, (rows + 63) / 64);
        loop_gate_up_tc_kernel<<<grid_up_tc, 128, 0, stream>>>(
            h_fp32, m_fp32, zeta_bf16, forget_bf16, gain_bf16, out_fp32, rows, C, rank);
    } else {
        dim3 grid_up(rows, (C + 63) / 64);
        loop_gate_up_kernel<<<grid_up, 64, 0, stream>>>(h_fp32, m_fp32, zeta_bf16, forget_bf16, gain_bf16, out_fp32, C, rank);
    }
}

void launch_rowdot_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* W,
    __nv_bfloat16* out_bf16, float* out_fp32,
    int rows, int J, int C, int act_mode, cudaStream_t stream) {
    if (rows <= 0 || J <= 0 || C <= 0) return;
    if (rows > 16 && (C % 32 == 0)) {
        if (!speck_class_rows(rows)) {
            dim3 grid((J + 63) / 64, (rows + 63) / 64);
            rowdot_bf16_tc_kernel<<<grid, 128, 0, stream>>>(x, W, out_bf16, out_fp32, rows, J, C, act_mode);
            return;
        }
        // perf/node-speck: 17..32 rows of a fused verify round keep the kernel of a round of <= 16 rows (the
        // tensor-core kernel gives other output bits); one block per (row, 8 outputs), so rows are independent.
        speck_count(kSpeckClass);
    }
    dim3 grid(rows, (J + 7) / 8);
    rowdot_bf16_kernel<<<grid, 256, 0, stream>>>(x, W, out_bf16, out_fp32, J, C, act_mode);
}

void launch_moe_topk(
    const float* scores, const float* bias, int32_t* pick, float* wts,
    int rows, int E, int K, float route_scale, cudaStream_t stream) {
    if (rows <= 0 || E <= 0 || K <= 0) return;
    if (d10_try_topk(scores, bias, pick, wts, rows, E, K, route_scale, stream)) return;
    moe_topk_kernel<<<rows, 256, 0, stream>>>(scores, bias, pick, wts, E, K, route_scale);
}

void launch_sconv_multi(const SconvMultiArgs& a0, const SconvMultiArgs* a1,
                        const __nv_bfloat16* w0, const __nv_bfloat16* w1,
                        int num_streams, int heads, int C, int mode, cudaStream_t stream) {
    if (num_streams <= 0 || C <= 0) return;
    dim3 grid((C + 127) / 128, num_streams, a1 ? 2 : 1);
    sconv_multi_kernel<<<grid, 128, 0, stream>>>(a0, a1 ? *a1 : a0, w0, a1 ? w1 : w0, heads, C, mode);
}

void launch_rel_table_multi(
    const __nv_bfloat16* rel_raw, const __nv_bfloat16* rel_scale, const __nv_bfloat16* rel_proj,
    const RelMultiArgs& a, int total_rows, __nv_bfloat16* rel_tab,
    int heads, int d_rel, int rel_extent, int is_global, float rel_clip, float floor_pos, float alpha,
    cudaStream_t stream) {
    if (total_rows <= 0 || heads <= 0) return;
    if (d10_try_rel_table(rel_raw, rel_scale, rel_proj, a, total_rows, rel_tab, heads, d_rel, rel_extent, is_global,
                          rel_clip, floor_pos, alpha, stream)) return;
    rel_table_multi_kernel<<<total_rows * heads, 256, 0, stream>>>(
        rel_raw, rel_scale, rel_proj, a, rel_tab, heads, d_rel, rel_extent, is_global, rel_clip, floor_pos, alpha);
}

void launch_sconv_batch(
    const __nv_bfloat16* x, float* state, const __nv_bfloat16* w,
    const float* dyn_taps, const __nv_bfloat16* base, float* resid, __nv_bfloat16* out,
    int rows, int heads, int C, int mode, cudaStream_t stream) {
    if (rows <= 0 || C <= 0) return;
    if (rows > 16) {
        dim3 grid((C + 127) / 128, (rows + 15) / 16);
        sconv_batch_parallel_kernel<<<grid, 128, 0, stream>>>(x, state, w, dyn_taps, base, resid, out, rows, heads, C, mode);
        sconv_state_update_kernel<<<(C + 127) / 128, 128, 0, stream>>>(x, state, rows, C);
        return;
    }
    sconv_batch_kernel<<<(C + 127) / 128, 128, 0, stream>>>(x, state, w, dyn_taps, base, resid, out, rows, heads, C, mode);
}

void launch_rel_table_decode_meta(
    const __nv_bfloat16* rel_raw, const __nv_bfloat16* rel_scale, const __nv_bfloat16* rel_proj,
    const DecodeStepMeta* d_meta, __nv_bfloat16* rel_tab,
    int heads, int d_rel, int rel_extent, int is_global, float rel_clip, float floor_pos, float alpha,
    cudaStream_t stream) {
    rel_table_kernel<<<heads, 256, 0, stream>>>(
        rel_raw, rel_scale, rel_proj, d_meta, 0, rel_tab, heads, d_rel, rel_extent, is_global, rel_clip, floor_pos, alpha);
}

void launch_rel_table_prefill(
    const __nv_bfloat16* rel_raw, const __nv_bfloat16* rel_scale, const __nv_bfloat16* rel_proj,
    int pos0, __nv_bfloat16* rel_tab,
    int rows, int heads, int d_rel, int rel_extent, int is_global, float rel_clip, float floor_pos, float alpha,
    cudaStream_t stream,
    const DecodeStepMeta* d_meta) {
    if (rows <= 0 || heads <= 0) return;
    // A launch with more than 16 rows and no meta that starts in the first rel_extent positions (a prefill chunk
    // with short rows) keeps the reference kernel: in the full model the 8-distance kernel was slower there (19.6
    // against 14.4 ms per chunk at position 0). The kernel choice of launches with d_meta or with <= 16 rows (the
    // verify rounds) is not changed. Same output bits for each choice.
    const bool short_rows = !d_meta && rows > 16 && pos0 + 1 < rel_extent;
    if (!short_rows) {
        RelMultiArgs one{};
        one.meta[0] = d_meta;
        one.pos0[0] = pos0;
        one.num_streams = 1;
        if (d10_try_rel_table(rel_raw, rel_scale, rel_proj, one, rows, rel_tab, heads, d_rel, rel_extent, is_global,
                              rel_clip, floor_pos, alpha, stream)) return;
    }
    rel_table_kernel<<<rows * heads, 256, 0, stream>>>(
        rel_raw, rel_scale, rel_proj, d_meta, pos0, rel_tab, heads, d_rel, rel_extent, is_global, rel_clip, floor_pos, alpha);
}

void launch_kv_write_paged_k8v4_decode_meta(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    uint8_t* global_kv_slab, const int32_t* block_table, const DecodeStepMeta* d_meta,
    int global_visit_idx, int num_global_visits, int kv_heads, float qk_clip, float eps,
    cudaStream_t stream,
    uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4) {
    dim3 grid(kv_heads, 1);
    kv_write_paged_k8v4_gen_kernel<<<grid, 32, 0, stream>>>(
        k_raw, v_raw, global_kv_slab, host_kv_slab, vram_blocks, block_table, d_meta,
        0, global_visit_idx, num_global_visits, kv_heads, qk_clip, eps, kv_is_k4v4);
}

void launch_kv_write_paged_k8v4_prefill(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    uint8_t* global_kv_slab, const int32_t* block_table,
    int pos0, int rows, int global_visit_idx, int num_global_visits, int kv_heads, float qk_clip, float eps,
    cudaStream_t stream,
    uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4,
    const DecodeStepMeta* d_meta) {
    if (rows <= 0) return;
    dim3 grid(kv_heads, rows);
    kv_write_paged_k8v4_gen_kernel<<<grid, 32, 0, stream>>>(
        k_raw, v_raw, global_kv_slab, host_kv_slab, vram_blocks, block_table, d_meta,
        pos0, global_visit_idx, num_global_visits, kv_heads, qk_clip, eps, kv_is_k4v4);
}

void launch_kv_write_swa_k8v4_decode_meta(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    uint8_t* swa_rings_vram, const DecodeStepMeta* d_meta,
    int local_visit_idx, int window, int kv_heads, float qk_clip, float eps, cudaStream_t stream,
    int kv_is_k4v4) {
    dim3 grid(kv_heads, 1);
    kv_write_swa_k8v4_gen_kernel<<<grid, 32, 0, stream>>>(
        k_raw, v_raw, swa_rings_vram, d_meta, 0, local_visit_idx, window, kv_heads, qk_clip, eps, kv_is_k4v4);
}

void launch_kv_write_swa_k8v4_prefill(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    uint8_t* swa_rings_vram, int pos0, int rows, int local_visit_idx, int window,
    int kv_heads, float qk_clip, float eps, cudaStream_t stream,
    int kv_is_k4v4) {
    if (rows <= 0) return;
    dim3 grid(kv_heads, rows);
    kv_write_swa_k8v4_gen_kernel<<<grid, 32, 0, stream>>>(
        k_raw, v_raw, swa_rings_vram, nullptr, pos0, local_visit_idx, window, kv_heads, qk_clip, eps, kv_is_k4v4);
}

void launch_kv_write_linear_k8v4_prefill(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    uint8_t* linear_kv_buf, int rows, int kv_heads, float qk_clip, float eps, cudaStream_t stream,
    int kv_is_k4v4) {
    if (rows <= 0) return;
    dim3 grid(kv_heads, rows);
    kv_write_linear_k8v4_kernel<<<grid, 32, 0, stream>>>(
        k_raw, v_raw, linear_kv_buf, kv_heads, qk_clip, eps, kv_is_k4v4);
}

void launch_swa_commit_chunk_k8v4(
    const uint8_t* linear_kv_buf, uint8_t* swa_rings_vram,
    int pos0, int rows, int local_visit_idx, int window, int kv_heads, cudaStream_t stream,
    int kv_is_k4v4,
    const DecodeStepMeta* d_meta) {
    if (rows <= 0) return;
    // If rows > window, only the last `window` tokens survive in the ring
    const int start_r = (rows > window) ? (rows - window) : 0;
    const int count_r = rows - start_r;
    const int words = (kv_heads * ((kv_is_k4v4 & 1) ? 144 : 208)) / 16;
    dim3 grid((words + 255) / 256, count_r);
    swa_commit_chunk_k8v4_kernel<<<grid, 256, 0, stream>>>(
        linear_kv_buf, swa_rings_vram, pos0, start_r, count_r, local_visit_idx, window, kv_heads, kv_is_k4v4, d_meta);
}

// INK4060_ATTN_FAST=0 keeps the reference kernels for global decode and for global verify with 1..8 rows (the fast
// kernels are bit-identical; tests/test_attn_global_fast.cu compares the two). set_attn_global_fast_override:
// -1 = environment, 0 = reference, 1 = fast. Every launch outside the verified configuration uses the reference
// kernel (see attn_fast_ok).
static std::atomic<int> g_attn_fast_override{-1};
static std::atomic<uint64_t> g_attn_fast_launches{0};
// Master switch: INK4060_REFERENCE_KERNELS=1 forces the reference kernel of every path that has one of the
// switches INK4060_ATTN_FAST, INK4060_PREFILL_REFERENCE, INK4060_LOCAL_PF_STAGED, INK4060_MOE_PF_TR, INK4060_DECFIX (with
// INK4060_MOE_M16_TAB, INK4060_LOCAL_SPLIT, INK4060_LOCAL_NARROW), INK4060_DENSE_PF, INK4060_PREFILL_ATTN_IL, INK4060_MOE_PF_WIDE,
// INK4060_D10, INK4060_MOE2, the INK4060_DSPARK_* fast paths and INK4060_DSPARK_INGEST_BATCH (docs/PERF_SWITCHES.md has the
// table). It wins over the individual switches and over their run-time overrides.
// set_reference_kernels_override: -1 = environment, 0 = not forced, 1 = forced (tests).
static std::atomic<int> g_reference_kernels_override{-1};
void set_reference_kernels_override(int mode) { g_reference_kernels_override.store(mode); }
bool reference_kernels_forced() {
    static const bool env_on = [] { const char* e = std::getenv("INK4060_REFERENCE_KERNELS"); return e && std::atoi(e) != 0; }();
    const int ov = g_reference_kernels_override.load(std::memory_order_relaxed);
    return ov < 0 ? env_on : ov != 0;
}
void set_attn_global_fast_override(int mode) { g_attn_fast_override.store(mode); }
uint64_t attn_global_fast_launches() { return g_attn_fast_launches.load(); }
// The fast kernels are verified bit for bit on compute capability 8.9 only, so they are used only there.
static bool attn_fast_arch_ok() {
    static const bool ok = [] {
        int dev = 0, major = 0, minor = 0;
        return cudaGetDevice(&dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && major == 8 && minor == 9;
    }();
    return ok;
}
static bool attn_fast_ok(int heads, int kv_heads, int kv_code, const uint8_t* slab, const uint8_t* host_slab) {
    static const bool env_on = [] { const char* e = std::getenv("INK4060_ATTN_FAST"); return !(e && e[0] == '0'); }();
    const int ov = g_attn_fast_override.load();
    // k3v3 global code, 3 q heads per KV head, 16 B aligned key pieces (cp.async), VRAM-only slab
    return !reference_kernels_forced() && (ov < 0 ? env_on : ov != 0) && (kv_code & 2) && heads == kv_heads * 3 && (kv_heads & 1) == 0 &&
           host_slab == nullptr && (reinterpret_cast<uintptr_t>(slab) & 15u) == 0 && attn_fast_arch_ok();
}

// Tensor-core verify attention for decode rounds (attn_k3v3_global_verify_tc_kernel): on by default with the value
// kAttnTcDecodeDefault (7). Its output bits differ from the reference kernels. INK4060_ATTN_TC_DECODE=<v> selects it
// at start: bit 0 = on, bit 1 = Q as a BF16 pair, bit 2 = P as a BF16 pair (1 = fastest, 7 = smallest deviation); an
// even value is off (0 = the FP32 kernels, the default before 2026-12-09).
// When it is on, it runs every global verify launch of 1..kAttnTcMaxRows rows and the single-token decode step
// (launch_paged_attn_k8v4_decode_meta, a 1-row launch): the result of a position has the same bits on each of
// these paths, for each row count. Launches of 1..kAttnTcTileRows rows per stream use the kernel with one mma row
// tile, the others the kernel with two.
// The master switch INK4060_REFERENCE_KERNELS=1 forces it off, and so does every condition of attn_fast_ok
// (INK4060_ATTN_FAST=0, another KV layout, compute capability other than 8.9).
// set_attn_tc_decode_override: -1 = environment, else the value as above. A captured CUDA graph keeps the
// selection of its capture. attn_tc_decode_launches() counts the launches (a graph capture counts once).
constexpr int kTcvW = 8;       // warps (chains) per CTA
constexpr int kTcvLead = 2;    // fetch lead in tiles
static std::atomic<int> g_attn_tc_override{-1};
static std::atomic<uint64_t> g_attn_tc_launches{0};
void set_attn_tc_decode_override(int mode) { g_attn_tc_override.store(mode); }
uint64_t attn_tc_decode_launches() { return g_attn_tc_launches.load(); }
int attn_tc_decode_mode() {
    static const int env = attn_tc_decode_from_text(std::getenv("INK4060_ATTN_TC_DECODE"));
    if (reference_kernels_forced()) return 0;
    const int ov = g_attn_tc_override.load(std::memory_order_relaxed);
    const int v = ov < 0 ? env : ov;
    return (v > 0 && (v & 1)) ? (v & 7) : 0;
}
// The kernel needs more than 48 KiB of dynamic shared memory: one cudaFuncSetAttribute per kernel and process
// (the engine has one device and one context).
template <int MODE, int MT>
static bool attn_tc_smem_ready() {
    static const bool ok = [] {
        const bool r = cudaFuncSetAttribute(attn_k3v3_global_verify_tc_kernel<kTcvW, kTcvLead, MODE, 0, MT>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            tcv_smem_bytes(kTcvW, kTcvLead, MT)) == cudaSuccess;
        if (!r) std::fprintf(stderr, "ink4060: INK4060_ATTN_TC_DECODE: no shared memory for the tensor-core verify kernel, the fp32 kernels stay in use\n");
        return r;
    }();
    return ok;
}
// n-tile kernel (attn_k3v3_global_verify_tcn_kernel): the same output bits as the kernels above with fewer HMMA.
// INK4060_ATTN_TC_NTILE=<mask> selects the row classes that use it when the tensor-core path is on: bit 0 = launches
// of 6..8 rows (3 n-tiles in place of 2 row tiles), bit 1 = launches of 1..2 rows and the decode step (1 n-tile in
// place of 1 row tile), bit 2 = launches of 3..5 rows (2 n-tiles; the same HMMA count as the row-tile kernel).
// Default kAttnTcNtileDefault; 0 = the row-tile kernels of 10c for all row counts. The row class of a fused launch
// is that of its largest stream. set_attn_tc_ntile_override: negative = environment, else the mask. A captured CUDA
// graph keeps the selection of its capture. attn_tc_ntile_launches() counts the launches of the n-tile kernel
// (they are also counted in attn_tc_decode_launches()).
static std::atomic<int> g_attn_tc_ntile_override{-1};
static std::atomic<uint64_t> g_attn_tc_ntile_launches{0};
void set_attn_tc_ntile_override(int mask) { g_attn_tc_ntile_override.store(mask); }
uint64_t attn_tc_ntile_launches() { return g_attn_tc_ntile_launches.load(); }
int attn_tc_ntile_mask() {
    static const int env = [] {
        const char* e = std::getenv("INK4060_ATTN_TC_NTILE");
        return e ? std::atoi(e) : kAttnTcNtileDefault;
    }();
    const int ov = g_attn_tc_ntile_override.load(std::memory_order_relaxed);
    const int v = ov < 0 ? env : ov;
    return v > 0 ? (v & 7) : 0;
}
// Fetch lead of the n-tile kernel in tiles (it does not change the output bits). The kernels with 1 and 3 n-tiles
// are faster with 1 tile (3 n-tiles at 72K: 0.383 against 0.408 ms; the kernel is not fetch-bound), the kernel with
// 2 n-tiles with 2 at 72K.
#define INK_TCN_LEAD(NT) ((NT) == 2 ? kTcvLead : 1)
template <int MODE, int NT>
static bool attn_tcn_smem_ready() {
    static const bool ok = cudaFuncSetAttribute(attn_k3v3_global_verify_tcn_kernel<kTcvW, INK_TCN_LEAD(NT), MODE, 0, NT>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                tcn_smem_bytes(kTcvW, INK_TCN_LEAD(NT), NT)) == cudaSuccess;
    return ok;
}
// Start-up self-check of the n-tile kernel. PTX does not say that an mma result is independent of the operand that
// holds each factor, so the bit equality of the two kernel families is a property of the device and the driver.
// Before the first n-tile launch of a selection, fixed inputs (2 KV heads, 600 keys, plain and masked tiles, rel
// table) run through the row-tile kernel and the n-tile kernel with 8, 5 and 2 rows (3, 2, 1 n-tiles), on a stream
// of their own. All split entries must have the same bits. If not (or on any CUDA error), the selection keeps the
// row-tile kernels for the life of the process, one stderr line is printed, and each launch that the mask gave to
// the n-tile kernel is counted in attn_tc_ntile_selfcheck_fallbacks(). set_attn_tc_ntile_selfcheck_override:
// 0 = act as if the check failed (tests), negative = the real result. attn_tc_ntile_selfcheck_ms(): wall time of
// the last check that ran (about the cost of 6 small launches and 3 small copies).
static std::atomic<uint64_t> g_attn_tc_ntile_fallbacks{0};
static std::atomic<int> g_attn_tc_ntile_selfcheck_override{-1};
static std::atomic<float> g_attn_tc_ntile_selfcheck_ms{0.0f};
uint64_t attn_tc_ntile_selfcheck_fallbacks() { return g_attn_tc_ntile_fallbacks.load(); }
void set_attn_tc_ntile_selfcheck_override(int v) { g_attn_tc_ntile_selfcheck_override.store(v); }
float attn_tc_ntile_selfcheck_ms() { return g_attn_tc_ntile_selfcheck_ms.load(); }
// perturb (tests only): the n-tile launches run one position earlier, so the comparison must fail.
template <int MODE>
static bool attn_tcn_selfcheck_run(bool perturb) {
    constexpr int kKvh = 2, kHeads = 6, kRext = 64, kP = 600, kRows = 8;
    constexpr size_t kTok = static_cast<size_t>(kKvh) * 104;
    constexpr int kBlocks = (kP + kRows + 15) / 16 + 1;
    constexpr size_t kSlab = static_cast<size_t>(kBlocks) * 16 * kTok;
    constexpr size_t kQ = static_cast<size_t>(kRows) * kHeads * 128, kQs = static_cast<size_t>(kHeads) * 128;
    constexpr size_t kRel = static_cast<size_t>(kRows) * kHeads * kRext;
    constexpr size_t kPo = static_cast<size_t>(kRows) * kHeads * kAttnMaxSplits * 128 * sizeof(float);
    constexpr size_t kMl = static_cast<size_t>(kRows) * kHeads * kAttnMaxSplits * sizeof(float2);
    const auto t0 = std::chrono::steady_clock::now();
    if (!attn_tc_smem_ready<MODE, 1>() || !attn_tc_smem_ready<MODE, 2>() || !attn_tcn_smem_ready<MODE, 1>() ||
        !attn_tcn_smem_ready<MODE, 2>() || !attn_tcn_smem_ready<MODE, 3>()) {
        return false;
    }
    // Fixed inputs from a 64-bit mix: all code bytes, E4M3 scale bytes 40..66 (some 0), BF16 words with bounded
    // exponents (Q about 2^-4..2^3, scale 1..2, rel about 2^-3..1).
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto rnd = [&st]() {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t x = st;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return static_cast<uint32_t>((x ^ (x >> 31)) >> 16);
    };
    auto bf = [&rnd](uint32_t e_lo, uint32_t e_n, bool sign) {
        const uint32_t r = rnd();
        return static_cast<uint16_t>(((sign ? (r >> 30) & 1u : 0u) << 15) | ((e_lo + (r >> 8) % e_n) << 7) | (r & 127u));
    };
    std::vector<uint8_t> h_slab(kSlab);
    for (size_t i = 0; i < kSlab; ++i) {
        const uint32_t r = rnd();
        h_slab[i] = (i % kTok >= static_cast<size_t>(kKvh) * 96) ? static_cast<uint8_t>((r % 41u == 0) ? 0u : 40u + (r >> 8) % 27u)
                                                                 : static_cast<uint8_t>(r);
    }
    std::vector<uint16_t> h_w(kQ + kQs + kRel);
    for (size_t i = 0; i < kQ; ++i) h_w[i] = bf(123u, 8u, true);
    for (size_t i = 0; i < kQs; ++i) h_w[kQ + i] = bf(127u, 1u, false);
    for (size_t i = 0; i < kRel; ++i) h_w[kQ + kQs + i] = bf(124u, 3u, true);
    std::vector<int32_t> h_bt(kBlocks);
    for (int i = 0; i < kBlocks; ++i) h_bt[i] = kBlocks - 1 - i;
    static_assert(sizeof(__nv_bfloat16) == 2, "BF16 words");
    const size_t o_w = (kSlab + 15) & ~static_cast<size_t>(15), o_bt = o_w + ((h_w.size() * 2 + 15) & ~static_cast<size_t>(15));
    const size_t o_po = o_bt + ((static_cast<size_t>(kBlocks) * 4 + 15) & ~static_cast<size_t>(15)), o_ml = o_po + 2 * kPo;
    const size_t total = o_ml + 2 * kMl;
    uint8_t* d = nullptr;
    cudaStream_t cs = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d), total) != cudaSuccess) return false;
    if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) {
        cudaFree(d);
        return false;
    }
    bool ok = cudaMemcpyAsync(d, h_slab.data(), kSlab, cudaMemcpyHostToDevice, cs) == cudaSuccess &&
              cudaMemcpyAsync(d + o_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice, cs) == cudaSuccess &&
              cudaMemcpyAsync(d + o_bt, h_bt.data(), static_cast<size_t>(kBlocks) * 4, cudaMemcpyHostToDevice, cs) == cudaSuccess;
    const __nv_bfloat16* const d_q = reinterpret_cast<const __nv_bfloat16*>(d + o_w);
    std::vector<uint8_t> h_out(2 * (kPo + kMl));
    const dim3 grid(kKvh, kAttnTcSplits, 1);
    for (int rows : {8, 5, 2}) {
        if (!ok) break;
        ok = cudaMemsetAsync(d + o_po, 0, 2 * (kPo + kMl), cs) == cudaSuccess;
        for (int fam = 0; fam < 2 && ok; ++fam) {
            AttnTcVerifyArgs a{};
            a.s[0] = AttnTcVerifyStream{d_q, d_q + kQ + kQs, reinterpret_cast<const int32_t*>(d + o_bt),
                                        reinterpret_cast<float*>(d + o_po + fam * kPo), reinterpret_cast<float2*>(d + o_ml + fam * kMl),
                                        nullptr, (fam == 1 && perturb) ? kP - 1 : kP, rows};
#define INK_TCN_CHECK(KERNEL, T, SMEM, LEAD)                                                                        \
    KERNEL<kTcvW, LEAD, MODE, 0, T><<<grid, kTcvW * 32, SMEM(kTcvW, LEAD, T), cs>>>(                                \
        a, d_q + kQ, d, kAttnTcSplits, 0, 1, kHeads, kKvh, kRext, 22.627417f, 64.0f, 0.1f)
            if (fam == 0) {
                if (rows > kAttnTcTileRows) INK_TCN_CHECK(attn_k3v3_global_verify_tc_kernel, 2, tcv_smem_bytes, kTcvLead);
                else INK_TCN_CHECK(attn_k3v3_global_verify_tc_kernel, 1, tcv_smem_bytes, kTcvLead);
            } else if (rows > kAttnTcTileRows) {
                INK_TCN_CHECK(attn_k3v3_global_verify_tcn_kernel, 3, tcn_smem_bytes, INK_TCN_LEAD(3));
            } else if (rows > 2) {
                INK_TCN_CHECK(attn_k3v3_global_verify_tcn_kernel, 2, tcn_smem_bytes, INK_TCN_LEAD(2));
            } else {
                INK_TCN_CHECK(attn_k3v3_global_verify_tcn_kernel, 1, tcn_smem_bytes, INK_TCN_LEAD(1));
            }
#undef INK_TCN_CHECK
        }
        ok = ok && cudaMemcpyAsync(h_out.data(), d + o_po, 2 * (kPo + kMl), cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
             cudaStreamSynchronize(cs) == cudaSuccess;
        if (!ok) break;
        // family 0 = row-tile kernel, family 1 = n-tile kernel; the row-tile result must not be all zero
        bool any = false;
        for (size_t i = 0; i < kPo && !any; ++i) any = h_out[i] != 0;
        ok = any && std::memcmp(h_out.data(), h_out.data() + kPo, kPo) == 0 &&
             std::memcmp(h_out.data() + 2 * kPo, h_out.data() + 2 * kPo + kMl, kMl) == 0;
    }
    cudaStreamDestroy(cs);
    cudaFree(d);
    g_attn_tc_ntile_selfcheck_ms.store(std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return ok;
}
// The check on a thread of its own: the first n-tile launch can be inside a CUDA graph capture of the calling
// thread (thread-local capture mode, as the engine uses it), and synchronizing calls of that thread would end the
// capture with an error. False also when the thread or a CUDA call fails.
template <int MODE>
static bool attn_tcn_selfcheck_threaded(bool perturb) {
    int dev = 0;
    bool r = false;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    try {
        std::thread th([&r, dev, perturb] { r = cudaSetDevice(dev) == cudaSuccess && attn_tcn_selfcheck_run<MODE>(perturb); });
        th.join();
    } catch (...) {
        return false;
    }
    return r;
}
template <int MODE>
static bool attn_tcn_selfcheck() {
    static const bool ok = [] {
        const bool r = attn_tcn_selfcheck_threaded<MODE>(false);
        if (!r) {
            std::fprintf(stderr, "ink4060: INK4060_ATTN_TC_NTILE: the self-check of the n-tile kernel failed (selection %d), the row-tile kernels stay in use\n", 2 * MODE + 1);
        }
        return r;
    }();
    return ok;
}
static bool attn_tcn_selfcheck_ok(int mode) {
    if (g_attn_tc_ntile_selfcheck_override.load(std::memory_order_relaxed) == 0) return false;
    switch (mode >> 1) {
        case 0: return attn_tcn_selfcheck<0>();
        case 1: return attn_tcn_selfcheck<1>();
        case 2: return attn_tcn_selfcheck<2>();
        default: return attn_tcn_selfcheck<3>();
    }
}
// Runs the self-check of a selection (1, 3, 5, 7) now, without the cached result: for a call at model load (outside
// a time-critical path) and for tests. perturb = true must give false.
bool attn_tc_ntile_selfcheck_probe(int selection, bool perturb) {
    switch ((selection & 7) >> 1) {
        case 0: return attn_tcn_selfcheck_threaded<0>(perturb);
        case 1: return attn_tcn_selfcheck_threaded<1>(perturb);
        case 2: return attn_tcn_selfcheck_threaded<2>(perturb);
        default: return attn_tcn_selfcheck_threaded<3>(perturb);
    }
}
static std::atomic<int> g_attn_tc_ntile_startup_state{0};
int attn_tc_ntile_selfcheck_state() { return g_attn_tc_ntile_startup_state.load(); }
int attn_tc_ntile_startup_check() {
    const int mode = attn_tc_decode_mode();
    int state = 0;
    if (mode != 0 && (attn_tc_ntile_mask() & 7) != 0) state = attn_tcn_selfcheck_ok(mode) ? 1 : -1;
    g_attn_tc_ntile_startup_state.store(state);
    return state;
}
// Launches the n-tile kernel with nt n-tiles (8 nt q vectors per KV head). False: the device refuses its shared
// memory and nothing was launched (the caller then takes the row-tile kernel, which gives the same bits).
static bool attn_tcn_launch(const AttnTcVerifyArgs& a, const dim3& grid, int mode, int nt, const __nv_bfloat16* q_scale,
                            const uint8_t* slab, int visit_idx, int num_global_visits, int heads, int kv_heads,
                            int rel_extent, float qk_clip, float floor_pos, float alpha, cudaStream_t stream) {
#define INK_TCN_LAUNCH(MODE, NT)                                                                                     \
    if (!attn_tcn_smem_ready<MODE, NT>()) return false;                                                              \
    attn_k3v3_global_verify_tcn_kernel<kTcvW, INK_TCN_LEAD(NT), MODE, 0, NT><<<grid, kTcvW * 32, tcn_smem_bytes(kTcvW, INK_TCN_LEAD(NT), NT), stream>>>( \
        a, q_scale, slab, kAttnTcSplits, visit_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha)
    switch ((mode >> 1) * 3 + nt - 1) {
        case 0: INK_TCN_LAUNCH(0, 1); break;
        case 1: INK_TCN_LAUNCH(0, 2); break;
        case 2: INK_TCN_LAUNCH(0, 3); break;
        case 3: INK_TCN_LAUNCH(1, 1); break;
        case 4: INK_TCN_LAUNCH(1, 2); break;
        case 5: INK_TCN_LAUNCH(1, 3); break;
        case 6: INK_TCN_LAUNCH(2, 1); break;
        case 7: INK_TCN_LAUNCH(2, 2); break;
        case 8: INK_TCN_LAUNCH(2, 3); break;
        case 9: INK_TCN_LAUNCH(3, 1); break;
        case 10: INK_TCN_LAUNCH(3, 2); break;
        default: INK_TCN_LAUNCH(3, 3); break;
    }
#undef INK_TCN_LAUNCH
    return true;
}
// Launches the kernel for num_streams streams (grid z), 1..kAttnTcMaxRows rows each. mode = attn_tc_decode_mode()
// != 0. The kernel with two mma row tiles runs when a stream has more than kAttnTcTileRows rows; each row has the
// same bits in both kernels. False: no launch (when the device refuses the shared memory of one of the two
// kernels, both are off, so that the arithmetic never depends on the row count). The n-tile kernel takes the
// launch when attn_tc_ntile_mask() selects the row class; it has the same bits, so it does not change this rule.
static bool attn_tc_launch(const AttnTcVerifyArgs& a, int num_streams, int mode, const __nv_bfloat16* q_scale,
                           const uint8_t* slab, int visit_idx, int num_global_visits, int heads, int kv_heads,
                           int rel_extent, float qk_clip, float floor_pos, float alpha, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>(kAttnTcSplits), static_cast<unsigned>(num_streams));
    int max_rows = 0;
    for (int s = 0; s < num_streams; ++s) max_rows = a.s[s].rows > max_rows ? a.s[s].rows : max_rows;
    const int two_tiles = max_rows > kAttnTcTileRows ? 1 : 0;
    bool tiles_ready = false;   // the rule above holds with the n-tile kernel too: first the two row-tile kernels
    switch (mode >> 1) {
        case 0: tiles_ready = attn_tc_smem_ready<0, 1>() && attn_tc_smem_ready<0, 2>(); break;
        case 1: tiles_ready = attn_tc_smem_ready<1, 1>() && attn_tc_smem_ready<1, 2>(); break;
        case 2: tiles_ready = attn_tc_smem_ready<2, 1>() && attn_tc_smem_ready<2, 2>(); break;
        default: tiles_ready = attn_tc_smem_ready<3, 1>() && attn_tc_smem_ready<3, 2>(); break;
    }
    if (!tiles_ready) return false;
    const int nt = (max_rows * 3 + 7) / 8;   // n-tiles for the q vectors of the largest stream: 1, 2, 3
    const int nt_bit = nt == 3 ? 1 : nt == 1 ? 2 : 4;
    if ((attn_tc_ntile_mask() & nt_bit) != 0) {
        if (!attn_tcn_selfcheck_ok(mode)) {
            g_attn_tc_ntile_fallbacks.fetch_add(1);   // the row-tile kernel below takes the launch
        } else if (attn_tcn_launch(a, grid, mode, nt, q_scale, slab, visit_idx, num_global_visits, heads, kv_heads,
                                   rel_extent, qk_clip, floor_pos, alpha, stream)) {
            g_attn_tc_ntile_launches.fetch_add(1);
            g_attn_tc_launches.fetch_add(1);
            return true;
        }
    }
#define INK_TCV_LAUNCH(MODE, MT)                                                                                     \
    if (!attn_tc_smem_ready<MODE, 1>() || !attn_tc_smem_ready<MODE, 2>()) return false;                              \
    attn_k3v3_global_verify_tc_kernel<kTcvW, kTcvLead, MODE, 0, MT><<<grid, kTcvW * 32, tcv_smem_bytes(kTcvW, kTcvLead, MT), stream>>>( \
        a, q_scale, slab, kAttnTcSplits, visit_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha)
    switch ((mode >> 1) + 4 * two_tiles) {
        case 0: INK_TCV_LAUNCH(0, 1); break;
        case 1: INK_TCV_LAUNCH(1, 1); break;
        case 2: INK_TCV_LAUNCH(2, 1); break;
        case 3: INK_TCV_LAUNCH(3, 1); break;
        case 4: INK_TCV_LAUNCH(0, 2); break;
        case 5: INK_TCV_LAUNCH(1, 2); break;
        case 6: INK_TCV_LAUNCH(2, 2); break;
        default: INK_TCV_LAUNCH(3, 2); break;
    }
#undef INK_TCV_LAUNCH
    g_attn_tc_launches.fetch_add(1);
    return true;
}

void launch_paged_attn_k8v4_decode_meta(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* rel_tab,
    const __nv_bfloat16* sink, const __nv_bfloat16* gate,
    const uint8_t* global_kv_slab, const int32_t* block_table, const DecodeStepMeta* d_meta,
    float* part_o, float2* part_ml, __nv_bfloat16* out,
    int global_visit_idx, int num_global_visits, int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, cudaStream_t stream,
    const uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4) {
    const int num_splits = kAttnMaxSplits;
    const int G = heads / kv_heads;
    dim3 grid(kv_heads, num_splits);
    // Tensor-core path (off by default, other output bits): the decode step as a 1-row verify launch at the
    // position d_meta->pos (the caller keeps seq_len == pos + 1). Same kernel instance, same arguments and same
    // merge kernel as launch_attn_k8v4_global_verify_split with rows == 1 and d_meta: same output bits.
    if (const int tc_mode = attn_tc_decode_mode();
        tc_mode != 0 && attn_fast_ok(heads, kv_heads, kv_is_k4v4, global_kv_slab, host_kv_slab)) {
        AttnTcVerifyArgs ta{};
        ta.s[0] = AttnTcVerifyStream{q_raw, rel_tab, block_table, part_o, part_ml, d_meta, 0, 1};
        if (attn_tc_launch(ta, 1, tc_mode, q_scale, global_kv_slab, global_visit_idx, num_global_visits, heads, kv_heads,
                           rel_extent, qk_clip, floor_pos, alpha, stream)) {
            dim3 tc_mgrid(static_cast<unsigned>(heads), 1u);
            attn_k8v4_global_verify_merge_kernel<<<tc_mgrid, 128, 0, stream>>>(part_o, part_ml, sink, gate, out, heads,
                                                                           kAttnTcSplits);
            return;
        }
    }
    if (attn_fast_ok(heads, kv_heads, kv_is_k4v4, global_kv_slab, host_kv_slab)) {
        g_attn_fast_launches.fetch_add(1);
        attn_k3v3_global_decode_fast_kernel<<<grid, 64, 0, stream>>>(
            q_raw, q_scale, rel_tab, global_kv_slab, block_table, d_meta, part_o, part_ml,
            num_splits, global_visit_idx, num_global_visits, kv_heads, rel_extent, qk_clip, floor_pos, alpha);
    } else if (G == 3) {
        attn_k8v4_decode_meta_kernel<true, 3><<<grid, 128, 0, stream>>>(
            q_raw, q_scale, rel_tab, global_kv_slab, host_kv_slab, vram_blocks, block_table, d_meta, part_o, part_ml,
            num_splits, global_visit_idx, num_global_visits, 0, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
    } else if (G == 2) {
        attn_k8v4_decode_meta_kernel<true, 2><<<grid, 128, 0, stream>>>(
            q_raw, q_scale, rel_tab, global_kv_slab, host_kv_slab, vram_blocks, block_table, d_meta, part_o, part_ml,
            num_splits, global_visit_idx, num_global_visits, 0, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
    } else {
        attn_k8v4_decode_meta_kernel<true, 1><<<grid, 128, 0, stream>>>(
            q_raw, q_scale, rel_tab, global_kv_slab, host_kv_slab, vram_blocks, block_table, d_meta, part_o, part_ml,
            num_splits, global_visit_idx, num_global_visits, 0, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
    }
    attn_k8v4_merge_meta_kernel<<<heads, 128, 0, stream>>>(part_o, part_ml, sink, gate, out, num_splits);
}

void launch_swa_attn_k8v4_decode_meta(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* rel_tab,
    const __nv_bfloat16* sink, const __nv_bfloat16* gate,
    const uint8_t* swa_rings_vram, const DecodeStepMeta* d_meta,
    float* part_o, float2* part_ml, __nv_bfloat16* out,
    int local_visit_idx, int window, int heads, int kv_heads, int rel_extent,
    float qk_clip, cudaStream_t stream, int kv_is_k4v4) {
    const int num_splits = 8;
    const int G = heads / kv_heads;
    dim3 grid(kv_heads, num_splits);
    if (G == 3) {
        attn_k8v4_decode_meta_kernel<false, 3><<<grid, 128, 0, stream>>>(
            q_raw, q_scale, rel_tab, swa_rings_vram, nullptr, 0, nullptr, d_meta, part_o, part_ml,
            num_splits, local_visit_idx, 0, window, kv_heads, rel_extent, qk_clip, 8192.0f, 0.0f, kv_is_k4v4);
    } else if (G == 2) {
        attn_k8v4_decode_meta_kernel<false, 2><<<grid, 128, 0, stream>>>(
            q_raw, q_scale, rel_tab, swa_rings_vram, nullptr, 0, nullptr, d_meta, part_o, part_ml,
            num_splits, local_visit_idx, 0, window, kv_heads, rel_extent, qk_clip, 8192.0f, 0.0f, kv_is_k4v4);
    } else {
        attn_k8v4_decode_meta_kernel<false, 1><<<grid, 128, 0, stream>>>(
            q_raw, q_scale, rel_tab, swa_rings_vram, nullptr, 0, nullptr, d_meta, part_o, part_ml,
            num_splits, local_visit_idx, 0, window, kv_heads, rel_extent, qk_clip, 8192.0f, 0.0f, kv_is_k4v4);
    }
    attn_k8v4_merge_meta_kernel<<<heads, 128, 0, stream>>>(part_o, part_ml, sink, gate, out, num_splits);
}

void launch_attn_k8v4_global_verify_split(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* rel_tab,
    const __nv_bfloat16* sink, const __nv_bfloat16* gate,
    const uint8_t* global_kv_slab, const int32_t* block_table,
    float* part_o, float2* part_ml, __nv_bfloat16* out,
    int pos0, int rows, int global_visit_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent, float qk_clip, float floor_pos, float alpha,
    cudaStream_t stream,
    const uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4,
    const DecodeStepMeta* d_meta) {
    if (rows <= 0) return;
    int num_splits = kAttnMaxSplits;
    if (!d_meta) {
        const int total_keys = pos0 + rows;
        num_splits = (total_keys + 255) / 256;
        if (num_splits < 1) num_splits = 1;
        if (num_splits > kAttnMaxSplits) num_splits = kAttnMaxSplits;
    }
    const int G = heads / kv_heads;
    dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>(num_splits));
    // Tensor-core path (on by default, other output bits than the FP32 kernels): see attn_tc_decode_mode.
    if (const int tc_mode = attn_tc_decode_mode();
        tc_mode != 0 && rows <= kAttnTcMaxRows && attn_fast_ok(heads, kv_heads, kv_is_k4v4, global_kv_slab, host_kv_slab)) {
        AttnTcVerifyArgs ta{};
        ta.s[0] = AttnTcVerifyStream{q_raw, rel_tab, block_table, part_o, part_ml, d_meta, pos0, rows};
        if (attn_tc_launch(ta, 1, tc_mode, q_scale, global_kv_slab, global_visit_idx, num_global_visits, heads, kv_heads,
                           rel_extent, qk_clip, floor_pos, alpha, stream)) {
            dim3 tc_mgrid(static_cast<unsigned>(heads), static_cast<unsigned>(rows));
            attn_k8v4_global_verify_merge_kernel<<<tc_mgrid, 128, 0, stream>>>(part_o, part_ml, sink, gate, out, heads,
                                                                           kAttnTcSplits);
            return;
        }
    }
    if (rows == 1 && attn_fast_ok(heads, kv_heads, kv_is_k4v4, global_kv_slab, host_kv_slab)) {
        g_attn_fast_launches.fetch_add(1);
        attn_k3v3_global_verify1_fast_kernel<<<grid, 256, fa_smem_bytes(), stream>>>(
            q_raw, q_scale, rel_tab, global_kv_slab, block_table, part_o, part_ml, pos0, num_splits,
            global_visit_idx, num_global_visits, kv_heads, rel_extent, qk_clip, floor_pos, alpha, d_meta);
    } else if (rows >= 2 && rows <= 8 && attn_fast_ok(heads, kv_heads, kv_is_k4v4, global_kv_slab, host_kv_slab)) {
        g_attn_fast_launches.fetch_add(1);
#define INK_FR_LAUNCH(NT, NB)                                                                                        \
    attn_k3v3_global_verify_rows_fast_kernel<NT, NB><<<grid, NT, fr_smem_bytes(rows), stream>>>(                     \
        q_raw, q_scale, rel_tab, global_kv_slab, block_table, part_o, part_ml, pos0, rows, num_splits,               \
        global_visit_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, d_meta)
        switch (rows) {   // NT = 32 * (rows + 2 * ((rows + 3) / 4))
            case 2: INK_FR_LAUNCH(128, 4); break;
            case 3: INK_FR_LAUNCH(160, 4); break;
            case 4: INK_FR_LAUNCH(192, 4); break;
            case 5: INK_FR_LAUNCH(288, 2); break;
            case 6: INK_FR_LAUNCH(320, 2); break;
            case 7: INK_FR_LAUNCH(352, 2); break;
            default: INK_FR_LAUNCH(384, 2); break;
        }
#undef INK_FR_LAUNCH
    } else if (G == 3) {
        attn_k8v4_global_verify_split_kernel<3><<<grid, 256, 0, stream>>>(
            q_raw, q_scale, rel_tab, global_kv_slab, host_kv_slab, vram_blocks, block_table, part_o, part_ml,
            pos0, rows, num_splits, global_visit_idx, num_global_visits,
            heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4, d_meta);
    } else if (G == 2) {
        attn_k8v4_global_verify_split_kernel<2><<<grid, 256, 0, stream>>>(
            q_raw, q_scale, rel_tab, global_kv_slab, host_kv_slab, vram_blocks, block_table, part_o, part_ml,
            pos0, rows, num_splits, global_visit_idx, num_global_visits,
            heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4, d_meta);
    } else {
        attn_k8v4_global_verify_split_kernel<1><<<grid, 256, 0, stream>>>(
            q_raw, q_scale, rel_tab, global_kv_slab, host_kv_slab, vram_blocks, block_table, part_o, part_ml,
            pos0, rows, num_splits, global_visit_idx, num_global_visits,
            heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4, d_meta);
    }
    dim3 mgrid(static_cast<unsigned>(heads), static_cast<unsigned>(rows));
    attn_k8v4_global_verify_merge_kernel<<<mgrid, 128, 0, stream>>>(part_o, part_ml, sink, gate, out, heads, num_splits);
}

bool launch_attn_k3v3_global_verify_tc_multi(
    const AttnTcVerifyArgs& a, const AttnTcVerifyOut* outs, int num_streams,
    const __nv_bfloat16* q_scale, const uint8_t* global_kv_slab,
    int global_visit_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent, float qk_clip, float floor_pos, float alpha,
    cudaStream_t stream,
    const uint8_t* host_kv_slab, int kv_is_k4v4) {
    const int mode = attn_tc_decode_mode();
    if (mode == 0 || num_streams < 1 || num_streams > 4 ||
        !attn_fast_ok(heads, kv_heads, kv_is_k4v4, global_kv_slab, host_kv_slab)) {
        return false;
    }
    for (int s = 0; s < num_streams; ++s) {
        if (a.s[s].rows < 1 || a.s[s].rows > kAttnTcMaxRows) return false;
    }
    if (!attn_tc_launch(a, num_streams, mode, q_scale, global_kv_slab, global_visit_idx, num_global_visits, heads,
                        kv_heads, rel_extent, qk_clip, floor_pos, alpha, stream)) {
        return false;
    }
    for (int s = 0; s < num_streams; ++s) {
        const dim3 mgrid(static_cast<unsigned>(heads), static_cast<unsigned>(a.s[s].rows));
        attn_k8v4_global_verify_merge_kernel<<<mgrid, 128, 0, stream>>>(a.s[s].part_o, a.s[s].part_ml, outs[s].sink,
                                                                        outs[s].gate, outs[s].out, heads, kAttnTcSplits);
    }
    return true;
}

// =============================================================================
// Decode-round fast paths (perf/decfix). Each one gives the output bits of the reference launch that it
// replaces (same fp32 operations in the same order for every output element); tests/test_decfix_round.cu
// compares them with the reference launches. INK4060_DECFIX=<bit mask> selects them at start (default: all,
// 0 = reference paths only); set_decfix_override() switches at run time (a captured CUDA graph keeps the
// selection of its capture). decfix_launches(bit index) counts the launches of each fast path.
// =============================================================================
static std::atomic<int> g_decfix_override{-1};
static std::atomic<uint64_t> g_decfix_launches[kDecfixNumBits];
void set_decfix_override(int mask) { g_decfix_override.store(mask); }
uint64_t decfix_launches(int bit_index) {
    return (bit_index >= 0 && bit_index < kDecfixNumBits) ? g_decfix_launches[bit_index].load() : 0;
}
static int decfix_env_int(const char* name, int def) {
    const char* e = std::getenv(name);
    return (e && e[0]) ? std::atoi(e) : def;
}
bool decfix_on(int bit) {
    if (reference_kernels_forced()) return false;
    static const int env_mask = decfix_env_int("INK4060_DECFIX", (1 << kDecfixNumBits) - 1);
    const int ov = g_decfix_override.load(std::memory_order_relaxed);
    return (((ov < 0) ? env_mask : ov) & bit) != 0;
}
static void decfix_count(int bit) {
    int idx = 0;
    while ((1 << idx) != bit) ++idx;
    g_decfix_launches[idx].fetch_add(1, std::memory_order_relaxed);
}

// ---- Global KV write and SWA ring commit of all verify streams in one launch each (fewer launches) ----
__global__ void __launch_bounds__(32) kv_write_paged_k8v4_multi_kernel(
    KvWriteMultiArgs a, uint8_t* __restrict__ global_kv_slab, uint8_t* __restrict__ host_kv_slab, int32_t vram_blocks,
    int global_visit_idx, int num_global_visits, int kv_heads, float qk_clip, float eps, int k4v4) {
    const int s = static_cast<int>(blockIdx.z);
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (h >= kv_heads || row >= a.rows[s]) return;

    const int pos = (a.meta[s] ? a.meta[s]->pos : a.pos0[s]) + row;
    const int blk_idx = pos >> 4;
    const int tok_in_blk = pos & 15;
    const int32_t phys_blk = a.block_table[s][blk_idx];
    const size_t tok_bytes = kv_tok_bytes(k4v4, true, kv_heads);
    const size_t visit_stride = 16ULL * tok_bytes;

    uint8_t* tok_ptr = global_kv_tok_ptr_rw(
        global_kv_slab, host_kv_slab, vram_blocks, phys_blk,
        global_visit_idx, num_global_visits, tok_in_blk, visit_stride, tok_bytes);

    const size_t row_off = static_cast<size_t>(row) * kv_heads * 128;
    if (k4v4 & 2) {
        write_k3v3_token_head(a.k_raw[s] + row_off, a.v_raw[s] + row_off, tok_ptr, h, kv_heads, qk_clip, eps);
    } else {
        write_k8v4_token_head(a.k_raw[s] + row_off, a.v_raw[s] + row_off, tok_ptr, h, kv_heads, qk_clip, eps, k4v4);
    }
}

bool launch_kv_write_paged_k8v4_multi(
    const KvWriteMultiArgs& a, int num_streams, uint8_t* global_kv_slab, uint8_t* host_kv_slab, int32_t vram_blocks,
    int global_visit_idx, int num_global_visits, int kv_heads, float qk_clip, float eps, int kv_is_k4v4,
    cudaStream_t stream) {
    if (!decfix_on(kDecfixKvMulti) || num_streams < 1 || num_streams > 4) return false;
    int max_rows = 0;
    for (int s = 0; s < num_streams; ++s) max_rows = (a.rows[s] > max_rows) ? a.rows[s] : max_rows;
    if (max_rows <= 0) return true;
    decfix_count(kDecfixKvMulti);
    dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>(max_rows), static_cast<unsigned>(num_streams));
    kv_write_paged_k8v4_multi_kernel<<<grid, 32, 0, stream>>>(
        a, global_kv_slab, host_kv_slab, vram_blocks, global_visit_idx, num_global_visits, kv_heads, qk_clip, eps,
        kv_is_k4v4);
    return true;
}

__global__ void __launch_bounds__(128) swa_commit_chunk_k8v4_multi_kernel(
    SwaCommitMultiArgs a, int local_visit_idx, int window, int kv_heads, int k4v4) {
    const int s = static_cast<int>(blockIdx.z);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= a.rows[s]) return;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((k4v4 & 1) ? 144 : 208);
    const int words = static_cast<int>(tok_bytes / 16);
    const int w = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (w >= words) return;
    const int eff_pos0 = a.meta[s] ? a.meta[s]->pos : a.pos0[s];
    const int slot = (eff_pos0 + r) % window;
    const uint4* src = reinterpret_cast<const uint4*>(a.chunk[s] + static_cast<size_t>(r) * tok_bytes);
    uint4* dst = reinterpret_cast<uint4*>(a.ring[s] + (static_cast<size_t>(local_visit_idx) * window + slot) * tok_bytes);
    dst[w] = src[w];
}

bool launch_swa_commit_chunk_k8v4_multi(
    const SwaCommitMultiArgs& a, int num_streams, int local_visit_idx, int window, int kv_heads, int kv_is_k4v4,
    cudaStream_t stream) {
    if (!decfix_on(kDecfixKvMulti) || num_streams < 1 || num_streams > 4) return false;
    int max_rows = 0;
    for (int s = 0; s < num_streams; ++s) {
        if (a.rows[s] > window) return false;   // the per-stream launcher keeps only the last `window` rows
        max_rows = (a.rows[s] > max_rows) ? a.rows[s] : max_rows;
    }
    if (max_rows <= 0) return true;
    decfix_count(kDecfixKvMulti);
    const int words = (kv_heads * ((kv_is_k4v4 & 1) ? 144 : 208)) / 16;
    dim3 grid(static_cast<unsigned>((words + 127) / 128), static_cast<unsigned>(max_rows), static_cast<unsigned>(num_streams));
    swa_commit_chunk_k8v4_multi_kernel<<<grid, 128, 0, stream>>>(a, local_visit_idx, window, kv_heads, kv_is_k4v4);
    return true;
}

// ---- Local (SWA ring + chunk) verify attention for k4v4 tokens (144 B per KV head): tile pipeline ----
// Reference: attn_k8v4_prefill_body<false, 3> (one warp per row runs the dot, the softmax and the output chain of
// 3 heads for every key, so a block is limited by the instruction rate of one warp: about 0.5 us per key).
// Here the work of a key is spread over warp roles, as in attn_k3v3_global_verify_rows_fast_kernel. Stages of
// tile n (kLfT keys): fetch (cp.async, raw token bytes of one KV head), decode K, dot, softmax terms, decode V,
// output chain; step k runs fetch(k + 2), decode K(k), dot(k - 1), softmax(k - 2), decode V(k - 2) and the
// chain of tile k - 3 between two barriers. A block has an SM almost to itself (KV heads x streams = 32 blocks on
// 34 SMs) and one warp issues only about one instruction per 7 cycles, so the step time is the time of the warp
// with the most work: the roles are spread over many warps. Warps (R = rows of the block, RP = row pairs):
//   SPLIT (R <= 4): 3 R chain warps (one per row and head, lanes = dims), 4 RP dot warps (a row pair, 2 keys),
//                   3 softmax warps, 1 fetch warp, 2 decode warps (K of tile k, V of tile k - 2);
//   else:           R chain warps (one per row, 3 heads), 2 RP dot warps (a row pair, 4 keys), 2 softmax warps,
//                   1 fetch warp, 2 decode warps.
// Bit identity with the reference, per (row, head): the q vector, every score (the xor 16 level of warp_sum is an
// add in registers, the xor 8, 4, 2, 1 levels are shuffles in the half-warp, then the rel term), the running
// maximum (fmaxf fold in key order), a = expf(m_prev - m) (1.0f when the maximum did not change: expf(+-0) is
// exactly 1.0f on the device, the test checks it), b = expf(score - m), l = l * a + b and o = fma(b, v, o * a)
// in key order (o * 1.0f == o), and the reference epilogue.
constexpr int kLfT = 8;                    // keys per tile
constexpr int kLfLead = 2;                 // fetch lead in tiles
constexpr int kLfRing = kLfLead + 3;       // raw tiles alive: k - 2 .. k + kLfLead
constexpr int kLfRawTok = 144;             // K codes 64, V codes 64, K scales 8, V scales 8
static_assert(kLfLead == 2, "the prologue and the cp.async.wait_group count are written for a lead of 2 tiles");
static size_t lf_smem_bytes(int rows, int ks = 128) {   // ks = row stride of the K / V tiles (floats)
    return 4ULL * 4 * kLfT * ks + static_cast<size_t>(kLfRing) * kLfT * kLfRawTok + 24ULL * kLfT * rows * 3 + 12ULL * rows * 3;
}
static int lf_threads(int rows, bool split) {
    const int rp = (rows + 1) / 2;
    return 32 * (split ? (3 * rows + 4 * rp + 3 + 3) : (rows + 2 * rp + 2 + 3));
}

// NT = max threads. Grid: x = KV head, y = row group (rpb rows), z = stream.
template <int NT, bool SPLIT>
__global__ void __launch_bounds__(NT, 1) attn_local_k4v4_verify_fast_kernel(
    AttnLocalMultiArgs a, const __nv_bfloat16* __restrict__ q_scale,
    int visit_sub_idx, int window, int heads, int kv_heads, int rel_extent, float qk_clip, int rpb) {
    constexpr int G = 3;
    constexpr int T = kLfT;
    extern __shared__ __align__(16) uint8_t lf_sm[];

    const int s = static_cast<int>(blockIdx.z);
    const int row_base = static_cast<int>(blockIdx.y) * rpb;
    if (row_base >= a.rows[s]) return;
    const int rows = min(rpb, a.rows[s] - row_base);   // rows of this block
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh = static_cast<int>(blockIdx.x);
    const int NQ = rows * G;
    const int RP = (rows + 1) / 2;
    constexpr int GC = SPLIT ? 1 : G;                       // heads per chain warp
    constexpr int DPP = SPLIT ? 4 : 2;                      // dot warps per row pair
    constexpr int KPD = T / DPP;                            // keys per dot warp and tile
    const int n_chain = SPLIT ? NQ : rows;                  // chain warps
    const int w_soft = n_chain + DPP * RP;                  // first softmax warp
    const int w_dk = static_cast<int>(blockDim.x >> 5) - 2; // decode warps: w_dk K of tile k, w_dk + 1 V of tile k - 2
    const int w_fetch = w_dk - 1;                           // fetch warp
    const int n_soft = w_fetch - w_soft;
    const bool is_acc = warp < n_chain;
    const bool is_dot = warp >= n_chain && warp < w_soft;
    const int hw = lane >> 4;
    const int li = lane & 15;
    const int pair = (warp - n_chain) / DPP;                // dot warps
    const int g_lo = SPLIT ? warp % G : 0;                  // first head of a chain warp
    const int row = is_acc ? (SPLIT ? warp / G : warp) : pair * 2 + hw;   // row of the chain warp or of the half-warp (dot)
    const bool row_ok = (is_acc || is_dot) && row < rows;

    const __nv_bfloat16* const q_raw = a.q_raw[s];
    const __nv_bfloat16* const rel_tab = a.rel_tab[s];
    const uint8_t* const ring = a.ring[s];
    const uint8_t* const chunk = a.chunk[s];
    const int stream_pos0 = a.meta[s] ? a.meta[s]->pos : a.pos0[s];   // keys >= stream_pos0 are in the chunk
    const int eff_pos0 = stream_pos0 + row_base;                      // position of the first row of the block
    const int k_lo = max(0, eff_pos0 - window + 1);
    const int k_hi = eff_pos0 + rows;
    const int ntiles = (k_hi - k_lo + T - 1) / T;
    const int pos = eff_pos0 + row;
    const int row_lo = max(0, pos - window + 1);

    float* const sKV = reinterpret_cast<float*>(lf_sm);                  // [tile parity][K, V][T][128]
    uint8_t* const sRaw = reinterpret_cast<uint8_t*>(sKV + 4 * T * 128); // [kLfRing][T][kLfRawTok]
    float* const sS = reinterpret_cast<float*>(sRaw + kLfRing * T * kLfRawTok);   // scores [tile parity][T][NQ]
    float2* const sAB = reinterpret_cast<float2*>(sS + 2 * T * NQ);      // (expf(m_prev - m), b) [tile parity][T][NQ]
    float* const sMc = reinterpret_cast<float*>(sAB + 2 * T * NQ);       // chain max after the tile [tile parity][NQ]
    float* const sMF = sMc + 2 * NQ;                                     // chain max [NQ]

    const size_t H = static_cast<size_t>(kv_heads);
    const size_t tok_bytes = H * 144;
    const float e0 = expf(0.0f);
    if (static_cast<int>(threadIdx.x) < NQ) sMF[threadIdx.x] = -INFINITY;

    // One register array for both roles (a warp is a dot warp or a chain warp, never both). Dot warps: q vectors
    // of the row, qa = reference lane li, qb = reference lane li + 16 (the reference code with lanes = dims, then
    // each lane keeps the values of its own row). Chain warps: qa = output accumulators of the 4 dims of the lane.
    float qa[G][4], qb[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int i = 0; i < 4; ++i) qa[g][i] = qb[g][i] = 0.0f;
    }
    if (is_dot) {
        const float attn_scale = rsqrtf(128.0f);
#pragma unroll 1
        for (int rr = 0; rr < 2; ++rr) {
            const int r = pair * 2 + rr;
            if (r >= rows) break;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int h = kvh * G + g;
                const __nv_bfloat16* qr = q_raw + (static_cast<size_t>(row_base + r) * heads + h) * 128;
                float qv[4];
                float q_ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qv[i] = bf_f(__ldg(qr + lane * 4 + i)) * bf_f(__ldg(q_scale + h * 128 + lane * 4 + i));
                    q_ss = __fmaf_rn(qv[i], qv[i], q_ss);
                }
                const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float qc = bf_round(qv[i] * q_fac);
                    qv[i] = qc * attn_scale;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float xa = __shfl_sync(0xffffffffu, qv[i], li);
                    const float xb = __shfl_sync(0xffffffffu, qv[i], li + 16);
                    if (hw == rr) {
                        qa[g][i] = xa;
                        qb[g][i] = xb;
                    }
                }
            }
        }
    }

    float l_w[GC];
#pragma unroll
    for (int gi = 0; gi < GC; ++gi) l_w[gi] = 0.0f;

    // fetch of tile n into ring slot rs (fetch warp): key lane >> 2, 3 pieces per lane
    const int fq = lane & 3;
    auto fetch = [&](int n, int rs) {
        const int t = lane >> 2;
        const int kp = k_lo + n * T + t;
        if (kp < k_hi) {
            const uint8_t* tok = (kp >= stream_pos0)
                                     ? chunk + static_cast<size_t>(kp - stream_pos0) * tok_bytes
                                     : ring + (static_cast<size_t>(visit_sub_idx) * window + (kp % window)) * tok_bytes;
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sRaw + (rs * T + t) * kLfRawTok));
            const uint8_t* src_k = tok + kvh * 64 + fq * 16;
            const uint8_t* src_v = tok + H * 72 + kvh * 64 + fq * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa + fq * 16), "l"(src_k) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa + 64 + fq * 16), "l"(src_v) : "memory");
            if (fq < 2) {
                const uint8_t* src_s = tok + H * (64 + 72 * fq) + kvh * 8;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(sa + 128 + fq * 8), "l"(src_s) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    // decode of K (which = 0) or V (which = 1) of tile n from ring slot rs, lanes = dims (dequant_kv4_lane, k4v4)
    const int g_idx = lane >> 3;
    auto decode = [&](int n, int rs, int which) {
        if (n < 0) return;
        for (int t = 0; t < T; ++t) {
            if (k_lo + n * T + t >= k_hi) break;
            const uint8_t* raw = sRaw + (rs * T + t) * kLfRawTok;
            const float sc = __half2float(*reinterpret_cast<const __half*>(raw + 128 + which * 8 + g_idx * 2));
            const uint32_t pack = *reinterpret_cast<const uint16_t*>(raw + which * 64 + lane * 2);
            float x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = static_cast<float>(static_cast<int>((pack >> (4 * i)) & 0xfu) - 8) * sc;
            }
            *reinterpret_cast<float4*>(sKV + (((n & 1) * 2 + which) * T + t) * 128 + lane * 4) = make_float4(x[0], x[1], x[2], x[3]);
        }
    };

    if (warp == w_fetch) {
        fetch(0, 0);
        fetch(1, 1);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    }
    __syncthreads();

    int rs_k = 0, rs_v = kLfRing - 2, rs_f = kLfLead;
    for (int k = 0; k < ntiles + 3; ++k) {
        if (is_acc) {
            // chain of tile k - 3 for the row of the warp, lanes = dims
            const int n = k - 3;
            if (n >= 0 && n < ntiles) {
                const int kt = k_lo + n * T;
                const int t_beg = max(0, row_lo - kt);
                const int t_end = min(min(T, k_hi - kt), pos - kt + 1);
                const float* vrow = sKV + ((n & 1) * 2 + 1) * T * 128 + lane * 4;
                const float2* ab = sAB + (n & 1) * T * NQ + row * G + g_lo;
                for (int t = t_beg; t < t_end; ++t) {
                    const float4 vv = *reinterpret_cast<const float4*>(vrow + t * 128);
#pragma unroll
                    for (int gi = 0; gi < GC; ++gi) {
                        const float2 e = ab[t * NQ + gi];
                        const float al = (l_w[gi] > 0.0f) ? e.x : 0.0f;
                        const float b = e.y;
                        l_w[gi] = l_w[gi] * al + b;
                        if (al == 1.0f) {
                            qa[gi][0] = __fmaf_rn(b, vv.x, qa[gi][0]);
                            qa[gi][1] = __fmaf_rn(b, vv.y, qa[gi][1]);
                            qa[gi][2] = __fmaf_rn(b, vv.z, qa[gi][2]);
                            qa[gi][3] = __fmaf_rn(b, vv.w, qa[gi][3]);
                        } else {
                            qa[gi][0] = __fmaf_rn(b, vv.x, qa[gi][0] * al);
                            qa[gi][1] = __fmaf_rn(b, vv.y, qa[gi][1] * al);
                            qa[gi][2] = __fmaf_rn(b, vv.z, qa[gi][2] * al);
                            qa[gi][3] = __fmaf_rn(b, vv.w, qa[gi][3] * al);
                        }
                    }
                }
            }
        } else if (is_dot) {
            // scores of tile k - 1 for the 2 rows of the pair, keys KPD * sub .. KPD * sub + KPD - 1
            const int n = k - 1;
            if (n >= 0 && n < ntiles) {
                const int kt = k_lo + n * T;
                const int t0 = ((warp - n_chain) % DPP) * KPD;
#pragma unroll 1
                for (int t = t0; t < t0 + KPD; ++t) {
                    const int kp = kt + t;
                    if (kp >= k_hi) break;
                    const bool valid = row_ok && kp <= pos && kp >= row_lo;
                    const float4 ka = *reinterpret_cast<const float4*>(sKV + ((n & 1) * 2 * T + t) * 128 + li * 4);
                    const float4 kb = *reinterpret_cast<const float4*>(sKV + ((n & 1) * 2 * T + t) * 128 + (li + 16) * 4);
                    const int dist = pos - kp;
                    const bool use_rel = valid && rel_tab && dist < rel_extent;
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const float da = __fmaf_rn(qa[g][0], ka.x, __fmaf_rn(qa[g][1], ka.y, __fmaf_rn(qa[g][2], ka.z, qa[g][3] * ka.w)));
                        const float db = __fmaf_rn(qb[g][0], kb.x, __fmaf_rn(qb[g][1], kb.y, __fmaf_rn(qb[g][2], kb.z, qb[g][3] * kb.w)));
                        float score = da + db;   // warp_sum level xor 16
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1) score += __shfl_xor_sync(0xffffffffu, score, o);
                        if (use_rel) {
                            const size_t rh = static_cast<size_t>(row_base + row) * heads + kvh * G + g;
                            score += bf_f(__ldg(rel_tab + rh * rel_extent + dist));
                        }
                        if (valid && li == 0) sS[((n & 1) * T + t) * NQ + row * G + g] = score;
                    }
                }
            }
        } else if (warp < w_fetch) {
            // softmax terms of tile k - 2; lane index = (row * G + g) * T + key, in passes over the softmax warps
            const int n = k - 2;
            if (n >= 0 && n < ntiles) {
                const int kt = k_lo + n * T;
#pragma unroll 1
                for (int base = 0; base < T * NQ; base += 32 * n_soft) {
                    const int idx = base + (warp - w_soft) * 32 + lane;
                    const int t = idx & (T - 1);
                    const int qi = idx / T;
                    if (qi >= NQ) continue;
                    const int pos_q = eff_pos0 + qi / G;
                    const int t_beg = max(0, max(0, pos_q - window + 1) - kt);
                    const int t_end = min(min(T, k_hi - kt), pos_q - kt + 1);
                    if (t >= t_beg && t < t_end) {
                        const float* sc = sS + (n & 1) * T * NQ + qi;
                        float mp = (n == 0) ? -INFINITY : sMc[((n - 1) & 1) * NQ + qi];
                        for (int j = t_beg; j < t; ++j) mp = fmaxf(mp, sc[j * NQ]);
                        const float sv = sc[t * NQ];
                        const float mn = fmaxf(mp, sv);
                        float ea = e0;
                        if (mp != mn) ea = expf(mp - mn);
                        const float b = expf(sv - mn);
                        sAB[((n & 1) * T + t) * NQ + qi] = make_float2(ea, b);
                        if (t + 1 == t_end) {
                            sMc[(n & 1) * NQ + qi] = mn;
                            sMF[qi] = mn;
                        }
                    }
                }
            }
        } else if (warp == w_fetch) {
            fetch(k + kLfLead, rs_f);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");   // tiles <= k + 1 have landed
        } else if (warp == w_dk) {
            decode(k < ntiles ? k : -1, rs_k, 0);
        } else {
            decode((k - 2 < ntiles) ? k - 2 : -1, rs_v, 1);
        }
        __syncthreads();
        rs_k = (rs_k == kLfRing - 1) ? 0 : rs_k + 1;
        rs_v = (rs_v == kLfRing - 1) ? 0 : rs_v + 1;
        rs_f = (rs_f == kLfRing - 1) ? 0 : rs_f + 1;
    }
    if (warp == w_fetch) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    if (!is_acc) return;

    // ---- epilogue of the reference (lanes = dims) ----
    const __nv_bfloat16* const sink = a.sink[s];
    const __nv_bfloat16* const gate = a.gate[s];
    __nv_bfloat16* const out = a.out[s];
#pragma unroll
    for (int gi = 0; gi < GC; ++gi) {
        const int g = g_lo + gi;
        const int h = kvh * G + g;
        const size_t rh = static_cast<size_t>(row_base + row) * heads + h;
        const float m_f = sMF[row * G + g];
        const float sk = bf_f(__ldg(sink + rh));
        const float mf = (l_w[gi] > 0.0f) ? fmaxf(m_f, sk) : sk;
        const float al = (l_w[gi] > 0.0f) ? expf(m_f - mf) : 0.0f;
        const float denom = l_w[gi] * al + expf(sk - mf);
        const __nv_bfloat16* gr = gate + rh * 128;
        __nv_bfloat16* dst = out + rh * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = (qa[gi][i] * al) / denom;
            const float gv = bf_f(__ldg(gr + lane * 4 + i));
            dst[lane * 4 + i] = to_bf(y * (1.0f / (1.0f + expf(-gv))));
        }
    }
}

// ---- Wide layout for blocks of <= 4 rows: fewer instructions per key than the layouts above ----
// Same stages, barriers, shared-memory tiles and arithmetic as attn_local_k4v4_verify_fast_kernel; the lanes hold
// more dims, so one warp instruction does the work of more (row, head, key) items:
//   chain warps: ceil(3 R / 2); a half-warp owns one (row, head) chain, lane li owns dims 8 li .. 8 li + 7 (V2: below);
//   dot warps:   12 = 3 heads x 4 key pairs; 4 lanes own one (row, key) score: lane j owns the reference lanes
//                j + 4 u (u = 0..7), so the xor 16, 8, 4 levels of warp_sum are adds in registers
//                (x[u] + x[u + 4], then y[u] + y[u + 2], then z[0] + z[1]) and the xor 2, 1 levels are shuffles
//                inside the 4 lanes;
//   3 softmax warps, 1 fetch warp, 4 decode warps (K and V, 4 keys each).
// V2 (perf/node-d6, default): fewer shared-memory wavefronts per tile, same operations in the same order:
//   the K / V tile rows are 144 floats apart (the 2 keys that a dot warp reads in one 8-lane phase fall in different
//   banks: no 2-way conflict); chain lane li owns dims 4 li .. 4 li + 3 and 64 + 4 li .. 64 + 4 li + 3 (8 lanes of a
//   phase read 128 contiguous bytes); the chain key loop is unrolled and always computes fma(b, v, o * al)
//   (o * 1.0f == o, so the bits are those of the reference branch al == 1.0f).
static int lw_threads(int rows) { return 32 * ((3 * rows + 1) / 2 + 12 + 3 + 1 + 4); }
constexpr int kLwKsV2 = 144;   // V2 row stride of the K / V tiles (floats)

template <bool V2>
__global__ void __launch_bounds__(832, 1) attn_local_k4v4_verify_wide_kernel(
    AttnLocalMultiArgs a, const __nv_bfloat16* __restrict__ q_scale,
    int visit_sub_idx, int window, int heads, int kv_heads, int rel_extent, float qk_clip, int rpb) {
    constexpr int G = 3;
    constexpr int T = kLfT;
    constexpr int KS = V2 ? kLwKsV2 : 128;   // row stride of the K / V tiles (floats)
    extern __shared__ __align__(16) uint8_t lw_sm[];

    const int s = static_cast<int>(blockIdx.z);
    const int row_base = static_cast<int>(blockIdx.y) * rpb;
    if (row_base >= a.rows[s]) return;
    const int rows = min(rpb, a.rows[s] - row_base);   // rows of this block (<= 4)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh = static_cast<int>(blockIdx.x);
    const int NQ = rows * G;
    const int n_chain = (NQ + 1) / 2;                   // chain warps
    const int w_soft = n_chain + 12;                    // first softmax warp
    const int w_fetch = w_soft + 3;                     // fetch warp
    const int w_dk = w_fetch + 1;                       // decode warps: K keys 0..3, K keys 4..7, V keys 0..3, V keys 4..7
    const bool is_acc = warp < n_chain;
    const bool is_dot = warp >= n_chain && warp < w_soft;
    // chain warps: chain c = (row, head) of the half-warp
    const int li = lane & 15;
    const int c_chain = 2 * warp + (lane >> 4);
    // dot warps: head g_dot, keys 2 * p_dot and 2 * p_dot + 1, lane group grp = (row, key), lane j of the group
    const int dw = warp - n_chain;
    const int g_dot = dw >> 2;
    const int p_dot = dw & 3;
    const int grp = lane >> 2;
    const int j = lane & 3;
    const int row = is_acc ? c_chain / G : (grp >> 1);
    const int g_own = is_acc ? c_chain % G : g_dot;
    const bool row_ok = is_acc ? (c_chain < NQ) : (is_dot && row < rows);

    const __nv_bfloat16* const q_raw = a.q_raw[s];
    const __nv_bfloat16* const rel_tab = a.rel_tab[s];
    const uint8_t* const ring = a.ring[s];
    const uint8_t* const chunk = a.chunk[s];
    const int stream_pos0 = a.meta[s] ? a.meta[s]->pos : a.pos0[s];   // keys >= stream_pos0 are in the chunk
    const int eff_pos0 = stream_pos0 + row_base;                      // position of the first row of the block
    const int k_lo = max(0, eff_pos0 - window + 1);
    const int k_hi = eff_pos0 + rows;
    const int ntiles = (k_hi - k_lo + T - 1) / T;
    const int pos = eff_pos0 + row;
    const int row_lo = max(0, pos - window + 1);

    float* const sKV = reinterpret_cast<float*>(lw_sm);                  // [tile parity][K, V][T][KS]
    uint8_t* const sRaw = reinterpret_cast<uint8_t*>(sKV + 4 * T * KS);  // [kLfRing][T][kLfRawTok]
    float* const sS = reinterpret_cast<float*>(sRaw + kLfRing * T * kLfRawTok);   // scores [tile parity][T][NQ]
    float2* const sAB = reinterpret_cast<float2*>(sS + 2 * T * NQ);      // (expf(m_prev - m), b) [tile parity][T][NQ]
    float* const sMc = reinterpret_cast<float*>(sAB + 2 * T * NQ);       // chain max after the tile [tile parity][NQ]
    float* const sMF = sMc + 2 * NQ;                                     // chain max [NQ]

    const size_t H = static_cast<size_t>(kv_heads);
    const size_t tok_bytes = H * 144;
    const float e0 = expf(0.0f);
    if (static_cast<int>(threadIdx.x) < NQ) sMF[threadIdx.x] = -INFINITY;

    // One register array for both roles. Dot warps: qd[u][i] = q value of dim i of the reference lane j + 4 u of
    // the row of the lane group. Chain warps: qd[0][0..3], qd[1][0..3] = the 8 output accumulators of the lane.
    float qd[8][4];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
#pragma unroll
        for (int i = 0; i < 4; ++i) qd[u][i] = 0.0f;
    }
    if (is_dot) {
        const float attn_scale = rsqrtf(128.0f);
        const int h = kvh * G + g_dot;
#pragma unroll 1
        for (int r = 0; r < rows; ++r) {
            // the reference code with lanes = dims, then every lane keeps the values of its 8 reference lanes
            const __nv_bfloat16* qr = q_raw + (static_cast<size_t>(row_base + r) * heads + h) * 128;
            float qv[4];
            float q_ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] = bf_f(__ldg(qr + lane * 4 + i)) * bf_f(__ldg(q_scale + h * 128 + lane * 4 + i));
                q_ss = __fmaf_rn(qv[i], qv[i], q_ss);
            }
            const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qc = bf_round(qv[i] * q_fac);
                qv[i] = qc * attn_scale;
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x = __shfl_sync(0xffffffffu, qv[i], j + 4 * u);
                    if (row == r) qd[u][i] = x;
                }
            }
        }
    }

    float l_w = 0.0f;

    // fetch of tile n into ring slot rs (fetch warp): key lane >> 2, 3 pieces per lane
    const int fq = lane & 3;
    auto fetch = [&](int n, int rs) {
        const int t = lane >> 2;
        const int kp = k_lo + n * T + t;
        if (kp < k_hi) {
            const uint8_t* tok = (kp >= stream_pos0)
                                     ? chunk + static_cast<size_t>(kp - stream_pos0) * tok_bytes
                                     : ring + (static_cast<size_t>(visit_sub_idx) * window + (kp % window)) * tok_bytes;
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sRaw + (rs * T + t) * kLfRawTok));
            const uint8_t* src_k = tok + kvh * 64 + fq * 16;
            const uint8_t* src_v = tok + H * 72 + kvh * 64 + fq * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa + fq * 16), "l"(src_k) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa + 64 + fq * 16), "l"(src_v) : "memory");
            if (fq < 2) {
                const uint8_t* src_s = tok + H * (64 + 72 * fq) + kvh * 8;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(sa + 128 + fq * 8), "l"(src_s) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    // decode of 4 keys (t0 .. t0 + 3) of K (which = 0) or V (which = 1) of tile n from ring slot rs, lanes = dims
    const int g_idx = lane >> 3;
    auto decode = [&](int n, int rs, int which, int t0) {
        if (n < 0) return;
        for (int t = t0; t < t0 + 4; ++t) {
            if (k_lo + n * T + t >= k_hi) break;
            const uint8_t* raw = sRaw + (rs * T + t) * kLfRawTok;
            const float sc = __half2float(*reinterpret_cast<const __half*>(raw + 128 + which * 8 + g_idx * 2));
            const uint32_t pack = *reinterpret_cast<const uint16_t*>(raw + which * 64 + lane * 2);
            float x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = static_cast<float>(static_cast<int>((pack >> (4 * i)) & 0xfu) - 8) * sc;
            }
            *reinterpret_cast<float4*>(sKV + (((n & 1) * 2 + which) * T + t) * KS + lane * 4) = make_float4(x[0], x[1], x[2], x[3]);
        }
    };

    if (warp == w_fetch) {
        fetch(0, 0);
        fetch(1, 1);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    }
    __syncthreads();

    int rs_k = 0, rs_v = kLfRing - 2, rs_f = kLfLead;
    for (int k = 0; k < ntiles + 3; ++k) {
        if (is_acc) {
            // chain of tile k - 3 for the (row, head) of the half-warp, 8 dims per lane (V2: 4 li.., 64 + 4 li..)
            const int n = k - 3;
            if (V2 && n >= 0 && n < ntiles && row_ok) {
                const int kt = k_lo + n * T;
                const int t_beg = max(0, row_lo - kt);
                const int t_end = min(min(T, k_hi - kt), pos - kt + 1);
                const float* vrow = sKV + ((n & 1) * 2 + 1) * T * KS + li * 4;
                const float2* ab = sAB + (n & 1) * T * NQ + c_chain;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float4 v0 = *reinterpret_cast<const float4*>(vrow + t * KS);
                    const float4 v1 = *reinterpret_cast<const float4*>(vrow + t * KS + 64);
                    const float2 e = ab[t * NQ];
                    if (t >= t_beg && t < t_end) {
                        const float al = (l_w > 0.0f) ? e.x : 0.0f;
                        const float b = e.y;
                        l_w = l_w * al + b;
                        qd[0][0] = __fmaf_rn(b, v0.x, qd[0][0] * al);
                        qd[0][1] = __fmaf_rn(b, v0.y, qd[0][1] * al);
                        qd[0][2] = __fmaf_rn(b, v0.z, qd[0][2] * al);
                        qd[0][3] = __fmaf_rn(b, v0.w, qd[0][3] * al);
                        qd[1][0] = __fmaf_rn(b, v1.x, qd[1][0] * al);
                        qd[1][1] = __fmaf_rn(b, v1.y, qd[1][1] * al);
                        qd[1][2] = __fmaf_rn(b, v1.z, qd[1][2] * al);
                        qd[1][3] = __fmaf_rn(b, v1.w, qd[1][3] * al);
                    }
                }
            } else if (!V2 && n >= 0 && n < ntiles && row_ok) {
                const int kt = k_lo + n * T;
                const int t_beg = max(0, row_lo - kt);
                const int t_end = min(min(T, k_hi - kt), pos - kt + 1);
                const float* vrow = sKV + ((n & 1) * 2 + 1) * T * KS + li * 8;
                const float2* ab = sAB + (n & 1) * T * NQ + c_chain;
                for (int t = t_beg; t < t_end; ++t) {
                    const float4 v0 = *reinterpret_cast<const float4*>(vrow + t * KS);
                    const float4 v1 = *reinterpret_cast<const float4*>(vrow + t * KS + 4);
                    const float2 e = ab[t * NQ];
                    const float al = (l_w > 0.0f) ? e.x : 0.0f;
                    const float b = e.y;
                    l_w = l_w * al + b;
                    if (al == 1.0f) {
                        qd[0][0] = __fmaf_rn(b, v0.x, qd[0][0]);
                        qd[0][1] = __fmaf_rn(b, v0.y, qd[0][1]);
                        qd[0][2] = __fmaf_rn(b, v0.z, qd[0][2]);
                        qd[0][3] = __fmaf_rn(b, v0.w, qd[0][3]);
                        qd[1][0] = __fmaf_rn(b, v1.x, qd[1][0]);
                        qd[1][1] = __fmaf_rn(b, v1.y, qd[1][1]);
                        qd[1][2] = __fmaf_rn(b, v1.z, qd[1][2]);
                        qd[1][3] = __fmaf_rn(b, v1.w, qd[1][3]);
                    } else {
                        qd[0][0] = __fmaf_rn(b, v0.x, qd[0][0] * al);
                        qd[0][1] = __fmaf_rn(b, v0.y, qd[0][1] * al);
                        qd[0][2] = __fmaf_rn(b, v0.z, qd[0][2] * al);
                        qd[0][3] = __fmaf_rn(b, v0.w, qd[0][3] * al);
                        qd[1][0] = __fmaf_rn(b, v1.x, qd[1][0] * al);
                        qd[1][1] = __fmaf_rn(b, v1.y, qd[1][1] * al);
                        qd[1][2] = __fmaf_rn(b, v1.z, qd[1][2] * al);
                        qd[1][3] = __fmaf_rn(b, v1.w, qd[1][3] * al);
                    }
                }
            }
        } else if (is_dot) {
            // scores of tile k - 1: head g_dot, key 2 * p_dot + (grp & 1), row grp >> 1
            const int n = k - 1;
            if (n >= 0 && n < ntiles) {
                const int kt = k_lo + n * T;
                const int t = 2 * p_dot + (grp & 1);
                const int kp = kt + t;
                const bool valid = row_ok && kp < k_hi && kp <= pos && kp >= row_lo;
                const float* krow = sKV + ((n & 1) * 2 * T + t) * KS + j * 4;
                float x[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 kk = *reinterpret_cast<const float4*>(krow + u * 16);
                    x[u] = __fmaf_rn(qd[u][0], kk.x, __fmaf_rn(qd[u][1], kk.y, __fmaf_rn(qd[u][2], kk.z, qd[u][3] * kk.w)));
                }
                // warp_sum of the reference: levels xor 16, 8, 4 in registers, xor 2, 1 by shuffles in the lane group
                const float y0 = x[0] + x[4], y1 = x[1] + x[5], y2 = x[2] + x[6], y3 = x[3] + x[7];
                const float z0 = y0 + y2, z1 = y1 + y3;
                float score = z0 + z1;
                score += __shfl_xor_sync(0xffffffffu, score, 2);
                score += __shfl_xor_sync(0xffffffffu, score, 1);
                const int dist = pos - kp;
                if (valid && rel_tab && dist < rel_extent) {
                    const size_t rh = static_cast<size_t>(row_base + row) * heads + kvh * G + g_dot;
                    score += bf_f(__ldg(rel_tab + rh * rel_extent + dist));
                }
                if (valid && j == 0) sS[((n & 1) * T + t) * NQ + row * G + g_dot] = score;
            }
        } else if (warp < w_fetch) {
            // softmax terms of tile k - 2; lane index = (row * G + g) * T + key
            const int n = k - 2;
            if (n >= 0 && n < ntiles) {
                const int kt = k_lo + n * T;
                const int idx = (warp - w_soft) * 32 + lane;
                const int t = idx & (T - 1);
                const int qi = idx / T;
                if (qi < NQ) {
                    const int pos_q = eff_pos0 + qi / G;
                    const int t_beg = max(0, max(0, pos_q - window + 1) - kt);
                    const int t_end = min(min(T, k_hi - kt), pos_q - kt + 1);
                    if (t >= t_beg && t < t_end) {
                        const float* sc = sS + (n & 1) * T * NQ + qi;
                        float mp = (n == 0) ? -INFINITY : sMc[((n - 1) & 1) * NQ + qi];
                        for (int jj = t_beg; jj < t; ++jj) mp = fmaxf(mp, sc[jj * NQ]);
                        const float sv = sc[t * NQ];
                        const float mn = fmaxf(mp, sv);
                        float ea = e0;
                        if (mp != mn) ea = expf(mp - mn);
                        const float b = expf(sv - mn);
                        sAB[((n & 1) * T + t) * NQ + qi] = make_float2(ea, b);
                        if (t + 1 == t_end) {
                            sMc[(n & 1) * NQ + qi] = mn;
                            sMF[qi] = mn;
                        }
                    }
                }
            }
        } else if (warp == w_fetch) {
            fetch(k + kLfLead, rs_f);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");   // tiles <= k + 1 have landed
        } else if (warp < w_dk + 4) {      // (a block with fewer rows than the launch has idle warps after these)
            const int dwi = warp - w_dk;   // 0, 1: K of tile k; 2, 3: V of tile k - 2
            if (dwi < 2) decode(k < ntiles ? k : -1, rs_k, 0, dwi * 4);
            else decode((k - 2 < ntiles) ? k - 2 : -1, rs_v, 1, (dwi - 2) * 4);
        }
        __syncthreads();
        rs_k = (rs_k == kLfRing - 1) ? 0 : rs_k + 1;
        rs_v = (rs_v == kLfRing - 1) ? 0 : rs_v + 1;
        rs_f = (rs_f == kLfRing - 1) ? 0 : rs_f + 1;
    }
    if (warp == w_fetch) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    if (!is_acc || !row_ok) return;

    // ---- epilogue of the reference, 8 dims per lane (V2: dims 4 li + 64 (i >> 2) + (i & 3)) ----
    {
        const int h = kvh * G + g_own;
        const size_t rh = static_cast<size_t>(row_base + row) * heads + h;
        const float m_f = sMF[c_chain];
        const float sk = bf_f(__ldg(a.sink[s] + rh));
        const float mf = (l_w > 0.0f) ? fmaxf(m_f, sk) : sk;
        const float al = (l_w > 0.0f) ? expf(m_f - mf) : 0.0f;
        const float denom = l_w * al + expf(sk - mf);
        const __nv_bfloat16* gr = a.gate[s] + rh * 128;
        __nv_bfloat16* dst = a.out[s] + rh * 128;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = V2 ? li * 4 + (i >> 2) * 64 + (i & 3) : li * 8 + i;
            const float y = (qd[i >> 2][i & 3] * al) / denom;
            const float gv = bf_f(__ldg(gr + d));
            dst[d] = to_bf(y * (1.0f / (1.0f + expf(-gv))));
        }
    }
}

// ---- Narrow layouts and full-tile paths of the wide kernel V2 (perf/w4-lattn) ----
// Same stages, barriers, shared-memory tiles and arithmetic as attn_local_k4v4_verify_wide_kernel<true>. A launch of the
// wide kernel takes the time of ONE block (the serial walk over the window), and a block has an SM to itself, so the time
// does not go down when the launch has few rows: the other SMs are idle. Two changes, each with the same output bits:
//  1. Block shape by rows. The warp counts follow the rows of the block (chain warps ceil(3 R / 2), dot warps
//     ceil(3 R / CPW) * (8 / KPW), softmax warps ceil(24 R / 32)); a dot warp has 8 lane groups of 4 lanes = CPW chains x
//     KPW keys (the wide kernel: 4 chains = the rows of one head, 2 keys). The launcher gives a block 1 or 2 rows when
//     each block still gets an SM: more blocks, less work in each. A (row, head) chain does not depend on the block that
//     holds it (the wide kernel is already tested for 1, 2 and 3 rows for each block).
//  2. Full-tile paths (FT mask; a tile is "full" when its 8 keys are valid for every row of the block: all tiles but
//     the first and the last one or two):
//     bit 0: chain of a full tile in which no running maximum of the chains of the warp moved: al == 1.0f for each key
//            (the softmax warp stores e0 = expf(0.0f) = 1.0f), so o = fma(b, v, o) and l = l + b are the bits of
//            fma(b, v, o * al) and fma(l, al, b); no per-key predicates. The softmax warp writes the flag "no maximum of
//            the chain moved in the tile" (maximum after the tile == maximum before it); the warp votes;
//     bit 1: softmax of a full tile: the prefix maximum of the 8 keys of a chain by shuffles in its 8 lanes. fmaxf gives
//            the value of the serial fold for every input; only the sign of a zero maximum can differ, and no output
//            depends on it (the maximum is used in mp != mn, mp - mn, sv - mn, and in the epilogue in fmaxf, m - mf);
//     bit 2: dot of a full tile: no validity tests, the bias pointer of the lane is made before the loop.
static int ln_threads(int rows, int cpw, int kpw) {
    const int nq = 3 * rows;
    return 32 * ((nq + 1) / 2 + ((nq + cpw - 1) / cpw) * (8 / kpw) + (nq * kLfT + 31) / 32 + 1 + 4);
}

static size_t ln_smem_bytes(int rows) { return lf_smem_bytes(rows, kLwKsV2) + 8ULL * rows * 3; }
template <int CPW, int KPW, int FT>
__global__ void __launch_bounds__(832, 1) attn_local_k4v4_verify_narrow_kernel(
    AttnLocalMultiArgs a, const __nv_bfloat16* __restrict__ q_scale,
    int visit_sub_idx, int window, int heads, int kv_heads, int rel_extent, float qk_clip, int rpb) {
    constexpr int G = 3;
    constexpr int T = kLfT;
    constexpr int KS = kLwKsV2;
    constexpr int KG = 8 / KPW;   // key groups of a tile = dot warps per chain group
    static_assert(CPW * KPW == 8 && T == 8, "8 lane groups of 4 lanes per dot warp");
    extern __shared__ __align__(16) uint8_t ln_sm[];

    const int s = static_cast<int>(blockIdx.z);
    const int row_base = static_cast<int>(blockIdx.y) * rpb;
    if (row_base >= a.rows[s]) return;
    const int rows = min(rpb, a.rows[s] - row_base);
    const int lane = threadIdx.x & 31;
    const int kvh = static_cast<int>(blockIdx.x);
    const int NQ = rows * G;
    const int n_chain = (NQ + 1) / 2;
    const int n_dot = ((NQ + CPW - 1) / CPW) * KG;
    const int n_soft = (NQ * T + 31) / 32;
    const int warp = threadIdx.x >> 5;
    const int w_soft = n_chain + n_dot;
    const int w_fetch = w_soft + n_soft;
    const int w_dk = w_fetch + 1;
    const bool is_acc = warp < n_chain;
    const bool is_dot = warp >= n_chain && warp < w_soft;
    const int li = lane & 15;
    const int c_chain = 2 * warp + (lane >> 4);
    const int dw = warp - n_chain;
    const int cw = dw / KG;
    const int kg = dw % KG;
    const int grp = lane >> 2;
    const int j = lane & 3;
    const int slot = grp / KPW;
    const int tk = grp % KPW;
    const int c_own = is_acc ? c_chain : cw * CPW + slot;
    const int row = c_own / G;
    const int g_own = c_own % G;
    const bool row_ok = (is_acc || is_dot) && c_own < NQ;

    const __nv_bfloat16* const q_raw = a.q_raw[s];
    const __nv_bfloat16* const rel_tab = a.rel_tab[s];
    const uint8_t* const ring = a.ring[s];
    const uint8_t* const chunk = a.chunk[s];
    const int stream_pos0 = a.meta[s] ? a.meta[s]->pos : a.pos0[s];
    const int eff_pos0 = stream_pos0 + row_base;
    const int k_lo = max(0, eff_pos0 - window + 1);
    const int k_hi = eff_pos0 + rows;
    const int ntiles = (k_hi - k_lo + T - 1) / T;
    const int pos = eff_pos0 + row;
    const int row_lo = max(0, pos - window + 1);
    // tile n is full: its 8 keys are valid for every row of the block
    const int full_lo = max(0, eff_pos0 + rows - window);
    const int n_full_lo = (full_lo - k_lo + T - 1) / T;        // first full tile
    const int n_full_hi = (eff_pos0 + 1 - k_lo) / T;           // one after the last full tile

    float* const sKV = reinterpret_cast<float*>(ln_sm);
    uint8_t* const sRaw = reinterpret_cast<uint8_t*>(sKV + 4 * T * KS);
    float* const sS = reinterpret_cast<float*>(sRaw + kLfRing * T * kLfRawTok);
    float2* const sAB = reinterpret_cast<float2*>(sS + 2 * T * NQ);
    float* const sMc = reinterpret_cast<float*>(sAB + 2 * T * NQ);
    float* const sMF = sMc + 2 * NQ;
    int* const sFl = reinterpret_cast<int*>(sMF + NQ);                  // 1: no maximum of the chain moved in the tile [tile parity][NQ]

    const size_t H = static_cast<size_t>(kv_heads);
    const size_t tok_bytes = H * 144;
    const float e0 = expf(0.0f);
    if (static_cast<int>(threadIdx.x) < NQ) sMF[threadIdx.x] = -INFINITY;

    float qd[8][4];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
#pragma unroll
        for (int i = 0; i < 4; ++i) qd[u][i] = 0.0f;
    }
    if (is_dot) {
        const float attn_scale = rsqrtf(128.0f);
#pragma unroll 1
        for (int sl = 0; sl < CPW; ++sl) {
            const int c = cw * CPW + sl;
            if (c >= NQ) break;
            const int h = kvh * G + c % G;
            const __nv_bfloat16* qr = q_raw + (static_cast<size_t>(row_base + c / G) * heads + h) * 128;
            float qv[4];
            float q_ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] = bf_f(__ldg(qr + lane * 4 + i)) * bf_f(__ldg(q_scale + h * 128 + lane * 4 + i));
                q_ss = __fmaf_rn(qv[i], qv[i], q_ss);
            }
            const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float qc = bf_round(qv[i] * q_fac);
                qv[i] = qc * attn_scale;
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x = __shfl_sync(0xffffffffu, qv[i], j + 4 * u);
                    if (slot == sl) qd[u][i] = x;
                }
            }
        }
    }

    float l_w = 0.0f;
    // dot lanes: bias of key t of tile 0 (the bias of tile n is 8 n entries before it); a full tile has
    // 0 <= pos - kp < window, so every key has a bias entry when rel_extent >= window
    // (lanes of an unused chain slot take the entries of chain 0, so the warp does not diverge; they store nothing)
    const float* const k_q = sKV + (KPW * kg + tk) * KS + j * 4;      // K row of the key of the lane, tile parity 0
    float* const s_q = sS + (KPW * kg + tk) * NQ + (row_ok ? c_own : 0);   // score slot of the lane, tile parity 0
    const int c_rel = row_ok ? c_own : 0;
    const __nv_bfloat16* const rel_q =
        (is_dot && rel_tab && rel_extent >= window)
            ? rel_tab + (static_cast<size_t>(row_base + c_rel / G) * heads + kvh * G + c_rel % G) * rel_extent +
                  (eff_pos0 + c_rel / G - k_lo - (KPW * kg + tk))
            : nullptr;

    const int fq = lane & 3;
    auto fetch = [&](int n, int rs) {
        const int t = lane >> 2;
        const int kp = k_lo + n * T + t;
        if (kp < k_hi) {
            const uint8_t* tok = (kp >= stream_pos0)
                                     ? chunk + static_cast<size_t>(kp - stream_pos0) * tok_bytes
                                     : ring + (static_cast<size_t>(visit_sub_idx) * window + (kp % window)) * tok_bytes;
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(sRaw + (rs * T + t) * kLfRawTok));
            const uint8_t* src_k = tok + kvh * 64 + fq * 16;
            const uint8_t* src_v = tok + H * 72 + kvh * 64 + fq * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa + fq * 16), "l"(src_k) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa + 64 + fq * 16), "l"(src_v) : "memory");
            if (fq < 2) {
                const uint8_t* src_s = tok + H * (64 + 72 * fq) + kvh * 8;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(sa + 128 + fq * 8), "l"(src_s) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    const int g_idx = lane >> 3;
    auto decode = [&](int n, int rs, int which, int t0) {
        if (n < 0) return;
        for (int t = t0; t < t0 + 4; ++t) {
            if (k_lo + n * T + t >= k_hi) break;
            const uint8_t* raw = sRaw + (rs * T + t) * kLfRawTok;
            const float sc = __half2float(*reinterpret_cast<const __half*>(raw + 128 + which * 8 + g_idx * 2));
            const uint32_t pack = *reinterpret_cast<const uint16_t*>(raw + which * 64 + lane * 2);
            float x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = static_cast<float>(static_cast<int>((pack >> (4 * i)) & 0xfu) - 8) * sc;
            }
            *reinterpret_cast<float4*>(sKV + (((n & 1) * 2 + which) * T + t) * KS + lane * 4) = make_float4(x[0], x[1], x[2], x[3]);
        }
    };

    if (warp == w_fetch) {
        fetch(0, 0);
        fetch(1, 1);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    }
    __syncthreads();

    int rs_k = 0, rs_v = kLfRing - 2, rs_f = kLfLead;
    for (int k = 0; k < ntiles + 3; ++k) {
        if (is_acc) {
            const int n = k - 3;
            if (n >= 0 && n < ntiles) {
                const int kt = k_lo + n * T;
                const int t_beg = row_ok ? max(0, row_lo - kt) : T;
                const int t_end = row_ok ? min(min(T, k_hi - kt), pos - kt + 1) : 0;
                const float* vrow = sKV + ((n & 1) * 2 + 1) * T * KS + li * 4;
                const float2* ab = sAB + (n & 1) * T * NQ + (row_ok ? c_chain : 0);
                bool plain = false;
                if ((FT & 1) && n >= n_full_lo && n < n_full_hi) {
                    const int fl = sFl[(n & 1) * NQ + (row_ok ? c_chain : 0)];
                    plain = __all_sync(0xffffffffu, !row_ok || (fl != 0 && l_w > 0.0f)) != 0;
                }
                if (plain) {
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const float4 v0 = *reinterpret_cast<const float4*>(vrow + t * KS);
                        const float4 v1 = *reinterpret_cast<const float4*>(vrow + t * KS + 64);
                        const float b = ab[t * NQ].y;
                        l_w = l_w + b;
                        qd[0][0] = __fmaf_rn(b, v0.x, qd[0][0]);
                        qd[0][1] = __fmaf_rn(b, v0.y, qd[0][1]);
                        qd[0][2] = __fmaf_rn(b, v0.z, qd[0][2]);
                        qd[0][3] = __fmaf_rn(b, v0.w, qd[0][3]);
                        qd[1][0] = __fmaf_rn(b, v1.x, qd[1][0]);
                        qd[1][1] = __fmaf_rn(b, v1.y, qd[1][1]);
                        qd[1][2] = __fmaf_rn(b, v1.z, qd[1][2]);
                        qd[1][3] = __fmaf_rn(b, v1.w, qd[1][3]);
                    }
                } else {
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const float4 v0 = *reinterpret_cast<const float4*>(vrow + t * KS);
                        const float4 v1 = *reinterpret_cast<const float4*>(vrow + t * KS + 64);
                        const float2 e = ab[t * NQ];
                        if (t >= t_beg && t < t_end) {
                            const float al = (l_w > 0.0f) ? e.x : 0.0f;
                            const float b = e.y;
                            l_w = l_w * al + b;
                            qd[0][0] = __fmaf_rn(b, v0.x, qd[0][0] * al);
                            qd[0][1] = __fmaf_rn(b, v0.y, qd[0][1] * al);
                            qd[0][2] = __fmaf_rn(b, v0.z, qd[0][2] * al);
                            qd[0][3] = __fmaf_rn(b, v0.w, qd[0][3] * al);
                            qd[1][0] = __fmaf_rn(b, v1.x, qd[1][0] * al);
                            qd[1][1] = __fmaf_rn(b, v1.y, qd[1][1] * al);
                            qd[1][2] = __fmaf_rn(b, v1.z, qd[1][2] * al);
                            qd[1][3] = __fmaf_rn(b, v1.w, qd[1][3] * al);
                        }
                    }
                }
            }
        } else if (is_dot) {
            const int n = k - 1;
            if (n >= 0 && n < ntiles) {
                const int kt = k_lo + n * T;
                const int t = KPW * kg + tk;
                const int kp = kt + t;
                const bool valid = row_ok && kp < k_hi && kp <= pos && kp >= row_lo;
                const float* krow = (FT & 4) ? k_q + (n & 1) * (2 * T * KS) : sKV + ((n & 1) * 2 * T + t) * KS + j * 4;
                float x[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 kk = *reinterpret_cast<const float4*>(krow + u * 16);
                    x[u] = __fmaf_rn(qd[u][0], kk.x, __fmaf_rn(qd[u][1], kk.y, __fmaf_rn(qd[u][2], kk.z, qd[u][3] * kk.w)));
                }
                const float y0 = x[0] + x[4], y1 = x[1] + x[5], y2 = x[2] + x[6], y3 = x[3] + x[7];
                const float z0 = y0 + y2, z1 = y1 + y3;
                float score = z0 + z1;
                score += __shfl_xor_sync(0xffffffffu, score, 2);
                score += __shfl_xor_sync(0xffffffffu, score, 1);
                if ((FT & 4) && rel_q && n >= n_full_lo && n < n_full_hi) {
                    score += bf_f(__ldg(rel_q - n * T));
                    if (row_ok && j == 0) s_q[(n & 1) * (T * NQ)] = score;
                } else {
                    const int dist = pos - kp;
                    if (valid && rel_tab && dist < rel_extent) {
                        const size_t rh = static_cast<size_t>(row_base + row) * heads + kvh * G + g_own;
                        score += bf_f(__ldg(rel_tab + rh * rel_extent + dist));
                    }
                    if (valid && j == 0) sS[((n & 1) * T + t) * NQ + c_own] = score;
                }
            }
        } else if (warp < w_fetch) {
            const int n = k - 2;
            if (n >= 0 && n < ntiles) {
                const int kt = k_lo + n * T;
                const int idx = (warp - w_soft) * 32 + lane;
                const int t = idx & (T - 1);
                const int qi = idx / T;
                if ((FT & 2) && n >= n_full_lo && n < n_full_hi) {
                    // 8 lanes = the 8 keys of chain qi: prefix maximum by shuffles (fmaxf gives the value of the
                    // serial fold; only the sign of a zero maximum can differ, and no output depends on it)
                    const int qs = (qi < NQ) ? qi : 0;
                    const float sv = sS[((n & 1) * T + t) * NQ + qs];
                    const float m0 = (n == 0) ? -INFINITY : sMc[((n - 1) & 1) * NQ + qs];
                    float p = sv;
                    float x = __shfl_up_sync(0xffffffffu, p, 1);
                    if (t >= 1) p = fmaxf(p, x);
                    x = __shfl_up_sync(0xffffffffu, p, 2);
                    if (t >= 2) p = fmaxf(p, x);
                    x = __shfl_up_sync(0xffffffffu, p, 4);
                    if (t >= 4) p = fmaxf(p, x);
                    x = __shfl_up_sync(0xffffffffu, p, 1);
                    const float mp = (t >= 1) ? fmaxf(m0, x) : m0;
                    const float mn = fmaxf(mp, sv);
                    float ea = e0;
                    if (mp != mn) ea = expf(mp - mn);
                    const float b = expf(sv - mn);
                    if (qi < NQ) {
                        sAB[((n & 1) * T + t) * NQ + qi] = make_float2(ea, b);
                        if (t == T - 1) {
                            sMc[(n & 1) * NQ + qi] = mn;
                            sMF[qi] = mn;
                            if (FT & 1) sFl[(n & 1) * NQ + qi] = (m0 == mn) ? 1 : 0;
                        }
                    }
                } else if (qi < NQ) {
                    const int pos_q = eff_pos0 + qi / G;
                    const int t_beg = max(0, max(0, pos_q - window + 1) - kt);
                    const int t_end = min(min(T, k_hi - kt), pos_q - kt + 1);
                    if (t >= t_beg && t < t_end) {
                        const float* sc = sS + (n & 1) * T * NQ + qi;
                        float mp = (n == 0) ? -INFINITY : sMc[((n - 1) & 1) * NQ + qi];
                        const float m0 = mp;
                        for (int jj = t_beg; jj < t; ++jj) mp = fmaxf(mp, sc[jj * NQ]);
                        const float sv = sc[t * NQ];
                        const float mn = fmaxf(mp, sv);
                        float ea = e0;
                        if (mp != mn) ea = expf(mp - mn);
                        const float b = expf(sv - mn);
                        sAB[((n & 1) * T + t) * NQ + qi] = make_float2(ea, b);
                        if (t + 1 == t_end) {
                            sMc[(n & 1) * NQ + qi] = mn;
                            sMF[qi] = mn;
                            if (FT & 1) sFl[(n & 1) * NQ + qi] = (m0 == mn) ? 1 : 0;
                        }
                    }
                }
            }
        } else if (warp == w_fetch) {
            fetch(k + kLfLead, rs_f);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else if (warp < w_dk + 4) {
            const int dwi = warp - w_dk;
            if (dwi < 2) decode(k < ntiles ? k : -1, rs_k, 0, dwi * 4);
            else decode((k - 2 < ntiles) ? k - 2 : -1, rs_v, 1, (dwi - 2) * 4);
        }
        __syncthreads();
        rs_k = (rs_k == kLfRing - 1) ? 0 : rs_k + 1;
        rs_v = (rs_v == kLfRing - 1) ? 0 : rs_v + 1;
        rs_f = (rs_f == kLfRing - 1) ? 0 : rs_f + 1;
    }
    if (warp == w_fetch) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    if (!is_acc || !row_ok) return;

    {
        const int h = kvh * G + g_own;
        const size_t rh = static_cast<size_t>(row_base + row) * heads + h;
        const float m_f = sMF[c_chain];
        const float sk = bf_f(__ldg(a.sink[s] + rh));
        const float mf = (l_w > 0.0f) ? fmaxf(m_f, sk) : sk;
        const float al = (l_w > 0.0f) ? expf(m_f - mf) : 0.0f;
        const float denom = l_w * al + expf(sk - mf);
        const __nv_bfloat16* gr = a.gate[s] + rh * 128;
        __nv_bfloat16* dst = a.out[s] + rh * 128;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = li * 4 + (i >> 2) * 64 + (i & 3);
            const float y = (qd[i >> 2][i & 3] * al) / denom;
            const float gv = bf_f(__ldg(gr + d));
            dst[d] = to_bf(y * (1.0f / (1.0f + expf(-gv))));
        }
    }
}

// perf/w4-row1: kernels for a decode launch in which each stream has 1 row (the plain decode step), with the output
// bits of the kernels of the row class. INK4060_ROW1=<mask> (default kRow1Default; 0 = off): bit 1 = the unembed of a
// 1-row launch on the m16 shared-memory kernel (launch_gemm_q6_g32_prefill). Bit 0 (a 1-row layout of the wide local
// attention kernel) is not in this tree: the narrow kernel of INK4060_LOCAL_NARROW serves the 1-row launch.
// Off under INK4060_REFERENCE_KERNELS=1. set_row1_override: -1 =
// environment, else the mask. row1_launches() counts the launches that took a 1-row kernel (a graph capture
// counts once).
static std::atomic<int> g_row1_override{-1};
static std::atomic<uint64_t> g_row1_launches{0};
void set_row1_override(int mask) { g_row1_override.store(mask); }
uint64_t row1_launches() { return g_row1_launches.load(); }
static bool row1_route(int bit) {
    static const int env_mask = decfix_env_int("INK4060_ROW1", kRow1Default);
    // The caller of today (the unembed route) comes after rowclass16_route(), which is false under the master switch,
    // so this test cannot be true there. It stays for a caller that is not behind the row class.
    if (reference_kernels_forced()) return false;
    const int ov = g_row1_override.load(std::memory_order_relaxed);
    if (!((ov < 0 ? env_mask : ov) & bit)) return false;
    g_row1_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// Rows per block (1..8). Default 4 (INK4060_LOCAL_RPB at start); the test hook selects it at run time (0 = default).
static std::atomic<int> g_lf_rpb_override{0};
static std::atomic<int> g_lf_split_override{-1};
void set_decfix_local_rows_per_block(int rpb) { g_lf_rpb_override.store(rpb); }
// Warp layout of blocks with <= 4 rows: 3 = wide kernel V2 (default, INK4060_LOCAL_SPLIT), 2 = wide kernel
// (before perf/node-d6), 1 = split layout, 0 = one chain warp per row, -1 = default.
void set_decfix_local_split(int split) { g_lf_split_override.store(split); }
static std::atomic<uint64_t> g_local_wide2_launches{0};
uint64_t decfix_local_wide2_launches() { return g_local_wide2_launches.load(); }
static int lf_rows_per_block() {
    static const int env_v = [] {
        const int e = decfix_env_int("INK4060_LOCAL_RPB", 4);
        return (e >= 1 && e <= 8) ? e : 4;
    }();
    const int ov = g_lf_rpb_override.load(std::memory_order_relaxed);
    return (ov >= 1 && ov <= 8) ? ov : env_v;
}
// Narrow kernel selection (perf/w4-lattn). Mask: bit 0 = rows for each block by the SM count (decfix_local_plan_rpb),
// bit 1 = the full-tile paths. 0 = the wide kernel V2 for each launch. Default 3 (INK4060_LOCAL_NARROW at start); the test
// hook selects it at run time (-1 = default). Used only with layout 3 and the default rows for each block (no
// INK4060_LOCAL_RPB, no test hook): each other selection keeps its kernel.
static std::atomic<int> g_lf_narrow_override{-1};
void set_decfix_local_narrow(int mask) { g_lf_narrow_override.store(mask); }
static std::atomic<uint64_t> g_local_narrow_launches{0};
static std::atomic<uint64_t> g_local_rowfit_launches{0};
uint64_t decfix_local_narrow_launches() { return g_local_narrow_launches.load(); }
uint64_t decfix_local_rowfit_launches() { return g_local_rowfit_launches.load(); }
static int lf_narrow_mask() {
    static const int env_v = decfix_env_int("INK4060_LOCAL_NARROW", 3) & 3;
    const int ov = g_lf_narrow_override.load(std::memory_order_relaxed);
    return (ov < 0) ? env_v : (ov & 3);
}
static int lf_sm_count() {
    static const int n = [] {
        int dev = 0, v = 0;
        return (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) ? v : 0;
    }();
    return n;
}
// Rows for each block of the row-adaptive rule: the smallest of 1 and 2 with which the blocks that have rows are not
// more than the SMs of the device (then each block has an SM to itself, as the blocks of the wide kernel); 0 = none
// (the launch keeps min(4, rows) rows for each block).
int decfix_local_plan_rpb(const int* rows, int num_streams, int kv_heads) {
    for (int rpb = 1; rpb <= 2; ++rpb) {
        int blocks = 0;
        for (int s = 0; s < num_streams; ++s) blocks += kv_heads * ((rows[s] + rpb - 1) / rpb);
        if (blocks <= lf_sm_count()) return rpb;
    }
    return 0;
}
template <int CPW, int KPW>
static void lf_launch_narrow(dim3 grid, int nr, bool ft, cudaStream_t stream, const AttnLocalMultiArgs& a,
                             const __nv_bfloat16* q_scale, int visit_sub_idx, int window, int heads, int kv_heads,
                             int rel_extent, float qk_clip) {
    if (ft) {
        attn_local_k4v4_verify_narrow_kernel<CPW, KPW, 7><<<grid, ln_threads(nr, CPW, KPW), ln_smem_bytes(nr), stream>>>(
            a, q_scale, visit_sub_idx, window, heads, kv_heads, rel_extent, qk_clip, nr);
    } else {
        attn_local_k4v4_verify_narrow_kernel<CPW, KPW, 0><<<grid, ln_threads(nr, CPW, KPW), ln_smem_bytes(nr), stream>>>(
            a, q_scale, visit_sub_idx, window, heads, kv_heads, rel_extent, qk_clip, nr);
    }
}

// Fast local attention of the fused verify round. Returns false when the configuration is outside the verified
// one (the caller then launches the reference kernel).
static bool launch_attn_local_k4v4_verify_fast(
    const AttnLocalMultiArgs& a, int num_streams, int max_rows, const __nv_bfloat16* q_scale,
    int visit_sub_idx, int window, int heads, int kv_heads, int rel_extent, float qk_clip, int kv_code,
    cudaStream_t stream) {
    // an odd kv_heads count gives V pieces that are not 16 B aligned (cp.async copies 16 B pieces)
    if (!decfix_on(kDecfixLocalAttn) || !(kv_code & 1) || heads != kv_heads * 3 || (kv_heads & 1) != 0 || max_rows > 8 ||
        window <= 0 || !attn_fast_arch_ok()) {
        return false;
    }
    for (int s = 0; s < num_streams; ++s) {
        // cp.async needs 16 B aligned key pieces; the chunk holds the keys of the rows of this round
        if (a.rows[s] > 0 && (!a.chunk[s] || (reinterpret_cast<uintptr_t>(a.chunk[s]) & 15u) != 0 ||
                              (reinterpret_cast<uintptr_t>(a.ring[s]) & 15u) != 0)) {
            return false;
        }
    }
    const int rpb = (lf_rows_per_block() < max_rows) ? lf_rows_per_block() : max_rows;
    dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>((max_rows + rpb - 1) / rpb),
              static_cast<unsigned>(num_streams));
    decfix_count(kDecfixLocalAttn);
    static const int split_env = decfix_env_int("INK4060_LOCAL_SPLIT", 3);
    const int split_ov = g_lf_split_override.load(std::memory_order_relaxed);
    const int layout = (rpb <= 4) ? (split_ov < 0 ? split_env : split_ov) : 0;
    const bool split = layout == 1;
    const int rpb_ov = g_lf_rpb_override.load(std::memory_order_relaxed);
    const int nmask = (layout == 3 && !(rpb_ov >= 1 && rpb_ov <= 8) && lf_rows_per_block() == 4) ? lf_narrow_mask() : 0;
    const int fit = (nmask & 1) ? decfix_local_plan_rpb(a.rows, num_streams, kv_heads) : 0;
    if (fit != 0 || (nmask & 2) != 0) {
        const int nr = fit ? fit : rpb;   // rows for each block (<= 4)
        const bool ft = (nmask & 2) != 0;
        dim3 ngrid(static_cast<unsigned>(kv_heads), static_cast<unsigned>((max_rows + nr - 1) / nr),
                   static_cast<unsigned>(num_streams));
        g_local_narrow_launches.fetch_add(1, std::memory_order_relaxed);
        if (fit) g_local_rowfit_launches.fetch_add(1, std::memory_order_relaxed);
        if (nr == 1) {
            lf_launch_narrow<1, 8>(ngrid, nr, ft, stream, a, q_scale, visit_sub_idx, window, heads, kv_heads, rel_extent, qk_clip);
        } else if (nr == 2) {
            lf_launch_narrow<2, 4>(ngrid, nr, ft, stream, a, q_scale, visit_sub_idx, window, heads, kv_heads, rel_extent, qk_clip);
        } else {
            // 3 or 4 rows for each block: the row rule gives 1 or 2, so this launch always has the full-tile paths
            // (ft). The instance <4, 2, 0> cannot be launched and is not made.
            attn_local_k4v4_verify_narrow_kernel<4, 2, 7><<<ngrid, ln_threads(nr, 4, 2), ln_smem_bytes(nr), stream>>>(
                a, q_scale, visit_sub_idx, window, heads, kv_heads, rel_extent, qk_clip, nr);
        }
    } else if (layout == 3) {
        g_local_wide2_launches.fetch_add(1, std::memory_order_relaxed);
        attn_local_k4v4_verify_wide_kernel<true><<<grid, lw_threads(rpb), lf_smem_bytes(rpb, kLwKsV2), stream>>>(
            a, q_scale, visit_sub_idx, window, heads, kv_heads, rel_extent, qk_clip, rpb);
    } else if (layout == 2) {
        attn_local_k4v4_verify_wide_kernel<false><<<grid, lw_threads(rpb), lf_smem_bytes(rpb), stream>>>(
            a, q_scale, visit_sub_idx, window, heads, kv_heads, rel_extent, qk_clip, rpb);
    } else if (split) {
        attn_local_k4v4_verify_fast_kernel<832, true><<<grid, lf_threads(rpb, true), lf_smem_bytes(rpb), stream>>>(
            a, q_scale, visit_sub_idx, window, heads, kv_heads, rel_extent, qk_clip, rpb);
    } else {
        attn_local_k4v4_verify_fast_kernel<672, false><<<grid, lf_threads(rpb, false), lf_smem_bytes(rpb), stream>>>(
            a, q_scale, visit_sub_idx, window, heads, kv_heads, rel_extent, qk_clip, rpb);
    }
    return true;
}

void launch_attn_k8v4_local_multi(
    const AttnLocalMultiArgs& a, int num_streams, const __nv_bfloat16* q_scale,
    int visit_sub_idx, int num_global_visits, int window, int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, int kv_is_k4v4, cudaStream_t stream) {
    int max_rows = 0;
    for (int s = 0; s < num_streams; ++s) max_rows = (a.rows[s] > max_rows) ? a.rows[s] : max_rows;
    if (max_rows <= 0) return;
    if (launch_attn_local_k4v4_verify_fast(a, num_streams, max_rows, q_scale, visit_sub_idx, window, heads, kv_heads,
                                           rel_extent, qk_clip, kv_is_k4v4, stream)) {
        return;
    }
    dim3 grid((max_rows + 7) / 8, kv_heads, num_streams);
    const int G = heads / kv_heads;
    if (G == 3) {
        attn_k8v4_local_multi_kernel<3><<<grid, 256, 0, stream>>>(a, q_scale, visit_sub_idx, num_global_visits, window, heads,
                                                                  kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
    } else if (G == 2) {
        attn_k8v4_local_multi_kernel<2><<<grid, 256, 0, stream>>>(a, q_scale, visit_sub_idx, num_global_visits, window, heads,
                                                                  kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
    } else {
        attn_k8v4_local_multi_kernel<1><<<grid, 256, 0, stream>>>(a, q_scale, visit_sub_idx, num_global_visits, window, heads,
                                                                  kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
    }
}

// Prefill kernel selection for A/B runs and bit-identity tests. Reference = the kernels from before the
// cp.async-staged global k3v3 attention and the table decode in the sm_89 MoE prefill: same output bits, slower.
// INK4060_PREFILL_REFERENCE=1 selects them at start; set_prefill_reference_kernels() switches at run time and
// returns the previous selection. The launchers read the selection at launch (or graph capture) time.
static std::atomic<int> g_prefill_reference{-1};

static bool prefill_reference_kernels() {
    if (reference_kernels_forced()) return true;
    int v = g_prefill_reference.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("INK4060_PREFILL_REFERENCE");
        v = (e && std::atoi(e) != 0) ? 1 : 0;
        g_prefill_reference.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

bool set_prefill_reference_kernels(bool on) {
    const bool prev = prefill_reference_kernels();
    g_prefill_reference.store(on ? 1 : 0, std::memory_order_relaxed);
    return prev;
}

// Launch counters of the prefill routing (tests check that a comparison is not reference against reference). A
// CUDA graph capture counts once; a graph replay does not count.
static std::atomic<uint64_t> g_prefill_staged_attn_launches{0};
static std::atomic<uint64_t> g_prefill_lut_moe_launches{0};
uint64_t prefill_staged_attn_launches() { return g_prefill_staged_attn_launches.load(); }

// Interleaved global k3v3 prefill attention kernel (attn_g3_prefill_il_kernel): on by default, off with
// INK4060_PREFILL_ATTN_IL=0, with set_prefill_attn_interleaved(false) or with the reference selections (then the
// cp.async-staged kernel or the reference kernel runs). Same output bits for each selection.
static std::atomic<int> g_prefill_attn_il{-1};
static std::atomic<uint64_t> g_prefill_il_attn_launches{0};
uint64_t prefill_il_attn_launches() { return g_prefill_il_attn_launches.load(); }

static bool prefill_attn_interleaved() {
    int v = g_prefill_attn_il.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("INK4060_PREFILL_ATTN_IL");
        v = (e && std::atoi(e) == 0) ? 0 : 1;
        g_prefill_attn_il.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

bool set_prefill_attn_interleaved(bool on) {
    const bool prev = prefill_attn_interleaved();
    g_prefill_attn_il.store(on ? 1 : 0, std::memory_order_relaxed);
    return prev;
}

// The interleaved kernel needs 80,960 B of dynamic shared memory: raise the limit of the instantiation once.
// False when the device refuses it (the launcher then uses the staged kernel).
// The result is cached for the process: the engine uses one device and one CUDA context.
template <int G>
static bool g3_il_smem_ready() {
    static const bool ok = cudaFuncSetAttribute(attn_g3_prefill_il_kernel<G, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                kG3IlSmemBytes) == cudaSuccess;
    return ok;
}
// The same for the instantiation that makes the relative bias in the kernel (99,392 B).
template <int G>
static bool g3_il_rb_smem_ready() {
    static const bool ok = [] {
        const bool r = cudaFuncSetAttribute(attn_g3_prefill_il_kernel<G, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kG3IlRbSmemBytes) == cudaSuccess;
        if (!r) (void)cudaGetLastError();
        return r;
    }();
    return ok;
}

// Tail split of the interleaved global k3v3 prefill attention (attn_g3_prefill_tail_kernel): two launches, planned
// so that the SMs without a full CTA in the last wave of the main launch run short CTAs. On by default on compute
// capability 8.9; off with
// INK4060_PREFILL_ATTN_TAIL=0, with set_prefill_attn_tail_split(0), with the interleaved kernel off or with the
// reference selections. Same output bits for each selection.
// The plan assumes one CTA per SM (80,960 B of shared memory per CTA). n_cta = w * S + r CTAs (0 < r < S): the last
// S CTAs are split; each runs its last split_tiles tiles in the main launch, 1 / den of its tiles with
// den = ceil(S / (S - r)), so that den short CTAs fit in the time of one full CTA. The factor 85 / 100 pays for
// the start of a short CTA and for its tiles near the diagonal (measured at 1024 and 512 rows). Below
// kG3TailMinTiles short tiles the second launch costs more than the idle SMs (measured at 1024 rows: no gain at 8K
// positions, a gain at 16K; the limit starts the split at about 13.9K positions for 1024 rows and at about 28.4K
// for 512 rows). Other row counts use the same rule without a measurement.
constexpr int kG3TailMinTiles = 64;
static std::atomic<int> g_prefill_attn_tail{-1};
static std::atomic<int> g_prefill_attn_tail_sms{0};
static std::atomic<int> g_prefill_attn_tail_min_tiles{kG3TailMinTiles};
static std::atomic<uint64_t> g_prefill_tail_attn_launches{0};
uint64_t prefill_tail_attn_launches() { return g_prefill_tail_attn_launches.load(); }

static bool prefill_attn_tail_split() {
    static const bool env_on = [] { const char* e = std::getenv("INK4060_PREFILL_ATTN_TAIL"); return !(e && e[0] == '0'); }();
    const int ov = g_prefill_attn_tail.load(std::memory_order_relaxed);
    return (ov < 0 ? env_on : ov != 0) && attn_fast_arch_ok();
}

int set_prefill_attn_tail_split(int mode) { return g_prefill_attn_tail.exchange(mode < 0 ? -1 : (mode != 0 ? 1 : 0)); }

static int g3_device_sms() {
    static const int n = [] {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        return v;
    }();
    return n;
}

void set_prefill_attn_tail_plan(int sms, int min_tiles) {
    g_prefill_attn_tail_sms.store(sms > 0 ? std::min(sms, g3_device_sms()) : 0);
    g_prefill_attn_tail_min_tiles.store(min_tiles > 0 ? min_tiles : kG3TailMinTiles);
}

// False: no split (the grid fits in one wave, has no partial wave, or the short part is too small).
static bool g3_tail_plan(int n_cta, int pos0, int rows, int* sms, int* split_first, int* split_tiles) {
    const int ov = g_prefill_attn_tail_sms.load(std::memory_order_relaxed);
    const int S = ov > 0 ? ov : g3_device_sms();
    if (S <= 0 || n_cta <= S || n_cta % S == 0) return false;
    const int idle = S - n_cta % S;
    const int den = (S + idle - 1) / idle;
    const int tiles = (pos0 + rows / 2) / 64 + 1;
    *sms = S;
    *split_first = n_cta - S;
    *split_tiles = static_cast<int>(static_cast<int64_t>(tiles) * 85 / (100 * den));
    return *split_tiles >= g_prefill_attn_tail_min_tiles.load(std::memory_order_relaxed);
}

// The carried state of the split CTAs: one buffer per CUDA stream, made at the first split launch of the stream:
// SMs * 256 * kG3CarryFloats floats (2.26 MiB for 34 SMs). The two launches of a split are enqueued under
// g_g3_tail_mu, so they are adjacent on their stream also when two host threads use it. nullptr when the
// allocation fails (the launcher then does not split on this stream; it does not try again). Not for a CUDA graph
// capture: a replay on another stream, or two replays at a time, would share the buffer (the launcher takes this
// route only without d_meta, and the engine captures no prefill launch). The caller holds g_g3_tail_mu.
static std::mutex g_g3_tail_mu;
static std::unordered_map<cudaStream_t, float*> g_g3_tail_carry;
static float* g3_tail_carry(cudaStream_t stream) {
    auto it = g_g3_tail_carry.find(stream);
    if (it != g_g3_tail_carry.end()) return it->second;
    float* p = nullptr;
    if (cudaMalloc(&p, static_cast<size_t>(g3_device_sms()) * 256 * kG3CarryFloats * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        p = nullptr;
    }
    g_g3_tail_carry.emplace(stream, p);
    return p;
}

size_t release_prefill_attn_tail_buffers() {
    std::lock_guard<std::mutex> lock(g_g3_tail_mu);
    size_t n = 0;
    for (auto& kv : g_g3_tail_carry) {
        if (kv.second) {
            cudaFree(kv.second);
            ++n;
        }
    }
    g_g3_tail_carry.clear();
    return n;
}

template <int G>
static bool g3_tail_smem_ready() {
    static const bool ok = [] {
        const bool r = cudaFuncSetAttribute(attn_g3_prefill_tail_kernel<G, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kG3IlSmemBytes) == cudaSuccess &&
                       cudaFuncSetAttribute(attn_g3_prefill_tail_kernel<G, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kG3IlSmemBytes) == cudaSuccess;
        if (!r) (void)cudaGetLastError();
        return r;
    }();
    return ok;
}

// The two launches of the tail split. False: not launched (the caller launches the whole kernel).
template <int G>
static bool launch_g3_tail_split(dim3 grid, cudaStream_t stream, const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale,
                                 const __nv_bfloat16* rel_tab, const __nv_bfloat16* sink, const __nv_bfloat16* gate,
                                 const uint8_t* kv_base, const uint8_t* host_kv_slab, int32_t vram_blocks,
                                 const int32_t* block_table, __nv_bfloat16* out, int pos0, int rows, int visit_sub_idx,
                                 int num_global_visits, int heads, int kv_heads, int rel_extent, float qk_clip, float floor_pos,
                                 float alpha, int k4v4) {
    int sms = 0, first = 0, tiles = 0;
    if (!prefill_attn_tail_split() || !g3_tail_plan(static_cast<int>(grid.x * grid.y), pos0, rows, &sms, &first, &tiles) ||
        !g3_tail_smem_ready<G>())
        return false;
    std::lock_guard<std::mutex> lock(g_g3_tail_mu);
    float* carry = g3_tail_carry(stream);
    if (!carry) return false;
    g_prefill_tail_attn_launches.fetch_add(1);
    attn_g3_prefill_tail_kernel<G, 1><<<dim3(sms, 1), 256, kG3IlSmemBytes, stream>>>(
        q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, out, pos0, rows, visit_sub_idx,
        num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, k4v4, carry, first, tiles);
    attn_g3_prefill_tail_kernel<G, 0><<<grid, 256, kG3IlSmemBytes, stream>>>(
        q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, out, pos0, rows, visit_sub_idx,
        num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, k4v4, carry, first, tiles);
    return true;
}

uint64_t prefill_lut_moe_launches() { return g_prefill_lut_moe_launches.load(); }
static std::atomic<uint64_t> g_prefill_tr_moe_launches{0};
uint64_t prefill_tr_moe_launches() { return g_prefill_tr_moe_launches.load(); }

// Local (SWA) prefill attention with cp.async-staged raw KV and relative bias (attn_local_prefill_staged_kernel,
// bit-identical to attn_k8v4_prefill_tc_kernel<false, G>). On by default; INK4060_LOCAL_PF_STAGED=0 keeps the
// previous kernel. set_local_prefill_staged_override: -1 = environment, 0 = off, 1 = on. The prefill reference
// selection (INK4060_PREFILL_REFERENCE=1, set_prefill_reference_kernels) and INK4060_REFERENCE_KERNELS=1 win.
static std::atomic<int> g_local_pf_staged_override{-1};
static std::atomic<uint64_t> g_local_pf_staged_launches{0};
void set_local_prefill_staged_override(int mode) { g_local_pf_staged_override.store(mode); }
uint64_t prefill_staged_local_launches() { return g_local_pf_staged_launches.load(); }
static bool local_pf_staged_on() {
    static const bool env_on = [] { const char* e = std::getenv("INK4060_LOCAL_PF_STAGED"); return !(e && e[0] == '0'); }();
    if (prefill_reference_kernels()) return false;
    const int ov = g_local_pf_staged_override.load(std::memory_order_relaxed);
    return ov < 0 ? env_on : ov != 0;
}
// The staged kernel needs more than 48 KiB of dynamic shared memory: opt in once per instantiation.
template <int G>
static bool local_pf_smem_ok() {
    static const bool ok = [] {
        const bool r = cudaFuncSetAttribute(attn_local_prefill_staged_kernel<G, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(kLpfSmemBytes)) == cudaSuccess;
        if (!r) (void)cudaGetLastError();
        return r;
    }();
    return ok;
}
// The same for the instantiation that makes the relative bias in the kernel.
template <int G>
static bool local_pf_rb_smem_ok() {
    static const bool ok = [] {
        const bool r = cudaFuncSetAttribute(attn_local_prefill_staged_kernel<G, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(kLpfRbSmemBytes)) == cudaSuccess;
        if (!r) (void)cudaGetLastError();
        return r;
    }();
    return ok;
}
// rel_r != nullptr: the kernel makes the bias from rel_r and rel_proj (the caller checked local_pf_rb_smem_ok<G>()).
template <int G>
static bool launch_local_pf_staged(dim3 grid, cudaStream_t stream, const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale,
                                   const __nv_bfloat16* rel_tab, const __nv_bfloat16* sink, const __nv_bfloat16* gate,
                                   const uint8_t* kv_base, const uint8_t* swa_chunk_kv, __nv_bfloat16* out, int pos0,
                                   int rows, int visit_sub_idx, int window, int heads, int kv_heads, int rel_extent,
                                   float qk_clip, const float* rel_r = nullptr, const __nv_bfloat16* rel_proj = nullptr) {
    if (rel_r) {
        g_local_pf_staged_launches.fetch_add(1);
        attn_local_prefill_staged_kernel<G, 1><<<grid, 256, kLpfRbSmemBytes, stream>>>(
            q_raw, q_scale, nullptr, rel_r, rel_proj, sink, gate, kv_base, swa_chunk_kv, out, pos0, rows, visit_sub_idx,
            window, heads, kv_heads, rel_extent, qk_clip);
        return true;
    }
    if (!local_pf_smem_ok<G>()) return false;
    g_local_pf_staged_launches.fetch_add(1);
    attn_local_prefill_staged_kernel<G, 0><<<grid, 256, kLpfSmemBytes, stream>>>(
        q_raw, q_scale, rel_tab, nullptr, nullptr, sink, gate, kv_base, swa_chunk_kv, out, pos0, rows, visit_sub_idx,
        window, heads, kv_heads, rel_extent, qk_clip);
    return true;
}

// Relative bias made in the prefill attention kernels (rel_r_prefill_kernel + the RB = 1 instantiations of
// attn_local_prefill_staged_kernel and attn_g3_prefill_il_kernel) instead of the materialised rel table.
// INK4060_REL_INLINE=<mask>: bit 0 = local visits, bit 1 = global visits; default 1; 0 keeps the table.
// The global part is off by default: measured alone (1024 rows) it gains 0.36 ms per visit at position 0 and costs
// 0.05 ms at 36K and 0.79 ms at 72K (the tiles without bias run slower in that instantiation).
// set_prefill_rel_inline_override: -1 = environment, else the mask. The prefill reference selection and
// INK4060_REFERENCE_KERNELS=1 win. Same output bits for each mask.
static constexpr int REL_INLINE_DEFAULT = 1;
static std::atomic<int> g_rel_inline_override{-1};
static std::atomic<uint64_t> g_rel_inline_launches{0};
void set_prefill_rel_inline_override(int mask) { g_rel_inline_override.store(mask < 0 ? -1 : (mask & 3)); }
uint64_t prefill_rel_inline_launches() { return g_rel_inline_launches.load(); }
bool prefill_rel_inline_on(bool is_global) {
    static const int env_mask = [] {
        const char* e = std::getenv("INK4060_REL_INLINE");
        return e ? (std::atoi(e) & 3) : REL_INLINE_DEFAULT;
    }();
    if (prefill_reference_kernels()) return false;
    const int ov = g_rel_inline_override.load(std::memory_order_relaxed);
    return (((ov < 0) ? env_mask : ov) & (is_global ? 2 : 1)) != 0;
}

// Transposed remainder tile in the MoE prefill kernels (template parameter TR): a mask, bit 0 = NF3 launchers,
// bit 1 = NVFP4 launchers. Same output bits for each mask in the tests. Default: MOE_PREFILL_TR_DEFAULT (off: the
// bit identity of the transposed tile needs the mma result to be the same when A and B are swapped, which PTX does
// not specify; the gain is about 0.3% of a prefill chunk), or the value of INK4060_MOE_PF_TR when set.
static constexpr int MOE_PREFILL_TR_DEFAULT = 0;
static std::atomic<int> g_moe_prefill_tr{-1};

static int moe_prefill_transposed_mask() {
    if (reference_kernels_forced()) return 0;
    int v = g_moe_prefill_tr.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("INK4060_MOE_PF_TR");
        v = e ? (std::atoi(e) & 3) : MOE_PREFILL_TR_DEFAULT;
        g_moe_prefill_tr.store(v, std::memory_order_relaxed);
    }
    return v;
}

int set_moe_prefill_transposed(int mask) {
    const int prev = moe_prefill_transposed_mask();
    g_moe_prefill_tr.store(mask & 3, std::memory_order_relaxed);
    return prev;
}

// Wide MoE prefill kernel (moe_prefill_wide_kernel): a mask, bit 0 = NF3 launchers, bit 1 = NVFP4 launchers,
// bit 2 = two-pair fragment decode (decode4) in the wide kernel.
// Default 7, or the value of INK4060_MOE_PF_WIDE when set (0 = the 128-thread table-decode kernels, 3 = the wide
// kernel with the one-pair decode). Off under the master switch and under the prefill reference selection. A
// launcher with its transposed-tile bit set keeps the 128-thread kernel (the wide kernel has no transposed tile).
static constexpr int MOE_PREFILL_WIDE_DEFAULT = 7;
static std::atomic<int> g_moe_prefill_wide{-1};
static std::atomic<uint64_t> g_prefill_wide_moe_launches{0};
uint64_t prefill_wide_moe_launches() { return g_prefill_wide_moe_launches.load(); }
static std::atomic<uint64_t> g_prefill_dec4_moe_launches{0};
uint64_t prefill_dec4_moe_launches() { return g_prefill_dec4_moe_launches.load(); }

static int moe_prefill_wide_mask() {
    if (reference_kernels_forced() || !attn_fast_arch_ok()) return 0;   // verified bit for bit on compute capability 8.9 only
    int v = g_moe_prefill_wide.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("INK4060_MOE_PF_WIDE");
        v = e ? (std::atoi(e) & 7) : MOE_PREFILL_WIDE_DEFAULT;
        g_moe_prefill_wide.store(v, std::memory_order_relaxed);
    }
    return v;
}

int set_moe_prefill_wide(int mask) {
    const int prev = moe_prefill_wide_mask();
    g_moe_prefill_wide.store(mask < 0 ? -1 : (mask & 7), std::memory_order_relaxed);  // negative: default / environment
    return prev;
}

void launch_attn_k8v4_prefill(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* rel_tab,
    const __nv_bfloat16* sink, const __nv_bfloat16* gate,
    const uint8_t* kv_base, const int32_t* block_table, const uint8_t* swa_chunk_kv, __nv_bfloat16* out,
    int pos0, int rows, int is_global, int visit_sub_idx, int num_global_visits, int window,
    int heads, int kv_heads, int rel_extent, float qk_clip, float floor_pos, float alpha,
    cudaStream_t stream,
    const uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4,
    const DecodeStepMeta* d_meta, const RelInlineSrc* rel_src) {
    if (rows <= 0) return;
    const int G = heads / kv_heads;
    const auto a16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
    const bool tc = !d_meta && rows > 8 && (G == 1 || G == 2 || G == 3);
    // Global k3v3: cp.async-staged kernel (bit-identical). It copies 16 B pieces, so each token must start
    // on a 16 B boundary: 104 * kv_heads B per token and 16 B aligned slabs.
    const bool staged = tc && !prefill_reference_kernels() && is_global && (kv_is_k4v4 & 2) && (kv_heads % 2 == 0) &&
                        a16(kv_base) && a16(host_kv_slab);
    // Local 4-bit keys: cp.async-staged kernel (bit-identical). 16 B pieces need even kv_heads (144 B per KV
    // head and token) and 16 B aligned ring and chunk; the slot arithmetic needs window >= 64.
    const bool local_staged = tc && !is_global && (kv_is_k4v4 & 1) && (kv_heads % 2 == 0) && window >= 64 && a16(kv_base) &&
                              a16(swa_chunk_kv) && local_pf_staged_on();
    // rel_src: the rel table is not made yet. The staged local kernel and the interleaved global kernel make the
    // bias from the compact form (r of each (row, head) in the scratch buffer + rel_proj); every other route gets
    // the table here, so the output does not depend on the route.
    const float* rel_r = nullptr;
    if (rel_src) {
        rel_tab = rel_src->scratch;
        const bool shape_ok = prefill_rel_inline_on(is_global != 0) && heads == kv_heads * G && rel_src->d_rel == kRelbDrel &&
                              rel_extent >= 8 && rel_extent % 8 == 0 && a16(rel_src->rel_proj) && a16(rel_src->scratch) &&
                              static_cast<size_t>(kv_heads) * kRelbRStride * sizeof(float) <=
                                  static_cast<size_t>(heads) * rel_extent * sizeof(__nv_bfloat16);
        const bool route_ok =
            staged ? (prefill_attn_interleaved() &&
                      (G == 3 ? g3_il_rb_smem_ready<3>() : G == 2 ? g3_il_rb_smem_ready<2>() : g3_il_rb_smem_ready<1>()))
                   : (local_staged &&
                      (G == 3 ? local_pf_rb_smem_ok<3>() : G == 2 ? local_pf_rb_smem_ok<2>() : local_pf_rb_smem_ok<1>()));
        if (shape_ok && route_ok) {
            rel_r = reinterpret_cast<const float*>(rel_src->scratch);
            g_rel_inline_launches.fetch_add(1);
            rel_r_prefill_kernel<<<(rows * heads + 7) / 8, 256, 0, stream>>>(
                rel_src->rel_raw, rel_src->rel_scale, reinterpret_cast<float*>(rel_src->scratch), pos0, rows, heads, kv_heads,
                rel_src->d_rel, is_global, rel_src->rel_clip, floor_pos, alpha);
        } else {
            launch_rel_table_prefill(rel_src->rel_raw, rel_src->rel_scale, rel_src->rel_proj, pos0, rel_src->scratch, rows,
                                     heads, rel_src->d_rel, rel_extent, is_global, rel_src->rel_clip, floor_pos, alpha,
                                     stream, d_meta);
        }
    }
    if (tc) {
        dim3 tc_grid((rows * G + 127) / 128, kv_heads);
        if (staged) {
            g_prefill_staged_attn_launches.fetch_add(1);
            if (rel_r) {
                const __nv_bfloat16* rp = rel_src->rel_proj;
                g_prefill_il_attn_launches.fetch_add(1);
                if (G == 3) {
                    attn_g3_prefill_il_kernel<3, 1><<<tc_grid, 256, kG3IlRbSmemBytes, stream>>>(
                        q_raw, q_scale, nullptr, rel_r, rp, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, out, pos0,
                        rows, visit_sub_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
                } else if (G == 2) {
                    attn_g3_prefill_il_kernel<2, 1><<<tc_grid, 256, kG3IlRbSmemBytes, stream>>>(
                        q_raw, q_scale, nullptr, rel_r, rp, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, out, pos0,
                        rows, visit_sub_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
                } else {
                    attn_g3_prefill_il_kernel<1, 1><<<tc_grid, 256, kG3IlRbSmemBytes, stream>>>(
                        q_raw, q_scale, nullptr, rel_r, rp, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, out, pos0,
                        rows, visit_sub_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
                }
                return;
            }
            if (prefill_attn_interleaved() &&
                (G == 3 ? g3_il_smem_ready<3>() : G == 2 ? g3_il_smem_ready<2>() : g3_il_smem_ready<1>())) {
                g_prefill_il_attn_launches.fetch_add(1);
                const bool tail =
                    G == 3 ? launch_g3_tail_split<3>(tc_grid, stream, q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab,
                                                     vram_blocks, block_table, out, pos0, rows, visit_sub_idx, num_global_visits,
                                                     heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4)
                    : G == 2 ? launch_g3_tail_split<2>(tc_grid, stream, q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab,
                                                       vram_blocks, block_table, out, pos0, rows, visit_sub_idx, num_global_visits,
                                                       heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4)
                             : launch_g3_tail_split<1>(tc_grid, stream, q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab,
                                                       vram_blocks, block_table, out, pos0, rows, visit_sub_idx, num_global_visits,
                                                       heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
                if (tail) return;
                if (G == 3) {
                    attn_g3_prefill_il_kernel<3, 0><<<tc_grid, 256, kG3IlSmemBytes, stream>>>(
                        q_raw, q_scale, rel_tab, nullptr, nullptr, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, out,
                        pos0, rows, visit_sub_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
                } else if (G == 2) {
                    attn_g3_prefill_il_kernel<2, 0><<<tc_grid, 256, kG3IlSmemBytes, stream>>>(
                        q_raw, q_scale, rel_tab, nullptr, nullptr, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, out,
                        pos0, rows, visit_sub_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
                } else {
                    attn_g3_prefill_il_kernel<1, 0><<<tc_grid, 256, kG3IlSmemBytes, stream>>>(
                        q_raw, q_scale, rel_tab, nullptr, nullptr, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, out,
                        pos0, rows, visit_sub_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
                }
                return;
            }
            if (G == 3) {
                attn_g3_prefill_tc_kernel<3><<<tc_grid, 256, 0, stream>>>(
                    q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, out, pos0, rows,
                    visit_sub_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
            } else if (G == 2) {
                attn_g3_prefill_tc_kernel<2><<<tc_grid, 256, 0, stream>>>(
                    q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, out, pos0, rows,
                    visit_sub_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
            } else {
                attn_g3_prefill_tc_kernel<1><<<tc_grid, 256, 0, stream>>>(
                    q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, out, pos0, rows,
                    visit_sub_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
            }
            return;
        }
        // The staged local kernel with the bias from the table copies 16 B bias pieces: 16 B aligned bias rows
        // (rel_extent >= 8, a multiple of 8).
        if (local_staged &&
            (rel_r || rel_tab == nullptr || (a16(rel_tab) && rel_extent >= 8 && rel_extent % 8 == 0))) {
            const __nv_bfloat16* rp = rel_r ? rel_src->rel_proj : nullptr;
            const bool done =
                G == 3 ? launch_local_pf_staged<3>(tc_grid, stream, q_raw, q_scale, rel_tab, sink, gate, kv_base, swa_chunk_kv,
                                                   out, pos0, rows, visit_sub_idx, window, heads, kv_heads, rel_extent, qk_clip,
                                                   rel_r, rp)
                : G == 2 ? launch_local_pf_staged<2>(tc_grid, stream, q_raw, q_scale, rel_tab, sink, gate, kv_base, swa_chunk_kv,
                                                     out, pos0, rows, visit_sub_idx, window, heads, kv_heads, rel_extent, qk_clip,
                                                     rel_r, rp)
                         : launch_local_pf_staged<1>(tc_grid, stream, q_raw, q_scale, rel_tab, sink, gate, kv_base, swa_chunk_kv,
                                                     out, pos0, rows, visit_sub_idx, window, heads, kv_heads, rel_extent, qk_clip,
                                                     rel_r, rp);
            if (done) return;
        }
        if (is_global) {
            if (G == 3) {
                attn_k8v4_prefill_tc_kernel<true, 3><<<tc_grid, 256, 0, stream>>>(
                    q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, nullptr, out, pos0, rows,
                    visit_sub_idx, num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
            } else if (G == 2) {
                attn_k8v4_prefill_tc_kernel<true, 2><<<tc_grid, 256, 0, stream>>>(
                    q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, nullptr, out, pos0, rows,
                    visit_sub_idx, num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
            } else {
                attn_k8v4_prefill_tc_kernel<true, 1><<<tc_grid, 256, 0, stream>>>(
                    q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, nullptr, out, pos0, rows,
                    visit_sub_idx, num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
            }
        } else {
            if (G == 3) {
                attn_k8v4_prefill_tc_kernel<false, 3><<<tc_grid, 256, 0, stream>>>(
                    q_raw, q_scale, rel_tab, sink, gate, kv_base, nullptr, 0, nullptr, swa_chunk_kv, out, pos0, rows,
                    visit_sub_idx, num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
            } else if (G == 2) {
                attn_k8v4_prefill_tc_kernel<false, 2><<<tc_grid, 256, 0, stream>>>(
                    q_raw, q_scale, rel_tab, sink, gate, kv_base, nullptr, 0, nullptr, swa_chunk_kv, out, pos0, rows,
                    visit_sub_idx, num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
            } else {
                attn_k8v4_prefill_tc_kernel<false, 1><<<tc_grid, 256, 0, stream>>>(
                    q_raw, q_scale, rel_tab, sink, gate, kv_base, nullptr, 0, nullptr, swa_chunk_kv, out, pos0, rows,
                    visit_sub_idx, num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4);
            }
        }
        return;
    }
    dim3 grid((rows + 7) / 8, kv_heads);
    if (is_global) {
        if (G == 3) {
            attn_k8v4_prefill_kernel<true, 3><<<grid, 256, 0, stream>>>(
                q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, nullptr, out, pos0, rows,
                visit_sub_idx, num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4, d_meta);
        } else if (G == 2) {
            attn_k8v4_prefill_kernel<true, 2><<<grid, 256, 0, stream>>>(
                q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, nullptr, out, pos0, rows,
                visit_sub_idx, num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4, d_meta);
        } else {
            attn_k8v4_prefill_kernel<true, 1><<<grid, 256, 0, stream>>>(
                q_raw, q_scale, rel_tab, sink, gate, kv_base, host_kv_slab, vram_blocks, block_table, nullptr, out, pos0, rows,
                visit_sub_idx, num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4, d_meta);
        }
    } else {
        if (G == 3) {
            attn_k8v4_prefill_kernel<false, 3><<<grid, 256, 0, stream>>>(
                q_raw, q_scale, rel_tab, sink, gate, kv_base, nullptr, 0, nullptr, swa_chunk_kv, out, pos0, rows,
                visit_sub_idx, num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4, d_meta);
        } else if (G == 2) {
            attn_k8v4_prefill_kernel<false, 2><<<grid, 256, 0, stream>>>(
                q_raw, q_scale, rel_tab, sink, gate, kv_base, nullptr, 0, nullptr, swa_chunk_kv, out, pos0, rows,
                visit_sub_idx, num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4, d_meta);
        } else {
            attn_k8v4_prefill_kernel<false, 1><<<grid, 256, 0, stream>>>(
                q_raw, q_scale, rel_tab, sink, gate, kv_base, nullptr, 0, nullptr, swa_chunk_kv, out, pos0, rows,
                visit_sub_idx, num_global_visits, window, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4, d_meta);
        }
    }
}


// Diagnostic: one thread spins for ~us microseconds of wall time (holds the stream so later launches queue up).
__device__ __forceinline__ unsigned long long gpu_globaltimer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void gpu_spin_kernel(unsigned long long ns) {
    const unsigned long long t0 = gpu_globaltimer_ns();
    while (gpu_globaltimer_ns() - t0 < ns) {
    }
}

void launch_gpu_spin_us(int us, cudaStream_t stream) {
    gpu_spin_kernel<<<1, 1, 0, stream>>>(static_cast<unsigned long long>(us) * 1000ULL);
}

// Diagnostic (INK4060_HASH_TRACE): order-independent 64-bit hash of up to 4 byte ranges (one block each).
__global__ void __launch_bounds__(256) hash4_kernel(HashJob4 j, unsigned long long* __restrict__ out) {
    const int s = static_cast<int>(blockIdx.x);
    const uint32_t* p = static_cast<const uint32_t*>(j.p[s]);
    const size_t n = j.bytes[s] / 4;
    unsigned long long acc = 0;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        unsigned long long x = static_cast<unsigned long long>(p[i]) ^ ((i + 1) * 0x9E3779B97F4A7C15ULL);
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 29;
        acc += x;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ unsigned long long sh[8];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long t = 0;
        for (int w = 0; w < 8; ++w) t += sh[w];
        out[s] = t;
    }
}

void launch_hash4(const HashJob4& j, int n, unsigned long long* out, cudaStream_t stream) {
    if (n <= 0) return;
    hash4_kernel<<<n, 256, 0, stream>>>(j, out);
}

// INK4060_DENSE_M16=0 sends rows 2..16 to the 64x64-tile prefill kernel; INK4060_DENSE_SMEM=0 keeps the m16 tiles
// on the direct-load kernel instead of the shared-memory staged one.
static bool dense_m16_enabled() {
    static const bool v = [] { const char* e = std::getenv("INK4060_DENSE_M16"); return !(e && e[0] == '0'); }();
    return v;
}

// Row-class switch (perf/node-rowclass, see ink4060_kernels.cuh): on by default since 2026-12-09; INK4060_ROWCLASS16=0
// gives the row rules of before (other output bits for decode launches of 1..15 rows).
static std::atomic<int> g_rowclass16_override{-1};
static std::atomic<uint64_t> g_rowclass16_launches{0};
static thread_local bool t_rowclass16_decode_scope = false;
void set_rowclass16_override(int mode) { g_rowclass16_override.store(mode); }
bool set_rowclass16_decode_scope(bool decode) {
    const bool prev = t_rowclass16_decode_scope;
    t_rowclass16_decode_scope = decode;
    return prev;
}
uint64_t rowclass16_launches() { return g_rowclass16_launches.load(); }
bool rowclass16_on() {
    static const bool env_on = rowclass16_from_text(std::getenv("INK4060_ROWCLASS16"));
    if (!t_rowclass16_decode_scope || reference_kernels_forced()) return false;
    const int ov = g_rowclass16_override.load(std::memory_order_relaxed);
    return ov < 0 ? env_on : ov != 0;
}
bool rowclass16_route() {
    if (!rowclass16_on()) return false;
    g_rowclass16_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// Single-stream verify local attention on the launcher of the fused round (see ink4060_kernels.cuh): same bits.
static std::atomic<int> g_solo_local_fast_override{-1};
static std::atomic<uint64_t> g_solo_local_fast_launches{0};
void set_solo_local_fast_override(int mode) { g_solo_local_fast_override.store(mode); }
uint64_t solo_local_fast_launches() { return g_solo_local_fast_launches.load(); }
bool solo_local_fast_route() {
    static const bool env_on = [] { const char* e = std::getenv("INK4060_SOLO_LOCAL_FAST"); return !(e && e[0] == '0'); }();
    if (reference_kernels_forced()) return false;
    const int ov = g_solo_local_fast_override.load(std::memory_order_relaxed);
    if (!(ov < 0 ? env_on : ov != 0)) return false;
    g_solo_local_fast_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}
static bool q6_m16_smem_ok(const void* lo4, const void* hi2, const void* scales, int K) {
    static const bool on = [] { const char* e = std::getenv("INK4060_DENSE_SMEM"); return !(e && e[0] == '0'); }();
    const uintptr_t a = reinterpret_cast<uintptr_t>(lo4) | reinterpret_cast<uintptr_t>(hi2) | reinterpret_cast<uintptr_t>(scales);
    return on && (K & 255) == 0 && (a & 15u) == 0;
}

// Wide-tile Q6 prefill GEMM (gemm_q6_g32_pf_wide_kernel, bit-identical to gemm_q6_g32_prefill_kernel). Used on
// sm_89 for rows > 16, K % 64 == 0 with 16 B aligned x / lo4 / hi2 and 4 B aligned scales. INK4060_DENSE_PF=0 or the master
// switch INK4060_REFERENCE_KERNELS=1 keeps the 64x64-tile kernel. Override: -1 = environment, 0 = off, 1 = on.
static std::atomic<int> g_dense_pf_override{-1};
static std::atomic<uint64_t> g_dense_pf_launches{0};
void set_dense_pf_wide_override(int mode) { g_dense_pf_override.store(mode); }
uint64_t dense_pf_wide_launches() { return g_dense_pf_launches.load(); }
static bool dense_pf_wide_on(int K) {
    static const bool env_on = [] { const char* e = std::getenv("INK4060_DENSE_PF"); return !(e && e[0] == '0'); }();
    const int ov = g_dense_pf_override.load(std::memory_order_relaxed);
    return K > 0 && (K & 63) == 0 && !reference_kernels_forced() && (ov < 0 ? env_on : ov != 0) && attn_fast_arch_ok();
}
// Few rows with many columns stay on the 64x64-tile kernel: the single wide launch (64 x 128 tiles) is slower there.
// Measured with 32 rows, cold L2: N 9216, K 2304 (drafter gate / up) 0.186 ms wide against 0.143 ms; N <= 3072 is
// faster on the wide kernel at every row count (bench i2_dense, perf/integ2). The grouped launch is not affected
// (its matrices have N <= kQ6PfWideFewRowsMinN in the engine, and it is not used by the drafter).
// N above kQ6PfWideFewRowsMaxN (the unembed) was not measured and keeps the wide kernel.
constexpr int kQ6PfWideFewRows = 32;
constexpr int kQ6PfWideFewRowsMinN = 8192;
constexpr int kQ6PfWideFewRowsMaxN = 16384;
static bool q6_pf_wide_few_rows(int rows, int N) {
    return rows <= kQ6PfWideFewRows && N >= kQ6PfWideFewRowsMinN && N <= kQ6PfWideFewRowsMaxN;
}
static bool q6_pf_wide_desc_ok(const Q6LinearDesc& d) {
    const uintptr_t a16 = reinterpret_cast<uintptr_t>(d.x) | reinterpret_cast<uintptr_t>(d.lo4) | reinterpret_cast<uintptr_t>(d.hi2);
    return d.N > 0 && (a16 & 15u) == 0 && (reinterpret_cast<uintptr_t>(d.scales) & 3u) == 0;
}
// Tiles: NW warps x 16 columns, MT x 16 rows; n-tile major, m-tile minor, matrices one after the other.
template <int NW, int MT, int S, int MINB>
static void q6_pf_wide_launch(const Q6LinearDesc* d, int n, int rows, int K, cudaStream_t stream) {
    using C = Q6PfCfg<NW, MT>;
    constexpr int smem = C::STAGE * S;
    static_assert(smem <= 48 * 1024, "no opt-in dynamic shared memory needed");
    static const bool carveout = [] {
        return cudaFuncSetAttribute(gemm_q6_g32_pf_wide_kernel<NW, MT, S, MINB>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess;
    }();
    (void)carveout;
    Q6PfGroup G{};
    const int mtiles = (rows + C::BM - 1) / C::BM;
    int tiles = 0;
    for (int i = 0; i < n; ++i) {
        G.d[i] = d[i];
        G.tile0[i] = tiles;
        tiles += ((d[i].N + C::BN - 1) / C::BN) * mtiles;
    }
    for (int i = n; i <= kQ6GroupMax; ++i) G.tile0[i] = tiles;
    G.n = n;
    G.rows = rows;
    G.K = K;
    gemm_q6_g32_pf_wide_kernel<NW, MT, S, MINB><<<tiles, NW * 32, smem, stream>>>(G);
    g_dense_pf_launches.fetch_add(1, std::memory_order_relaxed);
}

// perf/node-speck: dense Q6 linears of a fused verify round with 17..32 rows (inside a VerifyRows32Scope, bit
// kSpeckDense). The wide-tile kernel with 2 row tiles (same output bits as every other instantiation), small column
// tiles and few blocks per SM. Measured isolated, 48 launches (one round), cold weights, RTX 4060 Ti, 32 rows:
//   q/k/v/rel/gate group: 128 x 128 tiles (the route without this path) 5.87 ms; 32-column tiles, 4 stages,
//     48 KiB of shared memory per block (2 blocks per SM) 3.89 ms; the 16-row m16 launch 3.25 ms;
//   Wo (N 2304, K 3072): 64 x 128 tiles 2.10 ms; 64-column tiles, 2 stages 1.85 ms; 16 rows 1.44 ms;
//   unembed (N > 16384): wide tiles 2.98 ms, the 64x64-tile kernel 1.59 ms (launch_gemm_q6_g32_prefill keeps
//     that kernel in the scope); 16 rows 1.51 ms.
// More blocks per SM are slower for the group (8 per SM: 6.06 ms), so the launch asks for more shared memory
// than the stages need. smem_min: dynamic shared memory per block (0 = what the stages need).
static bool speck_class_rows(int rows);
static void speck_count(int bit);
static bool speck_dense_rows(int rows, int K) {
    return speck_class_rows(rows) && speck_on(kSpeckDense) && K > 0 && (K & 63) == 0 && attn_fast_arch_ok();
}
template <int NW, int S, int MINB>
static bool speck_dense_launch(const Q6LinearDesc* d, int n, int rows, int K, int smem_min, cudaStream_t stream) {
    using C = Q6PfCfg<NW, 2>;
    constexpr int need = C::STAGE * S;
    static_assert(need <= 48 * 1024, "the stages fit without opt-in shared memory");
    static_assert(C::BM == kVerifyClassMaxRows, "one row tile holds all rows of the class (tiles = columns only)");
    const int smem = smem_min > need ? smem_min : need;
    static const bool ok = [] {
        const bool r = cudaFuncSetAttribute(gemm_q6_g32_pf_wide_kernel<NW, 2, S, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            48 * 1024) == cudaSuccess;
        if (!r) (void)cudaGetLastError();
        if (cudaFuncSetAttribute(gemm_q6_g32_pf_wide_kernel<NW, 2, S, MINB>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) !=
            cudaSuccess)
            (void)cudaGetLastError();
        return r;
    }();
    if (!ok) return false;
    for (int i = 0; i < n; ++i)
        if (!q6_pf_wide_desc_ok(d[i])) return false;
    Q6PfGroup G{};
    int tiles = 0;
    for (int i = 0; i < n; ++i) {
        G.d[i] = d[i];
        G.tile0[i] = tiles;
        tiles += (d[i].N + C::BN - 1) / C::BN;   // one row tile block (17..32 rows = 2 mma row tiles)
    }
    for (int i = n; i <= kQ6GroupMax; ++i) G.tile0[i] = tiles;
    G.n = n;
    G.rows = rows;
    G.K = K;
    gemm_q6_g32_pf_wide_kernel<NW, 2, S, MINB><<<tiles, NW * 32, smem, stream>>>(G);
    speck_count(kSpeckDense);
    return true;
}

bool launch_gemm_q6_g32_prefill_group(const Q6LinearDesc* d, int n, int rows, int K, cudaStream_t stream) {
    if (n < 1 || n > kQ6GroupMax || rows <= 16 || !dense_pf_wide_on(K)) return false;
    for (int i = 0; i < n; ++i)
        if (!q6_pf_wide_desc_ok(d[i])) return false;
    q6_pf_wide_launch<8, 8, 2, 2>(d, n, rows, K, stream);   // 128 x 128 tiles
    return true;
}

void launch_gemm_q6_g32_prefill(
    const __nv_bfloat16* x, const uint8_t* lo4, const uint8_t* hi2, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int rows, int N, int K, cudaStream_t stream) {
    if (rows <= 0 || N <= 0 || K <= 0) return;
    // Row-class switch: 1 row uses the tensor-core kernels below, as 2..16 rows do.
    if (rows == 1 && !rowclass16_route()) {
        launch_gemv_q6_g32(x, lo4, hi2, scales, out_bf16, out_fp32, N, K, stream);
        return;
    }
    // perf/w4-row1 (INK4060_ROW1 bit 1): the unembed (N > 16384) of a 1-row decode launch on the m16 shared-memory
    // kernel. Same output bits as the 64x64-tile kernel below (tests/test_rowclass.cu). Measured isolated, half of
    // the unembed (N 100,029, K 2304), 1 row: 713..750 us on the 64x64 kernel, 618..619 us here. At 16 rows this
    // kernel is slower (919..950 us), so the route is for 1 row only.
    if (rows == 1 && N > 16384 && dense_m16_enabled() && (K & 31) == 0 && q6_m16_smem_ok(lo4, hi2, scales, K) &&
        row1_route(kRow1Unembed)) {
        gemm_q6_g32_m16_smem_kernel<1><<<(N + 7) / 8, 32, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, rows, N, K);
        return;
    }
    if (dense_m16_enabled() && rows <= 16 && N <= 16384 && (K & 31) == 0) {
        const int tiles = (N + 7) / 8;
        if (q6_m16_smem_ok(lo4, hi2, scales, K)) {
            gemm_q6_g32_m16_smem_kernel<1><<<tiles, 32, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, rows, N, K);
            return;
        }
        gemm_q6_g32_m16_kernel<8><<<(tiles + 3) / 4, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, rows, N, K);
        return;
    }
    if (speck_dense_rows(rows, K)) {
        // perf/node-speck (see speck_dense_launch): N <= 16384 (Wo) 64-column tiles; above (the unembed) the 64x64 kernel
        if (N <= 16384) {
            const Q6LinearDesc d{x, lo4, hi2, scales, out_bf16, out_fp32, N};
            if (speck_dense_launch<4, 2, 4>(&d, 1, rows, K, 0, stream)) return;
        } else {
            speck_count(kSpeckDense);
            dim3 grid((N + 63) / 64, (rows + 63) / 64);
            gemm_q6_g32_prefill_kernel<<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, rows, N, K);
            return;
        }
    }
    // rows <= 16 (INK4060_DENSE_M16=0, N > 16384) and few rows with many columns keep the 64x64 kernel
    if (rows > 16 && !q6_pf_wide_few_rows(rows, N) && dense_pf_wide_on(K)) {
        const Q6LinearDesc d{x, lo4, hi2, scales, out_bf16, out_fp32, N};
        if (q6_pf_wide_desc_ok(d)) {
            q6_pf_wide_launch<8, 4, 2, 3>(&d, 1, rows, K, stream);   // 64 x 128 tiles
            return;
        }
    }
    dim3 grid((N + 63) / 64, (rows + 63) / 64);
    gemm_q6_g32_prefill_kernel<<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, rows, N, K);
}

bool launch_gemm_q6_g32_m16_group(const Q6LinearDesc* d, int n, int rows, int K, cudaStream_t stream) {
    // Only where launch_gemm_q6_g32_prefill would run the m16 tile for every matrix (rows 9..16; rows 2..8 go to the
    // batched GEMV in ModelRunner::launch_linear), so the outputs equal the separate launches bit for bit.
    // perf/node-speck: 17..32 rows of a fused verify round (same bits per row, see speck_dense_launch).
    if (n >= 1 && n <= kQ6GroupMax && speck_dense_rows(rows, K) && speck_dense_launch<2, 4, 8>(d, n, rows, K, 48 * 1024, stream)) return true;
    // Row-class switch: rows 1..8 also run the m16 tile there, so the group takes them.
    const int min_rows = rowclass16_on() ? 1 : 9;
    if (n < 1 || n > kQ6GroupMax || rows < min_rows || rows > 16 || K <= 0 || !dense_m16_enabled()) return false;
    Q6M16GroupParams P{};
    int tiles = 0;
    for (int i = 0; i < n; ++i) {
        if (d[i].N <= 0 || d[i].N > 16384 || !q6_m16_smem_ok(d[i].lo4, d[i].hi2, d[i].scales, K)) return false;
        P.d[i] = d[i];
        P.tile0[i] = tiles;
        tiles += (d[i].N + 7) / 8;
    }
    P.n = n;
    P.rows = rows;
    P.K = K;
    gemm_q6_g32_m16_group_kernel<4><<<(tiles + 3) / 4, 128, 0, stream>>>(P);
    if (rows < 9) g_rowclass16_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void launch_gemm_q8_g32_prefill(
    const __nv_bfloat16* x, const int8_t* codes, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int rows, int N, int K, cudaStream_t stream) {
    if (rows <= 0 || N <= 0 || K <= 0) return;
    if (rows == 1) {
        launch_gemv_q8_g32(x, codes, scales, out_bf16, out_fp32, N, K, stream);
        return;
    }
    dim3 grid((N + 63) / 64, (rows + 63) / 64);
    gemm_q8_g32_prefill_kernel<<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, rows, N, K);
}

void launch_gemm_bf16_prefill(
    const __nv_bfloat16* x, const __nv_bfloat16* w,
    __nv_bfloat16* out_bf16, float* out_fp32, int rows, int N, int K, cudaStream_t stream) {
    if (rows <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 63) / 64, (rows + 63) / 64);
    gemm_bf16_prefill_kernel<<<grid, 128, 0, stream>>>(x, w, out_bf16, out_fp32, rows, N, K);
}

void launch_moe_plan(
    const int32_t* pick, int32_t* items, int32_t* members, int32_t* item_count,
    int rows, int top_k, int E, int tile, cudaStream_t stream) {
    if (rows <= 0 || top_k <= 0 || E <= 0) return;
    if (d10_try_plan(pick, items, members, item_count, rows, top_k, E, tile, stream)) return;
    moe_plan_kernel<<<1, 256, 0, stream>>>(pick, items, members, item_count, rows, top_k, E, tile);
}

// Tuning knobs: INK4060_MOE_M16_UF=4|8 sets how many weight groups each warp loads ahead; INK4060_MOE_M16_NT=1|2
// sets how many n8 output tiles each warp owns (A fragments loaded once for both). Unset (0), each launcher uses its
// own default below. Every variant issues the same per-tile mma sequence, so all are bit-identical.
static int moe_m16_env(const char* name) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) : 0;
}
static int moe_m16_uf() {
    static const int v = [] { const int u = moe_m16_env("INK4060_MOE_M16_UF"); return u == 8 ? 8 : (u == 4 ? 4 : 0); }();
    return v;
}
static int moe_m16_nt() {
    static const int v = [] { const int n = moe_m16_env("INK4060_MOE_M16_NT"); return n == 2 ? 2 : (n == 1 ? 1 : 0); }();
    return v;
}
// Defaults from a sm_89 (RTX 4060 Ti) sweep, 16 rows, ~50 distinct experts (bench GB/s, old UF4/NT1 in brackets):
// NVFP4 W13 UF8/NT1 260-266 (226), NVFP4 W2 UF4/NT1 257, NF3 W13 UF8/NT2 231 (202), NF3 W2 UF4/NT2 216 (208).
struct MoeM16Cfg { int uf, nt; };
static MoeM16Cfg moe_m16_cfg(bool nf3, bool w13) {
    const int uf = moe_m16_uf(), nt = moe_m16_nt();
    const MoeM16Cfg d = nf3 ? MoeM16Cfg{w13 ? 8 : 4, 2} : MoeM16Cfg{w13 ? 8 : 4, 1};
    return {uf ? uf : d.uf, nt ? nt : d.nt};
}

// INK4060_MOE_M16_GY=n caps grid.y at n; blocks then loop over items (it += gridDim.y), so fewer blocks exit
// empty when the real item count is far below max_items. 0 (default) keeps grid.y = max_items.
static int moe_m16_grid_y(int max_items) {
    static const int v = [] {
        const char* e = std::getenv("INK4060_MOE_M16_GY");
        return e ? std::atoi(e) : 0;
    }();
    return (v > 0 && v < max_items) ? v : max_items;
}

// Table decode for the m16 MoE kernels (INK4060_MOE_M16_LUT, default on). The 8 positive products
// bf16(__fmul_rn(v, sc)) of a group are built once per group; each bf16 pair is then 3 byte permutes plus a sign
// flip. RN rounding and IEEE multiplication are sign-symmetric, so for finite scales the pairs are bit-identical to
// pack_bf16_pair(__fmul_rn(decode(q0), sc), __fmul_rn(decode(q1), sc)).
static int moe_m16_lut() {
    static const int v = [] {
        const char* e = std::getenv("INK4060_MOE_M16_LUT");
        return (e && std::atoi(e) == 0) ? 0 : 1;
    }();
    return v;
}

// Shared A-fragment gather for the grouped m16 MoE kernels: rows g and g+8 of the item (zero when absent).
struct MoeM16A {
    const uint32_t* x0;
    const uint32_t* x1;
    bool ok0, ok1;
    __device__ __forceinline__ void load(int gi, int t, uint32_t (&a)[8]) const {
        const int xo = gi * 16 + t;
        a[0] = ok0 ? __ldg(x0 + xo) : 0u;
        a[1] = ok1 ? __ldg(x1 + xo) : 0u;
        a[2] = ok0 ? __ldg(x0 + xo + 4) : 0u;
        a[3] = ok1 ? __ldg(x1 + xo + 4) : 0u;
        a[4] = ok0 ? __ldg(x0 + xo + 8) : 0u;
        a[5] = ok1 ? __ldg(x1 + xo + 8) : 0u;
        a[6] = ok0 ? __ldg(x0 + xo + 12) : 0u;
        a[7] = ok1 ? __ldg(x1 + xo + 12) : 0u;
    }
};

__device__ __forceinline__ void moe_m16_store(const float (&acc)[4], bool W13, int n_base, int N, int t,
                                              bool ok0, bool ok1, int pair0, int pair1, float gate_cap,
                                              float up_cap, __nv_bfloat16* __restrict__ out) {
    if (n_base >= N) return;
    if (W13) {
        const int M = N >> 1;
        const int m = n_base / 2 + t;
        if (m < M) {
            if (ok0) {
                const float g_bf = bf_round(acc[0]);
                const float u_bf = bf_round(acc[1]);
                const float gv = gate_cap * tanhf(g_bf / gate_cap);
                const float uv = up_cap * tanhf(u_bf / up_cap);
                const float sig = 1.0f / (1.0f + expf(-g_bf));
                out[static_cast<size_t>(pair0) * M + m] = to_bf(gv * sig * uv);
            }
            if (ok1) {
                const float g_bf = bf_round(acc[2]);
                const float u_bf = bf_round(acc[3]);
                const float gv = gate_cap * tanhf(g_bf / gate_cap);
                const float uv = up_cap * tanhf(u_bf / up_cap);
                const float sig = 1.0f / (1.0f + expf(-g_bf));
                out[static_cast<size_t>(pair1) * M + m] = to_bf(gv * sig * uv);
            }
        }
    } else {
        const int c0 = n_base + 2 * t;
        if (c0 + 1 < N) {
            if (ok0) *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(pair0) * N + c0) = __floats2bfloat162_rn(acc[0], acc[1]);
            if (ok1) *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(pair1) * N + c0) = __floats2bfloat162_rn(acc[2], acc[3]);
        }
    }
}

// perf/decfix, TAB = true: per-item scale table. The Lut8 of a weight group depends only on the E4M3 scale byte
// and on the outer scale of the expert, so a block builds the 256 tables of the item once (the same e2m1_lut /
// nf3_lut of the same sc = __fmul_rn(e4m3_dev(byte), outer): the same bits) and every group then loads its table
// from shared memory. This removes the 8 multiplies and bf16 conversions per scale from the inner loop; the m16
// kernels are limited by the instruction rate of the SM, not by DRAM. Two table buffers alternate between items,
// so one barrier per item is enough: when a warp builds the table of item i + 2, every warp has passed the
// barrier of item i + 1 and no longer reads the table of item i. 8 KB of shared memory per block.
// Measured in the fused 4-stream round (GB/s of weight bytes, best UF / NT of each variant): NVFP4 W13 262 -> 284,
// NF3 W2 219 -> 237, but NVFP4 W2 258 -> 241 and NF3 W13 235 -> 230 (the table loads are gathers in shared memory
// and they use the load port of the SM). So only NVFP4 W13 and NF3 W2 use the table by default.
// INK4060_MOE_M16_TAB=<mask> selects the kernels: 1 NVFP4 W13, 2 NVFP4 W2, 4 NF3 W13, 8 NF3 W2 (default 9).
constexpr size_t kMoeTabBytes = 2ULL * 256 * sizeof(uint4);

// Grouped NVFP4 MoE for joint verify, items of <= 16 rows (plan tile 16): each warp owns NT n8 output tiles of one
// expert over the full K, no shared-memory staging or block syncs, UF 32-groups of weights loaded ahead. Each
// distinct expert is read once per item. Per item and tile it issues the same mma sequence with the same fragment
// values as the prefill kernels for mt = 0 (cnt <= 16), so act/scratch outputs are bit-identical to them.
template <int UF, bool W13, int NT, bool LUT, bool TAB = false>
__global__ void __launch_bounds__(128) moe_nvfp4_m16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ amax,
    const float* __restrict__ outer_den,
    __nv_bfloat16* __restrict__ out,
    int top_k, int N, int K, float gate_cap, float up_cap) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 8 * NT;
    extern __shared__ __align__(16) uint4 moe_tab[];   // TAB: [2][256] Lut8 words (lo0, lo1, hi0, hi1)
    if (!TAB && n_base >= N) return;
    const int n_items = __ldg(item_count);
    int tab_par = 0;
    for (int it = static_cast<int>(blockIdx.y); it < n_items; it += static_cast<int>(gridDim.y)) {
        const int e = __ldg(items + 3 * it + 0);
        const int first = __ldg(items + 3 * it + 1);
        const int cnt = __ldg(items + 3 * it + 2);
        const float outer = __fdiv_rn(bf_round(__ldg(amax + e)), bf_round(__ldg(outer_den)));
        const uint4* const tab = moe_tab + tab_par * 256;
        if (TAB) {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint32_t sb = threadIdx.x + 128u * q;
                const Lut8 L = e2m1_lut(__fmul_rn(e4m3_dev(sb), outer));
                moe_tab[tab_par * 256 + sb] = make_uint4(L.lo0, L.lo1, L.hi0, L.hi1);
            }
            tab_par ^= 1;
            __syncthreads();
            if (n_base >= N) continue;
        }

        const uint4* rc[NT];
        const uint16_t* rs[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int n = n_base + j * 8 + g;
            const size_t er = static_cast<size_t>(e) * N + static_cast<size_t>(n < N ? n : n_base);
            rc[j] = reinterpret_cast<const uint4*>(codes + er * static_cast<size_t>(K >> 1));
            rs[j] = reinterpret_cast<const uint16_t*>(scales + er * static_cast<size_t>(K >> 4));
        }

        MoeM16A A;
        A.ok0 = g < cnt;
        A.ok1 = g + 8 < cnt;
        const int pair0 = A.ok0 ? __ldg(members + first + g) : 0;
        const int pair1 = A.ok1 ? __ldg(members + first + g + 8) : 0;
        A.x0 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(W13 ? pair0 / top_k : pair0) * K);
        A.x1 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(W13 ? pair1 / top_k : pair1) * K);
        const int bsh = 8 * t;

        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        auto dec = [&](uint32_t w, float sc) -> uint32_t {
            const uint32_t p = (w >> bsh) & 0xffu;
            return pack_bf16_pair(__fmul_rn(e2m1_dev(p & 15u), sc), __fmul_rn(e2m1_dev(p >> 4), sc));
        };
        auto do_group = [&](int gi, const uint4 (&cv)[NT], const uint32_t (&sv)[NT]) {
            uint32_t a[8];
            A.load(gi, t, a);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (TAB) {
                    const uint4 t0 = tab[sv[j] & 0xffu], t1 = tab[(sv[j] >> 8) & 0xffu];
                    Lut8 L0, L1;
                    L0.lo0 = t0.x; L0.lo1 = t0.y; L0.hi0 = t0.z; L0.hi1 = t0.w;
                    L1.lo0 = t1.x; L1.lo1 = t1.y; L1.hi0 = t1.z; L1.hi1 = t1.w;
                    mma_bf16_m16n8k16(acc[j], a[0], a[1], a[2], a[3], e2m1_pair(L0, (cv[j].x >> bsh) & 0xffu),
                                      e2m1_pair(L0, (cv[j].y >> bsh) & 0xffu));
                    mma_bf16_m16n8k16(acc[j], a[4], a[5], a[6], a[7], e2m1_pair(L1, (cv[j].z >> bsh) & 0xffu),
                                      e2m1_pair(L1, (cv[j].w >> bsh) & 0xffu));
                    continue;
                }
                const float sc0 = __fmul_rn(e4m3_dev(static_cast<uint8_t>(sv[j] & 0xffu)), outer);
                const float sc1 = __fmul_rn(e4m3_dev(static_cast<uint8_t>((sv[j] >> 8) & 0xffu)), outer);
                if (LUT) {
                    const Lut8 L0 = e2m1_lut(sc0), L1 = e2m1_lut(sc1);
                    mma_bf16_m16n8k16(acc[j], a[0], a[1], a[2], a[3], e2m1_pair(L0, (cv[j].x >> bsh) & 0xffu),
                                      e2m1_pair(L0, (cv[j].y >> bsh) & 0xffu));
                    mma_bf16_m16n8k16(acc[j], a[4], a[5], a[6], a[7], e2m1_pair(L1, (cv[j].z >> bsh) & 0xffu),
                                      e2m1_pair(L1, (cv[j].w >> bsh) & 0xffu));
                } else {
                    mma_bf16_m16n8k16(acc[j], a[0], a[1], a[2], a[3], dec(cv[j].x, sc0), dec(cv[j].y, sc0));
                    mma_bf16_m16n8k16(acc[j], a[4], a[5], a[6], a[7], dec(cv[j].z, sc1), dec(cv[j].w, sc1));
                }
            }
        };

        const int ng = K >> 5;
        int gi = 0;
        for (; gi + UF <= ng; gi += UF) {
            uint4 cv[UF][NT];
            uint32_t sv[UF][NT];
#pragma unroll
            for (int u = 0; u < UF; ++u) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    cv[u][j] = __ldg(rc[j] + gi + u);
                    sv[u][j] = __ldg(rs[j] + gi + u);
                }
            }
#pragma unroll
            for (int u = 0; u < UF; ++u) do_group(gi + u, cv[u], sv[u]);
        }
        for (; gi < ng; ++gi) {
            uint4 cv[NT];
            uint32_t sv[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                cv[j] = __ldg(rc[j] + gi);
                sv[j] = __ldg(rs[j] + gi);
            }
            do_group(gi, cv, sv);
        }
#pragma unroll
        for (int j = 0; j < NT; ++j)
            moe_m16_store(acc[j], W13, n_base + 8 * j, N, t, A.ok0, A.ok1, pair0, pair1, gate_cap, up_cap, out);
    }
}

// Grouped NF3_G32 MoE for joint verify (items <= 16 rows): same structure as moe_nvfp4_m16_kernel; fragments and
// mma sequence match the NF3 prefill kernels for mt = 0, so outputs are bit-identical to them.
template <int UF, bool W13, int NT, bool LUT, bool TAB = false>
__global__ void __launch_bounds__(128) moe_nf3_m16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint32_t* __restrict__ lo2,
    const uint32_t* __restrict__ hi1,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ outer_arr,
    __nv_bfloat16* __restrict__ out,
    int top_k, int N, int K, float gate_cap, float up_cap) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 8 * NT;
    extern __shared__ __align__(16) uint4 moe_tab[];   // TAB: [2][256] Lut8 words (lo0, lo1, hi0, hi1)
    if (!TAB && n_base >= N) return;
    const int n_items = __ldg(item_count);
    int tab_par = 0;
    for (int it = static_cast<int>(blockIdx.y); it < n_items; it += static_cast<int>(gridDim.y)) {
        const int e = __ldg(items + 3 * it + 0);
        const int first = __ldg(items + 3 * it + 1);
        const int cnt = __ldg(items + 3 * it + 2);
        const float outer = __ldg(outer_arr + e);
        const uint4* const tab = moe_tab + tab_par * 256;
        if (TAB) {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint32_t sb = threadIdx.x + 128u * q;
                const Lut8 L = nf3_lut(__fmul_rn(e4m3_dev(sb), outer));
                moe_tab[tab_par * 256 + sb] = make_uint4(L.lo0, L.lo1, L.hi0, L.hi1);
            }
            tab_par ^= 1;
            __syncthreads();
            if (n_base >= N) continue;
        }

        const size_t gpr = static_cast<size_t>(K >> 5);
        const uint2* rl[NT];
        const uint32_t* rh[NT];
        const uint8_t* rsc[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int n = n_base + j * 8 + g;
            const size_t er = static_cast<size_t>(e) * N + static_cast<size_t>(n < N ? n : n_base);
            rl[j] = reinterpret_cast<const uint2*>(lo2 + er * gpr * 2);
            rh[j] = hi1 + er * gpr;
            rsc[j] = scales + er * gpr;
        }

        MoeM16A A;
        A.ok0 = g < cnt;
        A.ok1 = g + 8 < cnt;
        const int pair0 = A.ok0 ? __ldg(members + first + g) : 0;
        const int pair1 = A.ok1 ? __ldg(members + first + g + 8) : 0;
        A.x0 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(W13 ? pair0 / top_k : pair0) * K);
        A.x1 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(W13 ? pair1 / top_k : pair1) * K);

        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        auto do_group = [&](int gi, const uint2 (&lv)[NT], const uint32_t (&hv)[NT], const uint32_t (&sv)[NT]) {
            uint32_t a[8];
            A.load(gi, t, a);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const float sc = __fmul_rn(e4m3_dev(sv[j]), outer);
                const uint32_t lx = lv[j].x, ly = lv[j].y, hi = hv[j];
                auto dec_lo = [&](int i) -> float {
                    const uint32_t q = ((lx >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
                    return __fmul_rn(nf3_decode_reg(q), sc);
                };
                auto dec_hi = [&](int i) -> float {
                    const uint32_t q = ((ly >> (2 * i)) & 3u) | (((hi >> (16 + i)) & 1u) << 2);
                    return __fmul_rn(nf3_decode_reg(q), sc);
                };
                uint32_t b0, b1, b2, b3;
                if (TAB) {
                    const uint4 tv = tab[sv[j] & 0xffu];
                    Lut8 L;
                    L.lo0 = tv.x; L.lo1 = tv.y; L.hi0 = tv.z; L.hi1 = tv.w;
                    const uint32_t xx = lx >> (4 * t), yy = ly >> (4 * t), hh = hi >> (2 * t);
                    b0 = L.pair(nf3_sel(xx, hh));
                    b1 = L.pair(nf3_sel(xx >> 16, hh >> 8));
                    b2 = L.pair(nf3_sel(yy, hh >> 16));
                    b3 = L.pair(nf3_sel(yy >> 16, hh >> 24));
                } else if (LUT) {
                    const Lut8 L = nf3_lut(sc);
                    const uint32_t xx = lx >> (4 * t), yy = ly >> (4 * t), hh = hi >> (2 * t);
                    b0 = L.pair(nf3_sel(xx, hh));
                    b1 = L.pair(nf3_sel(xx >> 16, hh >> 8));
                    b2 = L.pair(nf3_sel(yy, hh >> 16));
                    b3 = L.pair(nf3_sel(yy >> 16, hh >> 24));
                } else {
                    b0 = pack_bf16_pair(dec_lo(2 * t), dec_lo(2 * t + 1));
                    b1 = pack_bf16_pair(dec_lo(2 * t + 8), dec_lo(2 * t + 9));
                    b2 = pack_bf16_pair(dec_hi(2 * t), dec_hi(2 * t + 1));
                    b3 = pack_bf16_pair(dec_hi(2 * t + 8), dec_hi(2 * t + 9));
                }
                mma_bf16_m16n8k16(acc[j], a[0], a[1], a[2], a[3], b0, b1);
                mma_bf16_m16n8k16(acc[j], a[4], a[5], a[6], a[7], b2, b3);
            }
        };

        const int ng = K >> 5;
        int gi = 0;
        for (; gi + UF <= ng; gi += UF) {
            uint2 lv[UF][NT];
            uint32_t hv[UF][NT], sv[UF][NT];
#pragma unroll
            for (int u = 0; u < UF; ++u) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    lv[u][j] = __ldg(rl[j] + gi + u);
                    hv[u][j] = __ldg(rh[j] + gi + u);
                    sv[u][j] = __ldg(rsc[j] + gi + u);
                }
            }
#pragma unroll
            for (int u = 0; u < UF; ++u) do_group(gi + u, lv[u], hv[u], sv[u]);
        }
        for (; gi < ng; ++gi) {
            uint2 lv[NT];
            uint32_t hv[NT], sv[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                lv[j] = __ldg(rl[j] + gi);
                hv[j] = __ldg(rh[j] + gi);
                sv[j] = __ldg(rsc[j] + gi);
            }
            do_group(gi, lv, hv, sv);
        }
#pragma unroll
        for (int j = 0; j < NT; ++j)
            moe_m16_store(acc[j], W13, n_base + 8 * j, N, t, A.ok0, A.ok1, pair0, pair1, gate_cap, up_cap, out);
    }
}

// =============================================================================
// perf/node-moe2: second generation of the grouped m16 MoE kernels (W2 stage and NF3 experts, items <= 16 rows).
// Each output element gets the same mma sequence (the same 16-product chunks in the same k order, on a zero
// accumulator) with the same fragment values as moe_nvfp4_m16_kernel / moe_nf3_m16_kernel, so the outputs are
// bit-identical to them. What is different:
//  - a warp owns 16 output columns (two n8 tiles) and requests the weights of UF 32-groups at a time with wide
//    loads (NVFP4: 16 B of codes per group and 8 B of scales per 4 groups; NF3: 16 B of lo2 per 2 groups, 16 B of
//    hi1 and 4 B of scales per 4 groups). K must be a multiple of 128; a remainder of K / (32 * UF) groups runs in
//    batches of 4 groups;
//  - the fragments always come from the per-item scale table in shared memory (the table of perf/decfix), two
//    fragment pairs for each pair of table lookups (e2m1_pair2 / nf3_pair2);
//  - EARLY: the first weight batch of an item is requested before the table build and its barrier;
//  - the activation rows 8..15 are loaded only for items with more than 8 rows.
// =============================================================================
__device__ __forceinline__ uint32_t moe2_u4c(const uint4& v, int i) {
    return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

// Activation words of 32-group gi for rows g (a[0], a[2], a[4], a[6]) and g + 8 (a[1], a[3], a[5], a[7]; only
// when the item has more than 8 rows): the fragment layout of MoeM16A::load.
__device__ __forceinline__ void moe2_load_x(const MoeM16A& A, bool two, int gi, int t, uint32_t (&a)[8]) {
    const int xo = gi * 16 + t;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[2 * i] = A.ok0 ? __ldg(A.x0 + xo + 4 * i) : 0u;
        a[2 * i + 1] = 0u;
    }
    if (two) {
#pragma unroll
        for (int i = 0; i < 4; ++i) a[2 * i + 1] = A.ok1 ? __ldg(A.x1 + xo + 4 * i) : 0u;
    }
}

// The two mma steps (k 0..15, k 16..31) of one 32-group for the two n8 tiles of the warp.
// b[j][0..3]: weight fragments of tile j for the k pairs 2t, 2t + 8, 16 + 2t, 24 + 2t.
__device__ __forceinline__ void moe2_mma_group(float (&acc)[2][4], const uint32_t (&a)[8], const uint32_t (&b)[2][4]) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        mma_bf16_m16n8k16(acc[j], a[0], a[1], a[2], a[3], b[j][0], b[j][1]);
        mma_bf16_m16n8k16(acc[j], a[4], a[5], a[6], a[7], b[j][2], b[j][3]);
    }
}

template <int UF, bool W13, bool EARLY>
__global__ void __launch_bounds__(128) moe2_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ amax,
    const float* __restrict__ outer_den,
    __nv_bfloat16* __restrict__ out,
    int top_k, int N, int K, float gate_cap, float up_cap) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 16;
    const bool live = n_base < N;
    extern __shared__ __align__(16) uint4 moe_tab[];   // [2][256] Lut8 words (lo0, lo1, hi0, hi1)
    const int n_items = __ldg(item_count);
    const int ng = K >> 5;
    const uint32_t psel = static_cast<uint32_t>(t) | (static_cast<uint32_t>(t + 4) << 4);
    int tab_par = 0;
    for (int it = static_cast<int>(blockIdx.y); it < n_items; it += static_cast<int>(gridDim.y)) {
        const int e = __ldg(items + 3 * it + 0);
        const int first = __ldg(items + 3 * it + 1);
        const int cnt = __ldg(items + 3 * it + 2);

        const uint4* rc[2];
        const unsigned long long* rs[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n_base + j * 8 + g;
            const size_t er = static_cast<size_t>(e) * N + static_cast<size_t>(n < N ? n : (live ? n_base : 0));
            rc[j] = reinterpret_cast<const uint4*>(codes + er * static_cast<size_t>(K >> 1));
            rs[j] = reinterpret_cast<const unsigned long long*>(scales + er * static_cast<size_t>(K >> 4));
        }
        uint4 cv[UF][2];
        unsigned long long sv[UF / 4][2];
        auto load = [&](int g0, auto U_) {
            constexpr int U = decltype(U_)::value;
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int j = 0; j < 2; ++j) cv[u][j] = __ldg(rc[j] + g0 + u);
            }
#pragma unroll
            for (int q = 0; q < U / 4; ++q) {
#pragma unroll
                for (int j = 0; j < 2; ++j) sv[q][j] = __ldg(rs[j] + (g0 >> 2) + q);
            }
        };
        const bool early = EARLY && ng >= UF;
        if (early && live) load(0, std::integral_constant<int, UF>{});

        const float outer = __fdiv_rn(bf_round(__ldg(amax + e)), bf_round(__ldg(outer_den)));
        const uint4* const tab = moe_tab + tab_par * 256;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint32_t sb = threadIdx.x + 128u * q;
            const Lut8 L = e2m1_lut(__fmul_rn(e4m3_dev(sb), outer));
            moe_tab[tab_par * 256 + sb] = make_uint4(L.lo0, L.lo1, L.hi0, L.hi1);
        }
        tab_par ^= 1;
        __syncthreads();
        if (!live) continue;

        const bool two = cnt > 8;
        MoeM16A A;
        A.ok0 = g < cnt;
        A.ok1 = g + 8 < cnt;
        const int pair0 = A.ok0 ? __ldg(members + first + g) : 0;
        const int pair1 = A.ok1 ? __ldg(members + first + g + 8) : 0;
        A.x0 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(W13 ? pair0 / top_k : pair0) * K);
        A.x1 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(W13 ? pair1 / top_k : pair1) * K);

        float acc[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

        auto batch = [&](int g0, auto U_) {
            constexpr int U = decltype(U_)::value;
            if (!(early && g0 == 0)) load(g0, U_);
#pragma unroll
            for (int u = 0; u < U; ++u) {
                uint32_t a[8];
                moe2_load_x(A, two, g0 + u, t, a);
                uint32_t b[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t s16 = static_cast<uint32_t>(sv[u >> 2][j] >> (16 * (u & 3))) & 0xffffu;
                    const uint4 t0 = tab[s16 & 0xffu], t1 = tab[s16 >> 8];
                    Lut8 L0, L1;
                    L0.lo0 = t0.x; L0.lo1 = t0.y; L0.hi0 = t0.z; L0.hi1 = t0.w;
                    L1.lo0 = t1.x; L1.lo1 = t1.y; L1.hi0 = t1.z; L1.hi1 = t1.w;
                    const uint4 c = cv[u][j];
                    e2m1_pair2(L0, __byte_perm(c.x, c.y, psel), b[j][0], b[j][1]);
                    e2m1_pair2(L1, __byte_perm(c.z, c.w, psel), b[j][2], b[j][3]);
                }
                moe2_mma_group(acc, a, b);
            }
        };
        int g0 = 0;
        for (; g0 + UF <= ng; g0 += UF) batch(g0, std::integral_constant<int, UF>{});
        for (; g0 < ng; g0 += 4) batch(g0, std::integral_constant<int, 4>{});
#pragma unroll
        for (int j = 0; j < 2; ++j)
            moe_m16_store(acc[j], W13, n_base + 8 * j, N, t, A.ok0, A.ok1, pair0, pair1, gate_cap, up_cap, out);
    }
}

template <int UF, bool W13, bool EARLY>
__global__ void __launch_bounds__(128) moe2_nf3_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint32_t* __restrict__ lo2,
    const uint32_t* __restrict__ hi1,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ outer_arr,
    __nv_bfloat16* __restrict__ out,
    int top_k, int N, int K, float gate_cap, float up_cap) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 16;
    const bool live = n_base < N;
    extern __shared__ __align__(16) uint4 moe_tab[];   // [2][256] Lut8 words (lo0, lo1, hi0, hi1)
    const int n_items = __ldg(item_count);
    const int ng = K >> 5;
    const size_t gpr = static_cast<size_t>(K >> 5);
    int tab_par = 0;
    for (int it = static_cast<int>(blockIdx.y); it < n_items; it += static_cast<int>(gridDim.y)) {
        const int e = __ldg(items + 3 * it + 0);
        const int first = __ldg(items + 3 * it + 1);
        const int cnt = __ldg(items + 3 * it + 2);

        const uint4* rl[2];
        const uint4* rh[2];
        const uint32_t* rsc[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n_base + j * 8 + g;
            const size_t er = static_cast<size_t>(e) * N + static_cast<size_t>(n < N ? n : (live ? n_base : 0));
            rl[j] = reinterpret_cast<const uint4*>(lo2 + er * gpr * 2);
            rh[j] = reinterpret_cast<const uint4*>(hi1 + er * gpr);
            rsc[j] = reinterpret_cast<const uint32_t*>(scales + er * gpr);
        }
        uint4 lv[UF / 2][2];
        uint4 hv[UF / 4][2];
        uint32_t sv[UF / 4][2];
        auto load = [&](int g0, auto U_) {
            constexpr int U = decltype(U_)::value;
#pragma unroll
            for (int p = 0; p < U / 2; ++p) {
#pragma unroll
                for (int j = 0; j < 2; ++j) lv[p][j] = __ldg(rl[j] + (g0 >> 1) + p);
            }
#pragma unroll
            for (int q = 0; q < U / 4; ++q) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    hv[q][j] = __ldg(rh[j] + (g0 >> 2) + q);
                    sv[q][j] = __ldg(rsc[j] + (g0 >> 2) + q);
                }
            }
        };
        const bool early = EARLY && ng >= UF;
        if (early && live) load(0, std::integral_constant<int, UF>{});

        const float outer = __ldg(outer_arr + e);
        const uint4* const tab = moe_tab + tab_par * 256;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint32_t sb = threadIdx.x + 128u * q;
            const Lut8 L = nf3_lut(__fmul_rn(e4m3_dev(sb), outer));
            moe_tab[tab_par * 256 + sb] = make_uint4(L.lo0, L.lo1, L.hi0, L.hi1);
        }
        tab_par ^= 1;
        __syncthreads();
        if (!live) continue;

        const bool two = cnt > 8;
        MoeM16A A;
        A.ok0 = g < cnt;
        A.ok1 = g + 8 < cnt;
        const int pair0 = A.ok0 ? __ldg(members + first + g) : 0;
        const int pair1 = A.ok1 ? __ldg(members + first + g + 8) : 0;
        A.x0 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(W13 ? pair0 / top_k : pair0) * K);
        A.x1 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(W13 ? pair1 / top_k : pair1) * K);

        float acc[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

        auto batch = [&](int g0, auto U_) {
            constexpr int U = decltype(U_)::value;
            if (!(early && g0 == 0)) load(g0, U_);
#pragma unroll
            for (int u = 0; u < U; ++u) {
                uint32_t a[8];
                moe2_load_x(A, two, g0 + u, t, a);
                uint32_t b[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t lx = moe2_u4c(lv[u >> 1][j], 2 * (u & 1));
                    const uint32_t ly = moe2_u4c(lv[u >> 1][j], 2 * (u & 1) + 1);
                    const uint32_t hi = moe2_u4c(hv[u >> 2][j], u & 3);
                    const uint4 tv = tab[(sv[u >> 2][j] >> (8 * (u & 3))) & 0xffu];
                    Lut8 L;
                    L.lo0 = tv.x; L.lo1 = tv.y; L.hi0 = tv.z; L.hi1 = tv.w;
                    const uint32_t xx = lx >> (4 * t), yy = ly >> (4 * t), hh = hi >> (2 * t);
                    nf3_pair2(L, xx, hh, b[j][0], b[j][1]);
                    nf3_pair2(L, yy, hh >> 16, b[j][2], b[j][3]);
                }
                moe2_mma_group(acc, a, b);
            }
        };
        int g0 = 0;
        for (; g0 + UF <= ng; g0 += UF) batch(g0, std::integral_constant<int, UF>{});
        for (; g0 < ng; g0 += 4) batch(g0, std::integral_constant<int, 4>{});
#pragma unroll
        for (int j = 0; j < 2; ++j)
            moe_m16_store(acc[j], W13, n_base + 8 * j, N, t, A.ok0, A.ok1, pair0, pair1, gate_cap, up_cap, out);
    }
}

static std::atomic<int> g_moe_tab_mask_override{-1};
void set_decfix_moe_tab_mask(int mask) { g_moe_tab_mask_override.store(mask); }
static bool moe_m16_tab_on(bool nf3, bool w13) {
    static const int env_mask = [] {
        const char* e = std::getenv("INK4060_MOE_M16_TAB");
        return e ? std::atoi(e) : 9;
    }();
    const int ov = g_moe_tab_mask_override.load(std::memory_order_relaxed);
    const int mask = (ov < 0) ? env_mask : ov;
    return decfix_on(kDecfixMoeTab) && ((mask >> ((nf3 ? 2 : 0) + (w13 ? 0 : 1))) & 1) != 0;
}

// ---- perf/node-moe2: selection and counter of the moe2 kernels ----
// INK4060_MOE2=<mask> selects the moe2 kernels: bit 0 NVFP4 W2, bit 1 NF3 W13, bit 2 NF3 W2, bit 3 NVFP4 W13
// (default kMoe2DefaultMask; 0 = the m16 kernels above). set_moe2_override: -1 = the environment value.
// INK4060_REFERENCE_KERNELS=1 switches them off. A launch falls back to the m16 kernel when K is not a multiple
// of 128 or a weight plane does not have the alignment of the wide loads. moe2_launches() counts the launches
// (a graph capture counts once).
// Template arguments (UF, EARLY) from the sweep of node MOE2 on sm_89 (kernel time in round order after an L2
// flush, 16-row and 32-row plans): NVFP4 W2 and NF3 W2 UF4 with EARLY, NF3 W13 UF4 without. NVFP4 W13 (UF8 with
// EARLY) is not faster than its m16 kernel, so its bit is off by default.
constexpr int kMoe2DefaultMask = 7;
static std::atomic<int> g_moe2_override{-1};
static std::atomic<uint64_t> g_moe2_launches{0};
void set_moe2_override(int mask) { g_moe2_override.store(mask); }
uint64_t moe2_launches() { return g_moe2_launches.load(); }
static int moe2_mask() {
    if (reference_kernels_forced()) return 0;
    static const int env_mask = decfix_env_int("INK4060_MOE2", kMoe2DefaultMask);
    const int ov = g_moe2_override.load(std::memory_order_relaxed);
    return ov < 0 ? env_mask : ov;
}
static dim3 moe2_grid(int max_items, int N) { return dim3(((N + 15) / 16 + 3) / 4, moe_m16_grid_y(max_items)); }
static bool moe2_aligned(const void* p, uintptr_t a) { return (reinterpret_cast<uintptr_t>(p) & (a - 1)) == 0; }

template <bool W13>
static bool moe2_try_nvfp4(int max_items, cudaStream_t stream, const __nv_bfloat16* x, const int32_t* items,
                           const int32_t* item_count, const int32_t* members, const uint8_t* codes,
                           const uint8_t* scales, const float* amax, const float* outer_den, __nv_bfloat16* out,
                           int top_k, int N, int K, float gc, float uc) {
    // the m16 kernel already needs 16-byte aligned codes
    if (!(moe2_mask() & (W13 ? 8 : 1)) || (K & 127) != 0 || !moe2_aligned(scales, 8)) return false;
    moe2_nvfp4_kernel<(W13 ? 8 : 4), W13, true><<<moe2_grid(max_items, N), 128, kMoeTabBytes, stream>>>(
        x, items, item_count, members, codes, scales, amax, outer_den, out, top_k, N, K, gc, uc);
    g_moe2_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

template <bool W13>
static bool moe2_try_nf3(int max_items, cudaStream_t stream, const __nv_bfloat16* x, const int32_t* items,
                         const int32_t* item_count, const int32_t* members, const uint32_t* lo2, const uint32_t* hi1,
                         const uint8_t* scales, const float* outer, __nv_bfloat16* out, int top_k, int N, int K,
                         float gc, float uc) {
    if (!(moe2_mask() & (W13 ? 2 : 4)) || (K & 127) != 0 || !moe2_aligned(lo2, 16) || !moe2_aligned(hi1, 16) ||
        !moe2_aligned(scales, 4))
        return false;
    moe2_nf3_kernel<4, W13, !W13><<<moe2_grid(max_items, N), 128, kMoeTabBytes, stream>>>(
        x, items, item_count, members, lo2, hi1, scales, outer, out, top_k, N, K, gc, uc);
    g_moe2_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

template <bool W13, int UF, int NT>
static void moe_nvfp4_m16_launch(bool lut, dim3 grid, cudaStream_t stream, const __nv_bfloat16* x, const int32_t* items,
                                 const int32_t* item_count, const int32_t* members, const uint8_t* codes,
                                 const uint8_t* scales, const float* amax, const float* outer_den,
                                 __nv_bfloat16* out, int top_k, int N, int K, float gc, float uc) {
    if (lut && moe_m16_tab_on(false, W13)) {
        decfix_count(kDecfixMoeTab);
        moe_nvfp4_m16_kernel<UF, W13, NT, true, true><<<grid, 128, kMoeTabBytes, stream>>>(
            x, items, item_count, members, codes, scales, amax, outer_den, out, top_k, N, K, gc, uc);
    } else if (lut)
        moe_nvfp4_m16_kernel<UF, W13, NT, true><<<grid, 128, 0, stream>>>(x, items, item_count, members, codes, scales, amax,
                                                               outer_den, out, top_k, N, K, gc, uc);
    else
        moe_nvfp4_m16_kernel<UF, W13, NT, false><<<grid, 128, 0, stream>>>(x, items, item_count, members, codes, scales, amax,
                                                               outer_den, out, top_k, N, K, gc, uc);
}

template <bool W13>
static void moe_nvfp4_m16_dispatch(int max_items, cudaStream_t stream, const __nv_bfloat16* x, const int32_t* items,
                                   const int32_t* item_count, const int32_t* members, const uint8_t* codes,
                                   const uint8_t* scales, const float* amax, const float* outer_den,
                                   __nv_bfloat16* out, int top_k, int N, int K, float gc, float uc) {
    if (moe2_try_nvfp4<W13>(max_items, stream, x, items, item_count, members, codes, scales, amax, outer_den, out, top_k, N, K, gc, uc)) return;
    const MoeM16Cfg cfg = moe_m16_cfg(false, W13);
    const int nt = cfg.nt, uf = cfg.uf;
    const bool lut = moe_m16_lut() != 0;
    dim3 grid(((N + 7) / 8 + 4 * nt - 1) / (4 * nt), moe_m16_grid_y(max_items));
    if (nt == 2 && uf == 8) moe_nvfp4_m16_launch<W13, 8, 2>(lut, grid, stream, x, items, item_count, members, codes, scales, amax, outer_den, out, top_k, N, K, gc, uc);
    else if (nt == 2) moe_nvfp4_m16_launch<W13, 4, 2>(lut, grid, stream, x, items, item_count, members, codes, scales, amax, outer_den, out, top_k, N, K, gc, uc);
    else if (uf == 8) moe_nvfp4_m16_launch<W13, 8, 1>(lut, grid, stream, x, items, item_count, members, codes, scales, amax, outer_den, out, top_k, N, K, gc, uc);
    else moe_nvfp4_m16_launch<W13, 4, 1>(lut, grid, stream, x, items, item_count, members, codes, scales, amax, outer_den, out, top_k, N, K, gc, uc);
}

template <bool W13, int UF, int NT>
static void moe_nf3_m16_launch(bool lut, dim3 grid, cudaStream_t stream, const __nv_bfloat16* x, const int32_t* items,
                               const int32_t* item_count, const int32_t* members, const uint32_t* lo2,
                               const uint32_t* hi1, const uint8_t* scales, const float* outer,
                               __nv_bfloat16* out, int top_k, int N, int K, float gc, float uc) {
    if (lut && moe_m16_tab_on(true, W13)) {
        decfix_count(kDecfixMoeTab);
        moe_nf3_m16_kernel<UF, W13, NT, true, true><<<grid, 128, kMoeTabBytes, stream>>>(
            x, items, item_count, members, lo2, hi1, scales, outer, out, top_k, N, K, gc, uc);
    } else if (lut)
        moe_nf3_m16_kernel<UF, W13, NT, true><<<grid, 128, 0, stream>>>(x, items, item_count, members, lo2, hi1, scales, outer,
                                                             out, top_k, N, K, gc, uc);
    else
        moe_nf3_m16_kernel<UF, W13, NT, false><<<grid, 128, 0, stream>>>(x, items, item_count, members, lo2, hi1, scales, outer,
                                                             out, top_k, N, K, gc, uc);
}

template <bool W13>
static void moe_nf3_m16_dispatch(int max_items, cudaStream_t stream, const __nv_bfloat16* x, const int32_t* items,
                                 const int32_t* item_count, const int32_t* members, const uint32_t* lo2,
                                 const uint32_t* hi1, const uint8_t* scales, const float* outer,
                                 __nv_bfloat16* out, int top_k, int N, int K, float gc, float uc) {
    if (moe2_try_nf3<W13>(max_items, stream, x, items, item_count, members, lo2, hi1, scales, outer, out, top_k, N, K, gc, uc)) return;
    const MoeM16Cfg cfg = moe_m16_cfg(true, W13);
    const int nt = cfg.nt, uf = cfg.uf;
    const bool lut = moe_m16_lut() != 0;
    dim3 grid(((N + 7) / 8 + 4 * nt - 1) / (4 * nt), moe_m16_grid_y(max_items));
    if (nt == 2 && uf == 8) moe_nf3_m16_launch<W13, 8, 2>(lut, grid, stream, x, items, item_count, members, lo2, hi1, scales, outer, out, top_k, N, K, gc, uc);
    else if (nt == 2) moe_nf3_m16_launch<W13, 4, 2>(lut, grid, stream, x, items, item_count, members, lo2, hi1, scales, outer, out, top_k, N, K, gc, uc);
    else if (uf == 8) moe_nf3_m16_launch<W13, 8, 1>(lut, grid, stream, x, items, item_count, members, lo2, hi1, scales, outer, out, top_k, N, K, gc, uc);
    else moe_nf3_m16_launch<W13, 4, 1>(lut, grid, stream, x, items, item_count, members, lo2, hi1, scales, outer, out, top_k, N, K, gc, uc);
}

void report_moe_m16_kernel_attrs() {
    struct Kd { const char* name; const void* f; };
    const Kd ks[] = {
        {"nvfp4_m16<UF4,W13,NT1,LUT>", reinterpret_cast<const void*>(moe_nvfp4_m16_kernel<4, true, 1, true>)},
        {"nvfp4_m16<UF4,W2,NT1,LUT>", reinterpret_cast<const void*>(moe_nvfp4_m16_kernel<4, false, 1, true>)},
        {"nvfp4_m16<UF4,W13,NT1>", reinterpret_cast<const void*>(moe_nvfp4_m16_kernel<4, true, 1, false>)},
        {"nf3_m16<UF4,W13,NT1,LUT>", reinterpret_cast<const void*>(moe_nf3_m16_kernel<4, true, 1, true>)},
        {"nf3_m16<UF4,W2,NT1,LUT>", reinterpret_cast<const void*>(moe_nf3_m16_kernel<4, false, 1, true>)},
        {"nf3_m16<UF4,W13,NT1>", reinterpret_cast<const void*>(moe_nf3_m16_kernel<4, true, 1, false>)},
        {"nf3_m16<UF8,W13,NT1,LUT>", reinterpret_cast<const void*>(moe_nf3_m16_kernel<8, true, 1, true>)},
        {"moe2_nvfp4<UF4,W2,EARLY>", reinterpret_cast<const void*>(moe2_nvfp4_kernel<4, false, true>)},
        {"moe2_nf3<UF4,W13>", reinterpret_cast<const void*>(moe2_nf3_kernel<4, true, false>)},
        {"moe2_nf3<UF4,W2,EARLY>", reinterpret_cast<const void*>(moe2_nf3_kernel<4, false, true>)},
    };
    for (const Kd& k : ks) {
        cudaFuncAttributes a{};
        cudaFuncGetAttributes(&a, k.f);
        int blocks = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k.f, 128, 0);
        std::printf("[MOE-M16-ATTR] %-28s regs=%d local=%zu B blocks/SM=%d (warps/SM=%d)\n", k.name, a.numRegs,
                    a.localSizeBytes, blocks, blocks * 4);
    }
}

void launch_moe_nvfp4_w13_swiglu_m16(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    cudaStream_t stream) {
    if (max_items <= 0 || M <= 0 || K <= 0) return;
    moe_nvfp4_m16_dispatch<true>(max_items, stream, x, items, item_count, members, codes, scales, amax, outer_den,
                                 act_out, top_k, 2 * M, K, gate_cap, up_cap);
}

void launch_moe_nvfp4_w2_m16(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream) {
    if (max_items <= 0 || N <= 0 || K <= 0) return;
    moe_nvfp4_m16_dispatch<false>(max_items, stream, act, items, item_count, members, codes, scales, amax, outer_den,
                                  scratch_w2, 1, N, K, 0.0f, 0.0f);
}

void launch_moe_nf3_w13_swiglu_m16(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    cudaStream_t stream) {
    if (max_items <= 0 || M <= 0 || K <= 0) return;
    moe_nf3_m16_dispatch<true>(max_items, stream, x, items, item_count, members, lo2, hi1, scales, outer, act_out,
                               top_k, 2 * M, K, gate_cap, up_cap);
}

void launch_moe_nf3_w2_m16(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream) {
    if (max_items <= 0 || N <= 0 || K <= 0) return;
    moe_nf3_m16_dispatch<false>(max_items, stream, act, items, item_count, members, lo2, hi1, scales, outer,
                                scratch_w2, 1, N, K, 0.0f, 0.0f);
}

void launch_moe_nvfp4_w13_swiglu_prefill(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    cudaStream_t stream) {
    if (max_items <= 0 || M <= 0 || K <= 0) return;
    dim3 grid((2 * M + 63) / 64, max_items);
    if ((K & 63) == 0 && use_sm120_nvfp4_mma()) {
        moe_nvfp4_w13_swiglu_prefill_sm120_kernel<<<grid, 128, 0, stream>>>(
            x, items, item_count, members, codes, scales, amax, outer_den, act_out, top_k, M, K, gate_cap, up_cap);
    } else {
        if (prefill_reference_kernels()) {
            moe_nvfp4_w13_swiglu_prefill_kernel<false, false><<<grid, 128, 0, stream>>>(
                x, items, item_count, members, codes, scales, amax, outer_den, act_out, top_k, M, K, gate_cap, up_cap);
        } else {
            g_prefill_lut_moe_launches.fetch_add(1);
            if (moe_prefill_transposed_mask() & 2) {
                g_prefill_tr_moe_launches.fetch_add(1);
                moe_nvfp4_w13_swiglu_prefill_kernel<true, true><<<grid, 128, 0, stream>>>(
                    x, items, item_count, members, codes, scales, amax, outer_den, act_out, top_k, M, K, gate_cap, up_cap);
            } else if (moe_prefill_wide_mask() & 2) {
                g_prefill_wide_moe_launches.fetch_add(1);
                if (moe_prefill_wide_mask() & 4) {
                    g_prefill_dec4_moe_launches.fetch_add(1);
                    moe_prefill_wide_kernel<MoePfNvfp4, true, true><<<dim3((2 * M + 127) / 128, max_items), 256, 0, stream>>>(
                        x, items, item_count, members, MoePfNvfp4::W{codes, scales, amax, outer_den}, act_out, top_k, 2 * M, K, M,
                        gate_cap, up_cap);
                } else {
                    moe_prefill_wide_kernel<MoePfNvfp4, true, false><<<dim3((2 * M + 127) / 128, max_items), 256, 0, stream>>>(
                        x, items, item_count, members, MoePfNvfp4::W{codes, scales, amax, outer_den}, act_out, top_k, 2 * M, K, M,
                        gate_cap, up_cap);
                }
            } else {
                moe_nvfp4_w13_swiglu_prefill_kernel<true, false><<<grid, 128, 0, stream>>>(
                    x, items, item_count, members, codes, scales, amax, outer_den, act_out, top_k, M, K, gate_cap, up_cap);
            }
        }
    }
}

void launch_moe_nvfp4_w2_prefill(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream) {
    if (max_items <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 63) / 64, max_items);
    if ((K & 63) == 0 && use_sm120_nvfp4_mma()) {
        moe_nvfp4_w2_prefill_sm120_kernel<<<grid, 128, 0, stream>>>(
            act, items, item_count, members, codes, scales, amax, outer_den, scratch_w2, N, K);
    } else {
        if (prefill_reference_kernels()) {
            moe_nvfp4_w2_prefill_kernel<false, false><<<grid, 128, 0, stream>>>(
                act, items, item_count, members, codes, scales, amax, outer_den, scratch_w2, N, K);
        } else {
            g_prefill_lut_moe_launches.fetch_add(1);
            if (moe_prefill_transposed_mask() & 2) {
                g_prefill_tr_moe_launches.fetch_add(1);
                moe_nvfp4_w2_prefill_kernel<true, true><<<grid, 128, 0, stream>>>(
                    act, items, item_count, members, codes, scales, amax, outer_den, scratch_w2, N, K);
            } else if (moe_prefill_wide_mask() & 2) {
                g_prefill_wide_moe_launches.fetch_add(1);
                if (moe_prefill_wide_mask() & 4) {
                    g_prefill_dec4_moe_launches.fetch_add(1);
                    moe_prefill_wide_kernel<MoePfNvfp4, false, true><<<dim3((N + 127) / 128, max_items), 256, 0, stream>>>(
                        act, items, item_count, members, MoePfNvfp4::W{codes, scales, amax, outer_den}, scratch_w2, 1, N, K, 0,
                        0.0f, 0.0f);
                } else {
                    moe_prefill_wide_kernel<MoePfNvfp4, false, false><<<dim3((N + 127) / 128, max_items), 256, 0, stream>>>(
                        act, items, item_count, members, MoePfNvfp4::W{codes, scales, amax, outer_den}, scratch_w2, 1, N, K, 0,
                        0.0f, 0.0f);
                }
            } else {
                moe_nvfp4_w2_prefill_kernel<true, false><<<grid, 128, 0, stream>>>(
                    act, items, item_count, members, codes, scales, amax, outer_den, scratch_w2, N, K);
            }
        }
    }
}

void launch_moe_nf3_w13_swiglu_prefill(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    cudaStream_t stream) {
    if (max_items <= 0 || M <= 0 || K <= 0) return;
    dim3 grid((2 * M + 63) / 64, max_items);
    if (prefill_reference_kernels()) {
        moe_nf3_w13_swiglu_prefill_kernel<false, false><<<grid, 128, 0, stream>>>(
            x, items, item_count, members, lo2, hi1, scales, outer, act_out, top_k, M, K, gate_cap, up_cap);
    } else {
        g_prefill_lut_moe_launches.fetch_add(1);
        if (moe_prefill_transposed_mask() & 1) {
            g_prefill_tr_moe_launches.fetch_add(1);
            moe_nf3_w13_swiglu_prefill_kernel<true, true><<<grid, 128, 0, stream>>>(
                x, items, item_count, members, lo2, hi1, scales, outer, act_out, top_k, M, K, gate_cap, up_cap);
        } else if (moe_prefill_wide_mask() & 1) {
            g_prefill_wide_moe_launches.fetch_add(1);
            if (moe_prefill_wide_mask() & 4) {
                g_prefill_dec4_moe_launches.fetch_add(1);
                moe_prefill_wide_kernel<MoePfNf3, true, true><<<dim3((2 * M + 127) / 128, max_items), 256, 0, stream>>>(
                    x, items, item_count, members, MoePfNf3::W{lo2, hi1, scales, outer}, act_out, top_k, 2 * M, K, M,
                    gate_cap, up_cap);
            } else {
                moe_prefill_wide_kernel<MoePfNf3, true, false><<<dim3((2 * M + 127) / 128, max_items), 256, 0, stream>>>(
                    x, items, item_count, members, MoePfNf3::W{lo2, hi1, scales, outer}, act_out, top_k, 2 * M, K, M,
                    gate_cap, up_cap);
            }
        } else {
            moe_nf3_w13_swiglu_prefill_kernel<true, false><<<grid, 128, 0, stream>>>(
                x, items, item_count, members, lo2, hi1, scales, outer, act_out, top_k, M, K, gate_cap, up_cap);
        }
    }
}

void launch_moe_nf3_w2_prefill(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream) {
    if (max_items <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 63) / 64, max_items);
    if (prefill_reference_kernels()) {
        moe_nf3_w2_prefill_kernel<false, false><<<grid, 128, 0, stream>>>(
            act, items, item_count, members, lo2, hi1, scales, outer, scratch_w2, N, K);
    } else {
        g_prefill_lut_moe_launches.fetch_add(1);
        if (moe_prefill_transposed_mask() & 1) {
            g_prefill_tr_moe_launches.fetch_add(1);
            moe_nf3_w2_prefill_kernel<true, true><<<grid, 128, 0, stream>>>(
                act, items, item_count, members, lo2, hi1, scales, outer, scratch_w2, N, K);
        } else if (moe_prefill_wide_mask() & 1) {
            g_prefill_wide_moe_launches.fetch_add(1);
            if (moe_prefill_wide_mask() & 4) {
                g_prefill_dec4_moe_launches.fetch_add(1);
                moe_prefill_wide_kernel<MoePfNf3, false, true><<<dim3((N + 127) / 128, max_items), 256, 0, stream>>>(
                    act, items, item_count, members, MoePfNf3::W{lo2, hi1, scales, outer}, scratch_w2, 1, N, K, 0, 0.0f, 0.0f);
            } else {
                moe_prefill_wide_kernel<MoePfNf3, false, false><<<dim3((N + 127) / 128, max_items), 256, 0, stream>>>(
                    act, items, item_count, members, MoePfNf3::W{lo2, hi1, scales, outer}, scratch_w2, 1, N, K, 0, 0.0f, 0.0f);
            }
        } else {
            moe_nf3_w2_prefill_kernel<true, false><<<grid, 128, 0, stream>>>(
                act, items, item_count, members, lo2, hi1, scales, outer, scratch_w2, N, K);
        }
    }
}

void launch_moe_mxfp8_w13_swiglu_decode(
    const __nv_bfloat16* x, const int32_t* expert_ids,
    const uint8_t* codes, const uint8_t* scales,
    __nv_bfloat16* out, int top_k, int M, int K, float gate_cap, float up_cap, cudaStream_t stream) {
    if (top_k <= 0 || M <= 0 || K <= 0) return;
    dim3 grid((M + 15) / 16, top_k);
    moe_mxfp8_w13_swiglu_decode_kernel<<<grid, 128, 0, stream>>>(
        x, expert_ids, codes, scales, out, top_k, M, K, gate_cap, up_cap);
}

void launch_moe_mxfp8_w2_combine_decode(
    const __nv_bfloat16* act, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* codes, const uint8_t* scales,
    __nv_bfloat16* scratch_w2, __nv_bfloat16* out, int top_k, int N, int K, cudaStream_t stream) {
    if (top_k <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 15) / 16, top_k);
    moe_mxfp8_w2_decode_kernel<<<grid, 128, 0, stream>>>(
        act, expert_ids, codes, scales, scratch_w2, top_k, N, K);
    dim3 cgrid((N + 255) / 256, 1);
    moe_combine_batch_kernel<<<cgrid, 256, 0, stream>>>(scratch_w2, expert_ids, expert_weights, out, 1, top_k, N);
}

void launch_moe_mxfp8_w13_swiglu_prefill(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    cudaStream_t stream) {
    if (max_items <= 0 || M <= 0 || K <= 0) return;
    dim3 grid((2 * M + 63) / 64, max_items);
    moe_mxfp8_w13_swiglu_prefill_kernel<<<grid, 128, 0, stream>>>(
        x, items, item_count, members, codes, scales, act_out, top_k, M, K, gate_cap, up_cap);
}

void launch_moe_mxfp8_w2_prefill(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream) {
    if (max_items <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 63) / 64, max_items);
    moe_mxfp8_w2_prefill_kernel<<<grid, 128, 0, stream>>>(
        act, items, item_count, members, codes, scales, scratch_w2, N, K);
}

void launch_moe_combine_batch(
    const __nv_bfloat16* scratch_w2, const int32_t* pick, const float* wts,
    __nv_bfloat16* out, int rows, int top_k, int N, cudaStream_t stream) {
    if (rows <= 0 || top_k <= 0 || N <= 0) return;
    if (d10_try_combine(scratch_w2, pick, wts, out, rows, top_k, N, stream)) return;
    dim3 grid((N + 255) / 256, rows);
    moe_combine_batch_kernel<<<grid, 256, 0, stream>>>(scratch_w2, pick, wts, out, rows, top_k, N);
}

void launch_softcap_fp32(float* x, int64_t n, float cap, cudaStream_t stream) {
    if (n <= 0) return;
    softcap_fp32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, n, cap);
}

void launch_top1_fp32(const float* x, int64_t stride, int n, int rows,
                      float* out_val, int32_t* out_id, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    top1_fp32_kernel<<<rows, 512, 0, stream>>>(x, stride, n, out_val, out_id);
}

// =============================================================================
// 14. perf/node-d10: small-kernel chain of a verify round and of a prefill chunk
// =============================================================================
// Each path gives the output bits of the reference launch (or launch sequence) that it replaces: every output
// element is made by the same fp32 operations in the same order. tests/test_d10_chain.cu compares them.
// INK4060_D10=<bit mask> selects the paths at start (default: all; 0 = reference paths only);
// set_d10_override() switches at run time (a captured CUDA graph keeps the selection of its capture).
// INK4060_REFERENCE_KERNELS=1 forces the reference paths. d10_launches(bit index) counts the launches.
static std::atomic<int> g_d10_override{-1};
static std::atomic<uint64_t> g_d10_launches[kD10NumBits];
void set_d10_override(int mask) { g_d10_override.store(mask); }
uint64_t d10_launches(int bit_index) {
    return (bit_index >= 0 && bit_index < kD10NumBits) ? g_d10_launches[bit_index].load() : 0;
}
bool d10_on(int bit) {
    if (reference_kernels_forced()) return false;
    static const int env_mask = [] {
        const char* e = std::getenv("INK4060_D10");
        return (e && e[0]) ? std::atoi(e) : ((1 << kD10NumBits) - 1);
    }();
    const int ov = g_d10_override.load(std::memory_order_relaxed);
    return (((ov < 0) ? env_mask : ov) & bit) != 0;
}
static void d10_count(int bit) {
    int idx = 0;
    while ((1 << idx) != bit) ++idx;
    g_d10_launches[idx].fetch_add(1, std::memory_order_relaxed);
}
static bool d10_aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

namespace {

// Latency rule of these kernels (measured, RTX 4060 Ti, 16 rows): a launch costs about 0.7 us; a warp that runs
// with few other warps on its SM executes about one instruction per 6 cycles, so the time of a small kernel is
// (instructions per warp) x 6 cycles until the SMs are full (about 4 instructions per cycle per SM). The kernels
// below keep the per-warp instruction count low (fixed loop bounds, no local-memory arrays) and spread the work
// over more warps; they do not put the work of one row on one SM when it is large.

// ---- Rel table: one thread makes 8 adjacent distances from one 16 B load per rel dimension ----
// Per element: acc = fma(r[j], proj[j][d], acc) for j = 0..d_rel-1 from acc = 0, as rel_table_body. The clip and
// scale of r is the text of rel_table_body (one warp, lane = rel dimension). 128 threads per (row, head).
__global__ void __launch_bounds__(128) rel_table_v8_kernel(
    const __nv_bfloat16* __restrict__ rel_raw,
    const __nv_bfloat16* __restrict__ rel_scale,
    const __nv_bfloat16* __restrict__ rel_proj,
    RelMultiArgs a,
    __nv_bfloat16* __restrict__ rel_tab,
    int heads, int d_rel, int rel_extent,
    int is_global, float rel_clip, float floor_pos, float alpha) {
    __shared__ float r_sh[32];
    const int tl = static_cast<int>(threadIdx.x);
    const size_t rh = blockIdx.x;
    const int row = static_cast<int>(rh / heads);
    const int h = static_cast<int>(rh % heads);
    int s = 0;
    while (s + 1 < a.num_streams && row >= a.row_off[s + 1]) ++s;
    const int pos = (a.meta[s] ? a.meta[s]->pos : a.pos0[s]) + (row - a.row_off[s]);
    const int max_d = min(rel_extent, pos + 1);

    if (tl < 32) {
        const int lane = tl;
        float r = (lane < d_rel)
                      ? (bf_f(rel_raw[rh * d_rel + lane]) * bf_f(rel_scale[h * d_rel + lane]))
                      : 0.0f;
        const float norm = sqrtf(warp_sum(r * r));
        r *= fminf(rel_clip / (norm + 1e-6f), 1.0f);
        if (lane < d_rel) {
            const float tau = is_global
                                  ? (1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)))
                                  : 1.0f;
            const float rf = is_global ? bf_round(bf_round(r) * tau) : bf_round(r);
            r_sh[lane] = rf;
        }
    }
    __syncthreads();

    float r[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) r[j] = (j < d_rel) ? r_sh[j] : 0.0f;
    __nv_bfloat16* dst = rel_tab + rh * rel_extent;
    for (int d0 = tl * 8; d0 < max_d; d0 += 1024) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < d_rel) {
                const uint4 pv = __ldg(reinterpret_cast<const uint4*>(rel_proj + static_cast<size_t>(j) * rel_extent + d0));
                const uint32_t ps[4] = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[2 * k] = __fmaf_rn(r[j], bf_u16(static_cast<uint16_t>(ps[k] & 0xffffu)), acc[2 * k]);
                    acc[2 * k + 1] = __fmaf_rn(r[j], bf_u16(static_cast<uint16_t>(ps[k] >> 16)), acc[2 * k + 1]);
                }
            }
        }
        if (d0 + 8 <= max_d) {
            *reinterpret_cast<uint4*>(dst + d0) = make_uint4(pack_bf16_pair(acc[0], acc[1]), pack_bf16_pair(acc[2], acc[3]),
                                                             pack_bf16_pair(acc[4], acc[5]), pack_bf16_pair(acc[6], acc[7]));
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (d0 + e < max_d) dst[d0 + e] = to_bf(acc[e]);
            }
        }
    }
}

// ---- Rel table, 8 distances per thread, one stream without verify meta (perf/node-p7a) ----
// The text of rel_table_v8_kernel with the position of row 0 as a scalar argument: no copy of RelMultiArgs to the
// local-memory stack of each thread (72 B, 9 stores) and no 64-bit division. Same arithmetic per element.
__global__ void __launch_bounds__(128) rel_table_v8s_kernel(
    const __nv_bfloat16* __restrict__ rel_raw,
    const __nv_bfloat16* __restrict__ rel_scale,
    const __nv_bfloat16* __restrict__ rel_proj,
    int pos_row0,
    __nv_bfloat16* __restrict__ rel_tab,
    int heads, int d_rel, int rel_extent,
    int is_global, float rel_clip, float floor_pos, float alpha) {
    __shared__ float r_sh[32];
    const int tl = static_cast<int>(threadIdx.x);
    const unsigned rh_u = blockIdx.x;
    const size_t rh = rh_u;
    const int row = static_cast<int>(rh_u / static_cast<unsigned>(heads));
    const int h = static_cast<int>(rh_u % static_cast<unsigned>(heads));
    const int pos = pos_row0 + row;
    const int max_d = min(rel_extent, pos + 1);

    if (tl < 32) {
        const int lane = tl;
        float r = (lane < d_rel)
                      ? (bf_f(rel_raw[rh * d_rel + lane]) * bf_f(rel_scale[h * d_rel + lane]))
                      : 0.0f;
        const float norm = sqrtf(warp_sum(r * r));
        r *= fminf(rel_clip / (norm + 1e-6f), 1.0f);
        if (lane < d_rel) {
            const float tau = is_global
                                  ? (1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)))
                                  : 1.0f;
            const float rf = is_global ? bf_round(bf_round(r) * tau) : bf_round(r);
            r_sh[lane] = rf;
        }
    }
    __syncthreads();

    float r[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) r[j] = (j < d_rel) ? r_sh[j] : 0.0f;
    __nv_bfloat16* dst = rel_tab + rh * rel_extent;
    for (int d0 = tl * 8; d0 < max_d; d0 += 1024) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j < d_rel) {
                const uint4 pv = __ldg(reinterpret_cast<const uint4*>(rel_proj + static_cast<size_t>(j) * rel_extent + d0));
                const uint32_t ps[4] = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[2 * k] = __fmaf_rn(r[j], bf_u16(static_cast<uint16_t>(ps[k] & 0xffffu)), acc[2 * k]);
                    acc[2 * k + 1] = __fmaf_rn(r[j], bf_u16(static_cast<uint16_t>(ps[k] >> 16)), acc[2 * k + 1]);
                }
            }
        }
        if (d0 + 8 <= max_d) {
            *reinterpret_cast<uint4*>(dst + d0) = make_uint4(pack_bf16_pair(acc[0], acc[1]), pack_bf16_pair(acc[2], acc[3]),
                                                             pack_bf16_pair(acc[4], acc[5]), pack_bf16_pair(acc[6], acc[7]));
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (d0 + e < max_d) dst[d0 + e] = to_bf(acc[e]);
            }
        }
    }
}

// ---- Router top-k in one warp per row (E <= 128, K <= 32): no shared memory, no block barrier ----
// Each round takes the best (value, id) pair of the row under the order of moe_topk_kernel (larger value, then
// smaller id; a NaN value is never a candidate), which is a total order, so the layout of the reduction does not
// change the pick. The weight arithmetic is the text of moe_topk_kernel.
__device__ __forceinline__ void moe_topk_warp_body(
    const float* srow, const float* __restrict__ bias, int32_t* __restrict__ pick_row, float* __restrict__ wts_row,
    int E, int K, float route_scale) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float sel[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = lane + i * 32;
        sel[i] = (e < E) ? (srow[e] + (bias ? bias[e] : 0.0f)) : -INFINITY;
    }
    int cid = 0;
    float cval = 0.0f;
    for (int k = 0; k < K; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = lane + i * 32;
            if (e < E && (sel[i] > v || (sel[i] == v && e < id))) {
                v = sel[i];
                id = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        const bool ok = id < E;
        if (lane == k) {
            cid = id;
            cval = ok ? srow[id] : 0.0f;
        }
        if (ok && (id & 31) == lane) sel[id >> 5] = -INFINITY;
    }
    float t = 0.0f;
    for (int k = 0; k < K; ++k) t += __shfl_sync(0xffffffffu, cval, k);
    if (lane < K) {
        pick_row[lane] = cid;
        wts_row[lane] = cval / (t + 1e-20f) * route_scale;
    }
}

__global__ void __launch_bounds__(32) moe_topk_warp_kernel(
    const float* __restrict__ scores,
    const float* __restrict__ bias,
    int32_t* __restrict__ pick,
    float* __restrict__ wts,
    int E, int K, float route_scale) {
    const size_t row = blockIdx.x;
    moe_topk_warp_body(scores + row * E, bias, pick + row * K, wts + row * K, E, K, route_scale);
}

// ---- MoE plan: the two running sums over the experts as parallel prefix sums (integers, exact) ----
__global__ void __launch_bounds__(256) moe_plan_scan_kernel(
    const int32_t* __restrict__ pick,
    int32_t* __restrict__ items,
    int32_t* __restrict__ members,
    int32_t* __restrict__ item_count,
    int rows, int top_k, int E, int tile) {
    __shared__ uint16_t wc[8 * 256];
    __shared__ int firsts[256];
    __shared__ int wsum_c[8];
    __shared__ int wsum_t[8];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pairs = rows * top_k;
    const int span = (pairs + 7) / 8;
    const int lo = warp * span;
    const int hi = min(pairs, lo + span);
    const unsigned below = (1u << lane) - 1u;

    for (int i = threadIdx.x; i < 8 * E; i += 256) wc[i] = 0;
    __syncthreads();

    for (int i0 = lo; i0 < hi; i0 += 32) {
        const int i = i0 + lane;
        const int e = (i < hi) ? __ldg(pick + i) : -1;
        const unsigned m = __match_any_sync(0xffffffffu, e);
        if (e >= 0 && e < E && (m & below) == 0) {
            wc[warp * E + e] += static_cast<uint16_t>(__popc(m));
        }
        __syncwarp();
    }
    __syncthreads();

    int c = 0;
    if (static_cast<int>(threadIdx.x) < E) {
        const int e = threadIdx.x;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int t = wc[w * E + e];
            wc[w * E + e] = static_cast<uint16_t>(c);
            c += t;
        }
    }
    const int nt = (c + tile - 1) / tile;
    int sc = c, st = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int pc = __shfl_up_sync(0xffffffffu, sc, o);
        const int pt = __shfl_up_sync(0xffffffffu, st, o);
        if (lane >= o) {
            sc += pc;
            st += pt;
        }
    }
    if (lane == 31) {
        wsum_c[warp] = sc;
        wsum_t[warp] = st;
    }
    __syncthreads();
    int bc = 0, bt = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) {
            bc += wsum_c[w];
            bt += wsum_t[w];
        }
    }
    const int first = bc + sc - c;
    if (static_cast<int>(threadIdx.x) < E) firsts[threadIdx.x] = first;
    if (threadIdx.x == 255) *item_count = bt + st;
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < E && c > 0) {
        const int e = threadIdx.x;
        int it = bt + st - nt;
        for (int off = 0; off < c; off += tile) {
            items[3 * it + 0] = e;
            items[3 * it + 1] = first + off;
            items[3 * it + 2] = min(tile, c - off);
            ++it;
        }
    }

    for (int i0 = lo; i0 < hi; i0 += 32) {
        const int i = i0 + lane;
        const int pe = (i < hi) ? __ldg(pick + i) : -1;
        const unsigned m = __match_any_sync(0xffffffffu, pe);
        if (pe >= 0 && pe < E) {
            const int rank = wc[warp * E + pe] + __popc(m & below);
            members[firsts[pe] + rank] = i;
        }
        __syncwarp();
        if (pe >= 0 && pe < E && (m & below) == 0) {
            wc[warp * E + pe] += static_cast<uint16_t>(__popc(m));
        }
        __syncwarp();
    }
}

// ---- MoE combine: the per-row order of the picked experts by a parallel rank in warp 0 ----
// moe_combine_batch_kernel sorts the valid picks by (expert id, slot) with a serial selection sort on thread 0 of
// every block. The rank of each pick under the same order gives the same list. The sum is the same text; the
// loads of up to 8 terms are issued together.
__global__ void __launch_bounds__(256) moe_combine_rank_kernel(
    const __nv_bfloat16* __restrict__ scratch_w2,
    const int32_t* __restrict__ pick,
    const float* __restrict__ wts,
    __nv_bfloat16* __restrict__ out,
    int rows, int top_k, int N) {
    __shared__ int32_t s_pair[32];
    __shared__ float s_wt[32];
    __shared__ int s_cnt;

    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    const int clamped_k = (top_k > 32) ? 32 : top_k;

    if (threadIdx.x < 32) {
        const int s = static_cast<int>(threadIdx.x);
        const int32_t eid = (s < clamped_k) ? __ldg(pick + r * top_k + s) : -1;
        const float wt = (s < clamped_k) ? __ldg(wts + r * top_k + s) : 0.0f;
        int rank = 0;
        for (int o = 0; o < clamped_k; ++o) {
            const int32_t oe = __shfl_sync(0xffffffffu, eid, o);
            if (oe >= 0 && (oe < eid || (oe == eid && o < s))) ++rank;
        }
        const bool valid = eid >= 0;
        if (valid) {
            s_pair[rank] = r * top_k + s;
            s_wt[rank] = wt;
        }
        const unsigned vm = __ballot_sync(0xffffffffu, valid);
        if (s == 0) s_cnt = __popc(vm);
    }
    __syncthreads();

    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= N) return;
    const int cnt = s_cnt;
    float total = 0.0f;
    for (int n0 = 0; n0 < cnt; n0 += 8) {
        __nv_bfloat16 xv[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int n = (n0 + e < cnt) ? (n0 + e) : n0;
            xv[e] = __ldg(scratch_w2 + static_cast<size_t>(s_pair[n]) * N + c);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (n0 + e < cnt) {
                const float term = __fmul_rn(s_wt[n0 + e], bf_f(xv[e]));
                total = __fadd_rn(total, term);
            }
        }
    }
    out[static_cast<size_t>(r) * N + c] = to_bf(total);
}

// ---- AttnRes with a fixed number of sources N = n_blocks + 1 and queries NQ ----
// The arithmetic of attn_res_ar_decode_fast_kernel for thread lt of its 256-thread layout: the same fma chains
// over the 9 columns, the same warp tree and 8-warp tree, the same softmax and output chain. All source and query
// loads are issued first; the loops have fixed bounds, so no value goes to local memory.
// active: this thread works (a wide block gives the 256 threads of one group); every thread of the block must
// call the function (barriers). sh_s: N x 8, sh_d: NQ x N x 8, wts: NQ x N floats (shared).
template <int N, int NQ>
__device__ __forceinline__ void attn_res_n_body(
    const AttnResBlocks& blocks, const void* __restrict__ partial, int partial_bf16,
    const float* __restrict__ query, float* out_base, size_t q_stride, int C, float eps, size_t row,
    bool active, int lt, float* sh_s, float* sh_d, float* wts) {
    constexpr int kCol = 9;
    const int lane = lt & 31;
    const int lw = lt >> 5;
    const size_t row_off = row * static_cast<size_t>(C);
    float v[N][kCol];
    float qc[NQ][kCol];
    float ss[N];
    if (active) {
#pragma unroll
        for (int k = 0; k < kCol; ++k) {
            const int c = lt + k * 256;
            const size_t cc = (c < C) ? c : 0;
#pragma unroll
            for (int j = 0; j < N - 1; ++j) v[j][k] = bf_f(__ldg(blocks.ptr[j] + row_off + cc));
            v[N - 1][k] = partial_bf16 ? bf_f(__ldg(static_cast<const __nv_bfloat16*>(partial) + row_off + cc))
                                       : __ldg(static_cast<const float*>(partial) + row_off + cc);
#pragma unroll
            for (int q = 0; q < NQ; ++q) qc[q][k] = __ldg(query + static_cast<size_t>(q) * C + cc);
        }
#pragma unroll
        for (int j = 0; j < N; ++j) ss[j] = 0.0f;
#pragma unroll
        for (int k = 0; k < kCol; ++k) {
            if (lt + k * 256 < C) {
#pragma unroll
                for (int j = 0; j < N; ++j) ss[j] = __fmaf_rn(v[j][k], v[j][k], ss[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < N; ++j) {
            ss[j] = warp_sum(ss[j]);
            if (lane == 0) sh_s[j * 8 + lw] = ss[j];
        }
    }
    __syncthreads();
    if (active) {
        float rr[N];
        float dots[NQ][N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float t = (lane < 8) ? sh_s[j * 8 + lane] : 0.0f;
            const float tot = __shfl_sync(0xffffffffu, warp_sum(t), 0);
            rr[j] = rsqrtf(__fadd_rn(__fdiv_rn(tot, static_cast<float>(C)), eps));
#pragma unroll
            for (int q = 0; q < NQ; ++q) dots[q][j] = 0.0f;
        }
#pragma unroll
        for (int k = 0; k < kCol; ++k) {
            if (lt + k * 256 < C) {
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const float z = __fmul_rn(v[j][k], rr[j]);
                    v[j][k] = z;
#pragma unroll
                    for (int q = 0; q < NQ; ++q) dots[q][j] = __fmaf_rn(qc[q][k], z, dots[q][j]);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float d = warp_sum(dots[q][j]);
                if (lane == 0) sh_d[(q * N + j) * 8 + lw] = d;
            }
        }
    }
    __syncthreads();
    if (active && lw == 0) {
        const float qsc = query_scale(C);
        float l[NQ][N];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float t = (lane < 8) ? sh_d[(q * N + j) * 8 + lane] : 0.0f;
                l[q][j] = __fmul_rn(warp_sum(t), qsc);
            }
        }
        // lane q makes the softmax of query q
        float lq[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            lq[j] = l[0][j];
#pragma unroll
            for (int q = 1; q < NQ; ++q) {
                if (lane == q) lq[j] = l[q][j];
            }
        }
        if (lane < NQ) {
            float m = -INFINITY;
#pragma unroll
            for (int j = 0; j < N; ++j) m = fmaxf(m, lq[j]);
            float ex[N];
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                ex[j] = expf(lq[j] - m);
                d = __fadd_rn(d, ex[j]);
            }
#pragma unroll
            for (int j = 0; j < N; ++j) wts[lane * N + j] = __fdiv_rn(ex[j], d);
        }
    }
    __syncthreads();
    if (active) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float wq[N];
#pragma unroll
            for (int j = 0; j < N; ++j) wq[j] = wts[q * N + j];
            float* dst = out_base + static_cast<size_t>(q) * q_stride;
#pragma unroll
            for (int k = 0; k < kCol; ++k) {
                const int c = lt + k * 256;
                if (c < C) {
                    float h = 0.0f;
#pragma unroll
                    for (int j = 0; j < N; ++j) h = __fmaf_rn(wq[j], v[j][k], h);
                    dst[c] = h;
                }
            }
        }
    }
}

template <int N, int NQ>
__global__ void __launch_bounds__(256) attn_res_n_kernel(
    AttnResBlocks blocks, const void* __restrict__ partial, int partial_bf16,
    const float* __restrict__ query, float* __restrict__ out, int rows, int C, float eps) {
    __shared__ float sh_s[5 * 8];
    __shared__ float sh_d[15 * 8];
    __shared__ float wts[15];
    const size_t row = blockIdx.x;
    attn_res_n_body<N, NQ>(blocks, partial, partial_bf16, query, out + row * static_cast<size_t>(C),
                           static_cast<size_t>(rows) * C, C, eps, row, true, static_cast<int>(threadIdx.x), sh_s, sh_d, wts);
}

// ---- One rowdot output (the C % 8 == 0 path of rowdot_bf16_kernel): one warp, x row in shared memory ----
__device__ __forceinline__ void rowdot_warp_body(
    const __nv_bfloat16* xr_sh, const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_fp32, float* stage_fp32,
    size_t row, int J, int C, int act_mode, int j) {
    if (j >= J) return;
    const int lane = threadIdx.x & 31;
    const uint4* x8 = reinterpret_cast<const uint4*>(xr_sh);
    const uint4* w8 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(j) * C);
    const int n8 = C >> 3;
    float s = 0.0f;
    for (int c = lane; c < n8; c += 32) {
        const uint4 xv = x8[c];
        const uint4 wv = __ldg(w8 + c);
        const uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            s = __fmaf_rn(bf_u16(static_cast<uint16_t>(xs[k] & 0xffffu)),
                          bf_u16(static_cast<uint16_t>(ws[k] & 0xffffu)), s);
            s = __fmaf_rn(bf_u16(static_cast<uint16_t>(xs[k] >> 16)),
                          bf_u16(static_cast<uint16_t>(ws[k] >> 16)), s);
        }
    }
    s = warp_sum(s);
    if (lane != 0) return;
    if (act_mode == 1) s = 1.0f / (1.0f + expf(-s));
    else if (act_mode == 2) s = bf_round(s);
    if (out_bf16) out_bf16[row * J + j] = to_bf(s);
    if (out_fp32) out_fp32[row * J + j] = s;
    if (stage_fp32) stage_fp32[j] = s;
}

// ---- Tail of a pre-attention or pre-MLP chain for one row in a 1024-thread block ----
// Group g (256 threads) < roles: RMSNorm of the fp32 row h_row[g] (the fp32, C % 8 == 0 path of
// rms_norm_bf16_kernel; thread lt = threadIdx.x & 255 is thread lt of that kernel). Then the rowdot jobs (one
// warp per output, rowdot_bf16_kernel), then the router top-k of job 0 (moe_topk_kernel order).
// GLD: the h rows are in global memory and not written by this kernel. C <= 2304. sh_n: 4 x 8 floats,
// u_st: 3 x 2304 bf16 (16 B aligned), sc_st: 128 floats (shared).
template <bool GLD>
__device__ __forceinline__ void head_tail_body(
    const float* h_row0, const float* h_row1, const float* h_row2, const HeadTailArgs& t, int roles,
    size_t row, int C, float eps, float* sh_n, __nv_bfloat16* u_st, float* sc_st) {
    const int tid = static_cast<int>(threadIdx.x);
    const int g = tid >> 8;
    const int lt = tid & 255;
    const int lane = tid & 31;
    const int lw = lt >> 5;
    const int wi = tid >> 5;
    const bool act = g < roles;
    const int n4 = C >> 2;   // <= 576
    const int n8 = C >> 3;   // <= 288
    float4 xa[2], xb[2];
    uint4 wv[2];
    if (act) {
        const float4* x4 = reinterpret_cast<const float4*>(g == 0 ? h_row0 : (g == 1 ? h_row1 : h_row2));
        const uint4* w8 = reinterpret_cast<const uint4*>(t.norm_w[g]);
        float4 xs[3];
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            const int i = lt + 256 * a;
            const int ii = (i < n4) ? i : 0;
            xs[a] = GLD ? __ldg(x4 + ii) : x4[ii];
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int i = lt + 256 * b;
            const int ii = (i < n8) ? i : 0;
            xa[b] = GLD ? __ldg(x4 + 2 * ii) : x4[2 * ii];
            xb[b] = GLD ? __ldg(x4 + 2 * ii + 1) : x4[2 * ii + 1];
            wv[b] = __ldg(w8 + ii);
        }
        float s = 0.0f;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            if (lt + 256 * a < n4) {
                s = __fmaf_rn(xs[a].x, xs[a].x, s);
                s = __fmaf_rn(xs[a].y, xs[a].y, s);
                s = __fmaf_rn(xs[a].z, xs[a].z, s);
                s = __fmaf_rn(xs[a].w, xs[a].w, s);
            }
        }
        s = warp_sum(s);
        if (lane == 0) sh_n[g * 8 + lw] = s;
    }
    __syncthreads();
    if (act) {
        const float tt = (lane < 8) ? sh_n[g * 8 + lane] : 0.0f;
        const float s = __shfl_sync(0xffffffffu, warp_sum(tt), 0);
        const float r = rsqrtf(__fadd_rn(__fdiv_rn(s, static_cast<float>(C)), eps));
        uint4* o8 = reinterpret_cast<uint4*>(t.u[g] + row * static_cast<size_t>(C));
        uint4* st8 = reinterpret_cast<uint4*>(u_st + static_cast<size_t>(g) * 2304);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int i = lt + 256 * b;
            if (i < n8) {
                const uint32_t ws[4] = {wv[b].x, wv[b].y, wv[b].z, wv[b].w};
                const float xv[8] = {xa[b].x, xa[b].y, xa[b].z, xa[b].w, xb[b].x, xb[b].y, xb[b].z, xb[b].w};
                uint32_t os[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float o0 = __fmul_rn(bf_u16(static_cast<uint16_t>(ws[k] & 0xffffu)), __fmul_rn(xv[2 * k], r));
                    const float o1 = __fmul_rn(bf_u16(static_cast<uint16_t>(ws[k] >> 16)), __fmul_rn(xv[2 * k + 1], r));
                    os[k] = pack_bf16_pair(o0, o1);
                }
                const uint4 ov = make_uint4(os[0], os[1], os[2], os[3]);
                o8[i] = ov;
                st8[i] = ov;
            }
        }
    }
    if (t.n_dot <= 0) return;
    __syncthreads();
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        if (d < t.n_dot) {
            const int J = t.dot_j[d];
            for (int j0 = 0; j0 < J; j0 += 32) {
                rowdot_warp_body(u_st + static_cast<size_t>(t.dot_role[d]) * 2304, t.dot_w[d], t.dot_out_bf16[d],
                                 t.dot_out_fp32[d], (d == 0 && t.pick) ? sc_st : nullptr, row, J, C, t.dot_act[d], j0 + wi);
            }
        }
    }
    if (!t.pick) return;
    __syncthreads();
    if (wi == 0) {
        moe_topk_warp_body(sc_st, t.topk_bias, t.pick + row * t.top_k, t.wts + row * t.top_k, t.dot_j[0], t.top_k,
                           t.route_scale);
    }
}

// AttnRes + RMSNorm of each AttnRes output + rowdots (+ router top-k) of one row in one block: replaces
// launch_attn_res_ar + nq x launch_rms_norm_bf16 + launch_rowdot_bf16 (+ launch_moe_topk). query == nullptr
// (visit 0): the partial row is the AttnRes output (N = 1, NQ = 1).
template <int N, int NQ>
__global__ void __launch_bounds__(1024) ar_head_kernel(
    AttnResBlocks blocks, const void* __restrict__ partial, int partial_bf16,
    const float* __restrict__ query, ArNormArgs a, int rows, int C, float eps) {
    __shared__ float sh_s[5 * 8];
    __shared__ float sh_d[15 * 8];
    __shared__ float wts[15];
    __shared__ float sh_n[4 * 8];
    __shared__ float sc_st[128];
    __shared__ __align__(16) float h_st[3 * 2304];
    __shared__ __align__(16) __nv_bfloat16 u_st[3 * 2304];
    const size_t row = blockIdx.x;
    const int g = static_cast<int>(threadIdx.x) >> 8;
    const int lt = static_cast<int>(threadIdx.x) & 255;
    if (query) {
        attn_res_n_body<N, NQ>(blocks, partial, partial_bf16, query, h_st, 2304, C, eps, row, g == 0, lt, sh_s, sh_d, wts);
    } else {
        const size_t row_off = row * static_cast<size_t>(C);
        for (int c = threadIdx.x; c < C; c += 1024) {
            h_st[c] = partial_bf16 ? bf_f(static_cast<const __nv_bfloat16*>(partial)[row_off + c])
                                   : static_cast<const float*>(partial)[row_off + c];
        }
    }
    __syncthreads();
    if (a.ar_out) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float4* dst = reinterpret_cast<float4*>(a.ar_out + (static_cast<size_t>(q) * rows + row) * C);
            const float4* src = reinterpret_cast<const float4*>(h_st + static_cast<size_t>(q) * 2304);
            for (int i = threadIdx.x; i < (C >> 2); i += 1024) dst[i] = src[i];
        }
    }
    head_tail_body<false>(h_st, h_st + 2304, h_st + 2 * 2304, a.t, NQ, row, C, eps, sh_n, u_st, sc_st);
}

// ---- Loop controllers of up to 3 roles in one launch per step ----
// Step 1 (blockIdx.y = role): message of the role (loop_messages_role_kernel, C <= 2304 path), then the norm +
// concat of loop_gate_norm_concat_kernel (C % 4 == 0 path) with the message row from shared memory.
__global__ void __launch_bounds__(256) ctrl_msg_concat_kernel(
    const __nv_bfloat16* __restrict__ bank0,
    const __nv_bfloat16* __restrict__ bank1,
    CtrlMultiArgs a, int C, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv[2], w[2];
    __shared__ __align__(16) float m_st[2304];
    constexpr int kMaxCol = 9;
    const size_t row = blockIdx.x;
    const int role = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* b0_ptr = bank0 + row * C;
    const __nv_bfloat16* b1_ptr = bank1 + row * C;
    const float* query = a.query[role];
    float* dst = a.msg[role] + row * C;
    const float4* h4 = reinterpret_cast<const float4*>(a.h[role] + row * C);
    const int n4 = C >> 2;   // <= 576

    float x0[kMaxCol], x1[kMaxCol], qv[kMaxCol];
    float4 hv[3];
#pragma unroll
    for (int k = 0; k < kMaxCol; ++k) {
        const int i = tid + k * 256;
        const int ii = (i < C) ? i : 0;
        x0[k] = bf_f(__ldg(b0_ptr + ii));
        x1[k] = bf_f(__ldg(b1_ptr + ii));
        qv[k] = __ldg(query + ii);
    }
#pragma unroll
    for (int e = 0; e < 3; ++e) {
        const int i = tid + e * 256;
        hv[e] = __ldg(h4 + ((i < n4) ? i : 0));
    }

    float ss[2] = {0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < kMaxCol; ++k) {
        if (tid + k * 256 < C) {
            ss[0] = __fmaf_rn(x0[k], x0[k], ss[0]);
            ss[1] = __fmaf_rn(x1[k], x1[k], ss[1]);
        }
    }
    block_sums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(C)), eps));
        inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(C)), eps));
    }
    __syncthreads();
    const float i0 = inv[0], i1 = inv[1];
    float dots[2] = {0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < kMaxCol; ++k) {
        if (tid + k * 256 < C) {
            x0[k] = __fmul_rn(x0[k], i0);
            x1[k] = __fmul_rn(x1[k], i1);
            dots[0] = __fmaf_rn(qv[k], x0[k], dots[0]);
            dots[1] = __fmaf_rn(qv[k], x1[k], dots[1]);
        }
    }
    block_sums<2>(dots, sh);
    if (threadIdx.x == 0) {
        const float qsc = query_scale(C);
        softmax2(__fmul_rn(dots[0], qsc), __fmul_rn(dots[1], qsc), w);
    }
    __syncthreads();
    const float w0 = w[0], w1 = w[1];
#pragma unroll
    for (int k = 0; k < kMaxCol; ++k) {
        const int i = tid + k * 256;
        if (i < C) {
            const float mv = __fadd_rn(__fmul_rn(w0, x0[k]), __fmul_rn(w1, x1[k]));
            dst[i] = mv;
            m_st[i] = mv;
        }
    }
    __syncthreads();

    const float4* m4 = reinterpret_cast<const float4*>(m_st);
    float4 mv4[3];
    float s2[2] = {0.0f, 0.0f};
#pragma unroll
    for (int e = 0; e < 3; ++e) {
        const int i = tid + e * 256;
        if (i < n4) {
            const float4 hq = hv[e];
            const float4 mq = m4[i];
            mv4[e] = mq;
            s2[0] = __fmaf_rn(hq.x, hq.x, __fmaf_rn(hq.y, hq.y, __fmaf_rn(hq.z, hq.z, __fmaf_rn(hq.w, hq.w, s2[0]))));
            s2[1] = __fmaf_rn(mq.x, mq.x, __fmaf_rn(mq.y, mq.y, __fmaf_rn(mq.z, mq.z, __fmaf_rn(mq.w, mq.w, s2[1]))));
        }
    }
    block_sums<2>(s2, sh);
    if (threadIdx.x == 0) {
        inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(s2[0], static_cast<float>(C)), eps));
        inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(s2[1], static_cast<float>(C)), eps));
    }
    __syncthreads();
    const float ih = inv[0], im = inv[1];
    uint2* dh = reinterpret_cast<uint2*>(a.concat[role] + row * (2 * C));
    uint2* dm = reinterpret_cast<uint2*>(a.concat[role] + row * (2 * C) + C);
#pragma unroll
    for (int e = 0; e < 3; ++e) {
        const int i = tid + e * 256;
        if (i < n4) {
            const float4 hq = hv[e];
            const float4 mq = mv4[e];
            dh[i] = make_uint2(pack_bf16_pair(__fmul_rn(hq.x, ih), __fmul_rn(hq.y, ih)),
                               pack_bf16_pair(__fmul_rn(hq.z, ih), __fmul_rn(hq.w, ih)));
            dm[i] = make_uint2(pack_bf16_pair(__fmul_rn(mq.x, im), __fmul_rn(mq.y, im)),
                               pack_bf16_pair(__fmul_rn(mq.z, im), __fmul_rn(mq.w, im)));
        }
    }
}

// Step 2: gate down, the arithmetic of loop_gate_down_batch_kernel per (row, rank row): 128 threads, one block
// per rank row for up to RB rows, blockIdx.y = role. A row past the end repeats the last row; it is not stored.
template <int RB>
__global__ void __launch_bounds__(128) ctrl_down_kernel(CtrlMultiArgs a, int rows, int C, int rank) {
    __shared__ float sh[RB][4];
    const int r_out = static_cast<int>(blockIdx.x);
    if (r_out >= rank) return;
    const int role = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int K = 2 * C;
    const int n8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(a.down[role] + static_cast<size_t>(r_out) * K);
    const uint4* xr[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        xr[r] = reinterpret_cast<const uint4*>(a.concat[role] + static_cast<size_t>(min(r, rows - 1)) * K);
    }
    float acc[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (int i = tid; i < n8; i += 128) {
        const uint4 wv = __ldg(w8 + i);
        const float wf0 = bf_u16(static_cast<uint16_t>(wv.x & 0xffffu));
        const float wf1 = bf_u16(static_cast<uint16_t>(wv.x >> 16));
        const float wf2 = bf_u16(static_cast<uint16_t>(wv.y & 0xffffu));
        const float wf3 = bf_u16(static_cast<uint16_t>(wv.y >> 16));
        const float wf4 = bf_u16(static_cast<uint16_t>(wv.z & 0xffffu));
        const float wf5 = bf_u16(static_cast<uint16_t>(wv.z >> 16));
        const float wf6 = bf_u16(static_cast<uint16_t>(wv.w & 0xffffu));
        const float wf7 = bf_u16(static_cast<uint16_t>(wv.w >> 16));
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const uint4 xv = __ldg(xr[r] + i);
            float acc_r = acc[r];
            acc_r = __fmaf_rn(wf0, bf_u16(static_cast<uint16_t>(xv.x & 0xffffu)), acc_r);
            acc_r = __fmaf_rn(wf1, bf_u16(static_cast<uint16_t>(xv.x >> 16)), acc_r);
            acc_r = __fmaf_rn(wf2, bf_u16(static_cast<uint16_t>(xv.y & 0xffffu)), acc_r);
            acc_r = __fmaf_rn(wf3, bf_u16(static_cast<uint16_t>(xv.y >> 16)), acc_r);
            acc_r = __fmaf_rn(wf4, bf_u16(static_cast<uint16_t>(xv.z & 0xffffu)), acc_r);
            acc_r = __fmaf_rn(wf5, bf_u16(static_cast<uint16_t>(xv.z >> 16)), acc_r);
            acc_r = __fmaf_rn(wf6, bf_u16(static_cast<uint16_t>(xv.w & 0xffffu)), acc_r);
            acc_r = __fmaf_rn(wf7, bf_u16(static_cast<uint16_t>(xv.w >> 16)), acc_r);
            acc[r] = acc_r;
        }
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        const float ws = warp_sum(acc[r]);
        if (lane == 0) sh[r][warp] = ws;
    }
    __syncthreads();
    if (tid < RB && tid < rows) {
        const int r = tid;
        const float s = sh[r][0] + sh[r][1] + sh[r][2] + sh[r][3];
        a.zeta[role][static_cast<size_t>(r) * rank + r_out] = to_bf(s);
    }
}

// Step 3: gate up, the arithmetic of loop_gate_up_batch_kernel per (row, channel): 64 threads (one channel
// each), 8 rows per block (blockIdx.y), blockIdx.z = role, rank <= 64. The output may be the h buffer of the role.
__global__ void __launch_bounds__(64) ctrl_up_kernel(CtrlMultiArgs a, int rows, int C, int rank) {
    constexpr int RB = 8;
    __shared__ float z[RB][64];
    const int row0 = static_cast<int>(blockIdx.y) * RB;
    const int role = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int i = static_cast<int>(blockIdx.x) * 64 + tid;
    const int ic = (i < C) ? i : (C - 1);
    const int n8 = rank >> 3;   // <= 8

    float hv[RB], mv[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        const size_t rr = static_cast<size_t>(min(row0 + r, rows - 1));
        if (tid < rank) z[r][tid] = bf_f(a.zeta[role][rr * rank + tid]);
        hv[r] = a.h[role][rr * C + ic];
        mv[r] = a.msg[role][rr * C + ic];
    }
    __syncthreads();
    if (i >= C) return;
    const uint4* f8 = reinterpret_cast<const uint4*>(a.forget[role] + static_cast<size_t>(i) * rank);
    const uint4* g8 = reinterpret_cast<const uint4*>(a.gain[role] + static_cast<size_t>(i) * rank);

    float sf[RB], sg[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) { sf[r] = 0.0f; sg[r] = 0.0f; }
    for (int q = 0; q < n8; ++q) {
        const uint4 fq = __ldg(f8 + q);
        const uint4 gq = __ldg(g8 + q);
        const float fv[8] = {
            bf_u16(static_cast<uint16_t>(fq.x & 0xffffu)), bf_u16(static_cast<uint16_t>(fq.x >> 16)),
            bf_u16(static_cast<uint16_t>(fq.y & 0xffffu)), bf_u16(static_cast<uint16_t>(fq.y >> 16)),
            bf_u16(static_cast<uint16_t>(fq.z & 0xffffu)), bf_u16(static_cast<uint16_t>(fq.z >> 16)),
            bf_u16(static_cast<uint16_t>(fq.w & 0xffffu)), bf_u16(static_cast<uint16_t>(fq.w >> 16))
        };
        const float gv[8] = {
            bf_u16(static_cast<uint16_t>(gq.x & 0xffffu)), bf_u16(static_cast<uint16_t>(gq.x >> 16)),
            bf_u16(static_cast<uint16_t>(gq.y & 0xffffu)), bf_u16(static_cast<uint16_t>(gq.y >> 16)),
            bf_u16(static_cast<uint16_t>(gq.z & 0xffffu)), bf_u16(static_cast<uint16_t>(gq.z >> 16)),
            bf_u16(static_cast<uint16_t>(gq.w & 0xffffu)), bf_u16(static_cast<uint16_t>(gq.w >> 16))
        };
#pragma unroll
        for (int r = 0; r < RB; ++r) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float zr = z[r][8 * q + t];
                sf[r] = __fmaf_rn(fv[t], zr, sf[r]);
                sg[r] = __fmaf_rn(gv[t], zr, sg[r]);
            }
        }
    }
    float* out = a.gated[role];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        if (row0 + r < rows) {
            const float fg = tanhf(sf[r]);
            const float gg = tanhf(sg[r]);
            const float keep = __fsub_rn(1.0f, fg);
            const float old_v = __fmul_rn(keep, hv[r]);
            const float add_v = __fmul_rn(gg, mv[r]);
            out[static_cast<size_t>(row0 + r) * C + i] = __fadd_rn(old_v, add_v);
        }
    }
}

// Step 4: RMSNorm of the gated rows of each role, rowdots and router top-k (head_tail_body).
__global__ void __launch_bounds__(1024) ctrl_tail_kernel(CtrlMultiArgs a, int roles, int C, float eps) {
    __shared__ float sh_n[4 * 8];
    __shared__ float sc_st[128];
    __shared__ __align__(16) __nv_bfloat16 u_st[3 * 2304];
    const size_t row = blockIdx.x;
    const size_t ro = row * static_cast<size_t>(C);
    head_tail_body<true>(a.gated[0] + ro, roles > 1 ? a.gated[1] + ro : nullptr, roles > 2 ? a.gated[2] + ro : nullptr,
                         a.t, roles, row, C, eps, sh_n, u_st, sc_st);
}

// ---- Prefill: BF16 tensor-core GEMM out[rows, N] = x[rows, K] . w[N, K]^T with BK columns of K staged per step ----
// gemm_bf16_prefill_kernel stages 32 columns per step, so it makes K / 32 load -> barrier -> mma steps (144 for
// the gate down GEMM), and its block holds 4 row tiles of 16 rows, so the gate down GEMM (N = 64) has rows / 64
// blocks. Here a block holds one of those row tiles (the same rows, the same A / B fragments at the same lanes)
// and each step stages 128 columns: the same mma sequence per accumulator (lo then hi for each 32 columns, in
// rising column order). Output: bf16 pairs, as the reference.
__global__ void __launch_bounds__(128) gemm_bf16_staged_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int N, int K) {
    constexpr int MT = 1;
    constexpr int BK = 128;
    constexpr int BM = 16 * MT;
    constexpr int KV = BK / 8;            // uint4 per staged row
    constexpr int NX = BM * KV / 128;     // x loads per thread and step
    constexpr int NW = 64 * KV / 128;     // w loads per thread and step
    __shared__ __align__(16) uint16_t sx[BM][BK];
    __shared__ __align__(16) uint16_t sw[64][BK];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (t0 >= rows || n_blk_base >= N) return;
    const int n_warp_base = n_blk_base + warp * 16;

    float acc[MT][2][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int p = 0; p < NX; ++p) {
            const int idx = tid + p * 128;
            const int lr = idx / KV;
            const int lk = (idx % KV) * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t0 + lr < rows && k0 + lk < K) {
                v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(t0 + lr) * K + k0 + lk));
            }
            *reinterpret_cast<uint4*>(&sx[lr][lk]) = v;
        }
#pragma unroll
        for (int p = 0; p < NW; ++p) {
            const int idx = tid + p * 128;
            const int lr = idx / KV;
            const int lk = (idx % KV) * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (n_blk_base + lr < N && k0 + lk < K) {
                v = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(n_blk_base + lr) * K + k0 + lk));
            }
            *reinterpret_cast<uint4*>(&sw[lr][lk]) = v;
        }
        __syncthreads();

        for (int kk = 0; kk < BK && k0 + kk < K; kk += 32) {
            uint32_t b_lo[2][2], b_hi[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int wr = warp * 16 + nt * 8 + g;
                b_lo[nt][0] = *reinterpret_cast<const uint32_t*>(&sw[wr][kk + 2 * t]);
                b_lo[nt][1] = *reinterpret_cast<const uint32_t*>(&sw[wr][kk + 2 * t + 8]);
                b_hi[nt][0] = *reinterpret_cast<const uint32_t*>(&sw[wr][kk + 16 + 2 * t]);
                b_hi[nt][1] = *reinterpret_cast<const uint32_t*>(&sw[wr][kk + 16 + 2 * t + 8]);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (t0 + mt * 16 >= rows) break;
                const int r0 = mt * 16 + g;
                const int r1 = r0 + 8;
                const uint32_t a_lo0 = *reinterpret_cast<const uint32_t*>(&sx[r0][kk + 2 * t]);
                const uint32_t a_lo1 = *reinterpret_cast<const uint32_t*>(&sx[r1][kk + 2 * t]);
                const uint32_t a_lo2 = *reinterpret_cast<const uint32_t*>(&sx[r0][kk + 2 * t + 8]);
                const uint32_t a_lo3 = *reinterpret_cast<const uint32_t*>(&sx[r1][kk + 2 * t + 8]);
                const uint32_t a_hi0 = *reinterpret_cast<const uint32_t*>(&sx[r0][kk + 16 + 2 * t]);
                const uint32_t a_hi1 = *reinterpret_cast<const uint32_t*>(&sx[r1][kk + 16 + 2 * t]);
                const uint32_t a_hi2 = *reinterpret_cast<const uint32_t*>(&sx[r0][kk + 16 + 2 * t + 8]);
                const uint32_t a_hi3 = *reinterpret_cast<const uint32_t*>(&sx[r1][kk + 16 + 2 * t + 8]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_bf16_m16n8k16(acc[mt][nt], a_lo0, a_lo1, a_lo2, a_lo3, b_lo[nt][0], b_lo[nt][1]);
                    mma_bf16_m16n8k16(acc[mt][nt], a_hi0, a_hi1, a_hi2, a_hi3, b_hi[nt][0], b_hi[nt][1]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = t0 + mt * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = n_warp_base + nt * 8 + 2 * t;
            if (c0 + 1 < N) {
                if (r0 < rows) {
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(r0) * N + c0) =
                        __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
                }
                if (r1 < rows) {
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(r1) * N + c0) =
                        __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
                }
            } else if (c0 < N) {
                if (r0 < rows) out_bf16[static_cast<size_t>(r0) * N + c0] = to_bf(acc[mt][nt][0]);
                if (r1 < rows) out_bf16[static_cast<size_t>(r1) * N + c0] = to_bf(acc[mt][nt][2]);
            }
        }
    }
}

// ---- Prefill loop gate up: loop_gate_up_tc_kernel with 64 rank columns staged per step and the h / m loads of
// the epilogue issued with the first staging loads (C % 64 == 0, rank % 32 == 0). Same tiles and mma sequence. ----
__global__ void __launch_bounds__(128) loop_gate_up_tc_staged_kernel(
    const float* h,
    const float* __restrict__ m,
    const __nv_bfloat16* __restrict__ zeta,
    const __nv_bfloat16* __restrict__ forget,
    const __nv_bfloat16* __restrict__ gain,
    float* out,
    int rows, int C, int rank) {
    __shared__ __align__(16) uint16_t sz[64][64];
    __shared__ __align__(16) uint16_t sw_f[64][64];
    __shared__ __align__(16) uint16_t sw_g[64][64];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int n_blk_base = static_cast<int>(blockIdx.x) * 64;
    if (t0 >= rows || n_blk_base >= C) return;
    const int n_warp_base = n_blk_base + warp * 16;

    // epilogue operands: rows r0 = t0 + mt * 16 + g and r0 + 8, channels c0, c0 + 1 with c0 = n_warp_base + nt * 8 + 2t
    float2 hl[4][2][2], ml[4][2][2];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = n_warp_base + nt * 8 + 2 * t;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int r = t0 + mt * 16 + g + 8 * e;
                const size_t base = static_cast<size_t>(r < rows ? r : t0) * C + c0;
                hl[mt][nt][e] = *reinterpret_cast<const float2*>(h + base);
                ml[mt][nt][e] = __ldg(reinterpret_cast<const float2*>(m + base));
            }
        }
    }

    float acc_f[4][2][4];
    float acc_g[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc_f[mt][nt][0] = acc_f[mt][nt][1] = acc_f[mt][nt][2] = acc_f[mt][nt][3] = 0.0f;
            acc_g[mt][nt][0] = acc_g[mt][nt][1] = acc_g[mt][nt][2] = acc_g[mt][nt][3] = 0.0f;
        }

    for (int k0 = 0; k0 < rank; k0 += 64) {
        uint4 zl[4], fl[4], gl[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 128;
            const int lr = idx >> 3;       // 0..63
            const int lk = (idx & 7) * 8;  // 0..56
            const bool kok = k0 + lk < rank;
            const bool zok = kok && (t0 + lr < rows);
            const uint4 zv = __ldg(reinterpret_cast<const uint4*>(zeta + static_cast<size_t>(zok ? t0 + lr : t0) * rank + (kok ? k0 + lk : 0)));
            zl[p] = zok ? zv : make_uint4(0u, 0u, 0u, 0u);
            const size_t woff = static_cast<size_t>(n_blk_base + lr) * rank + (kok ? k0 + lk : 0);
            const uint4 fv = __ldg(reinterpret_cast<const uint4*>(forget + woff));
            const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gain + woff));
            fl[p] = kok ? fv : make_uint4(0u, 0u, 0u, 0u);
            gl[p] = kok ? gv : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 128;
            const int lr = idx >> 3;
            const int lk = (idx & 7) * 8;
            *reinterpret_cast<uint4*>(&sz[lr][lk]) = zl[p];
            *reinterpret_cast<uint4*>(&sw_f[lr][lk]) = fl[p];
            *reinterpret_cast<uint4*>(&sw_g[lr][lk]) = gl[p];
        }
        __syncthreads();

        for (int kk = 0; kk < 64 && k0 + kk < rank; kk += 32) {
            uint32_t bf_lo[2][2], bf_hi[2][2], bg_lo[2][2], bg_hi[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int wr = warp * 16 + nt * 8 + g;
                bf_lo[nt][0] = *reinterpret_cast<const uint32_t*>(&sw_f[wr][kk + 2 * t]);
                bf_lo[nt][1] = *reinterpret_cast<const uint32_t*>(&sw_f[wr][kk + 2 * t + 8]);
                bf_hi[nt][0] = *reinterpret_cast<const uint32_t*>(&sw_f[wr][kk + 16 + 2 * t]);
                bf_hi[nt][1] = *reinterpret_cast<const uint32_t*>(&sw_f[wr][kk + 16 + 2 * t + 8]);
                bg_lo[nt][0] = *reinterpret_cast<const uint32_t*>(&sw_g[wr][kk + 2 * t]);
                bg_lo[nt][1] = *reinterpret_cast<const uint32_t*>(&sw_g[wr][kk + 2 * t + 8]);
                bg_hi[nt][0] = *reinterpret_cast<const uint32_t*>(&sw_g[wr][kk + 16 + 2 * t]);
                bg_hi[nt][1] = *reinterpret_cast<const uint32_t*>(&sw_g[wr][kk + 16 + 2 * t + 8]);
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (t0 + mt * 16 >= rows) break;
                const int r0 = mt * 16 + g;
                const int r1 = r0 + 8;
                const uint32_t a_lo0 = *reinterpret_cast<const uint32_t*>(&sz[r0][kk + 2 * t]);
                const uint32_t a_lo1 = *reinterpret_cast<const uint32_t*>(&sz[r1][kk + 2 * t]);
                const uint32_t a_lo2 = *reinterpret_cast<const uint32_t*>(&sz[r0][kk + 2 * t + 8]);
                const uint32_t a_lo3 = *reinterpret_cast<const uint32_t*>(&sz[r1][kk + 2 * t + 8]);
                const uint32_t a_hi0 = *reinterpret_cast<const uint32_t*>(&sz[r0][kk + 16 + 2 * t]);
                const uint32_t a_hi1 = *reinterpret_cast<const uint32_t*>(&sz[r1][kk + 16 + 2 * t]);
                const uint32_t a_hi2 = *reinterpret_cast<const uint32_t*>(&sz[r0][kk + 16 + 2 * t + 8]);
                const uint32_t a_hi3 = *reinterpret_cast<const uint32_t*>(&sz[r1][kk + 16 + 2 * t + 8]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_bf16_m16n8k16(acc_f[mt][nt], a_lo0, a_lo1, a_lo2, a_lo3, bf_lo[nt][0], bf_lo[nt][1]);
                    mma_bf16_m16n8k16(acc_f[mt][nt], a_hi0, a_hi1, a_hi2, a_hi3, bf_hi[nt][0], bf_hi[nt][1]);
                    mma_bf16_m16n8k16(acc_g[mt][nt], a_lo0, a_lo1, a_lo2, a_lo3, bg_lo[nt][0], bg_lo[nt][1]);
                    mma_bf16_m16n8k16(acc_g[mt][nt], a_hi0, a_hi1, a_hi2, a_hi3, bg_hi[nt][0], bg_hi[nt][1]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = n_warp_base + nt * 8 + 2 * t;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int r = t0 + mt * 16 + g + 8 * e;
                if (r < rows) {
                    const float fg0 = tanhf(acc_f[mt][nt][2 * e]);
                    const float gg0 = tanhf(acc_g[mt][nt][2 * e]);
                    const float fg1 = tanhf(acc_f[mt][nt][2 * e + 1]);
                    const float gg1 = tanhf(acc_g[mt][nt][2 * e + 1]);
                    float2 o;
                    o.x = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fg0), hl[mt][nt][e].x), __fmul_rn(gg0, ml[mt][nt][e].x));
                    o.y = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fg1), hl[mt][nt][e].y), __fmul_rn(gg1, ml[mt][nt][e].y));
                    *reinterpret_cast<float2*>(out + static_cast<size_t>(r) * C + c0) = o;
                }
            }
        }
    }
}

// =============================================================================
// 15. perf/node-p7a: prefill loop controller of one role and one 16-row tile in one block
// =============================================================================
// Replaces, per role, launch_loop_messages_role + launch_loop_gate (rows > 16) + launch_rms_norm_bf16 (fp32 input).
// The message, the norm-concat input of the gate down GEMM and the gate output are not written to global memory:
// the block reads the two banks and h three times (per-row scalars, gate down, gate up) and writes the RMSNorm
// output. Every output element is made by the fp32 operations of the reference kernels in the same order:
//   stage A  loop_messages_role_kernel (C <= 2304 path) and the sums of loop_gate_norm_concat_kernel: a group of
//            256 threads is the block of the reference kernel for one row (4 rows per pass, 4 passes);
//   stage B  gemm_bf16_staged_kernel: warp w (0..7) has the accumulator of the 8-column tile w of the reference
//            (same A / B fragments at the same lanes, lo then hi for each 32 columns in rising column order).
//            Threads 256..1023 stage 256 columns per step into one of two buffers and make the bf16 input of
//            loop_gate_norm_concat_kernel on the way; warps 0..7 read the other buffer with ldmatrix;
//   stage C  loop_gate_up_tc_staged_kernel in 36 rounds of 64 channels: warps 0..15 have the accumulators of the
//            8 channel tiles for forget and gain (same fragments at the same lanes, same mma order), each thread
//            then makes one gate output; then rms_norm_bf16_kernel (fp32, C % 8 == 0 path) on the gated rows from
//            shared memory (group of 256 threads = block of the reference kernel).
// The stages in shared memory keep the 16 B pieces of a row rotated by the row number (cpf_swz), so that ldmatrix
// has no bank conflict. C = 2304, rank = 64. Shared memory (dynamic, 100,864 B): arena 73,728 B (stage A: 4 message
// rows; stage C: 8 gated rows), tail 24,576 B (sums; forget / gain stages; with the arena: the two buffers of stage
// B), zeta tile 2,048 B, row scalars 512 B. One block per SM (1,024 threads, 64 registers).
constexpr int kCpfC = 2304;
constexpr int kCpfRank = 64;
constexpr int kCpfK = 2 * kCpfC;
constexpr int kCpfBK = 256;
constexpr int kCpfSteps = kCpfK / kCpfBK;          // 18
constexpr int kCpfHSteps = kCpfC / kCpfBK;         // 9: steps of the h half
constexpr int kCpfArenaBytes = 8 * kCpfC * 4;      // 73,728
constexpr int kCpfZtBytes = 16 * kCpfRank * 2;     // 2,048
constexpr int kCpfScBytes = 16 * 8 * 4;            // 512
constexpr int kCpfTailBytes = 3 * 8192;           // stage A and RMSNorm: sums (320 floats); gate up rounds: 2 stages + sums
constexpr int kCpfSmemBytes = kCpfArenaBytes + kCpfZtBytes + kCpfScBytes + kCpfTailBytes;   // 100,864

// Place of the 16 B piece `piece` of row `row` in a shared-memory stage: the pieces are rotated by the row inside
// each group of 8 pieces (128 B), so that the 8 rows of an ldmatrix matrix are in different banks.
__device__ __forceinline__ int cpf_swz(int piece, int row) { return (piece & ~7) | ((piece + row) & 7); }

// block_sums for a group of 256 threads (8 warps) of a larger block: the same additions in the same order.
// sh8: N x 8 floats that no thread reads or writes between this call and the block barrier before it.
template <int N>
__device__ __forceinline__ void cpf_group_sums(float (&v)[N], float* sh8) {
    const int lane = threadIdx.x & 31;
    const int w = (threadIdx.x >> 5) & 7;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) sh8[i * 8 + w] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float t = (lane < 8) ? sh8[i * 8 + lane] : 0.0f;
        v[i] = __shfl_sync(0xffffffffu, warp_sum(t), 0);
    }
}

__global__ void __launch_bounds__(1024, 1) ctrl_pf_kernel(
    const __nv_bfloat16* __restrict__ bank0,
    const __nv_bfloat16* __restrict__ bank1,
    CtrlPfArgs a, int rows, float eps) {
    extern __shared__ __align__(16) uint8_t cpf_sm[];
    float* const arena = reinterpret_cast<float*>(cpf_sm);
    float* const shs = reinterpret_cast<float*>(cpf_sm + kCpfArenaBytes);                             // tail: 320 floats of sums
    uint16_t* const zt = reinterpret_cast<uint16_t*>(cpf_sm + kCpfArenaBytes + kCpfTailBytes);        // [16][64]
    float* const sc = reinterpret_cast<float*>(cpf_sm + kCpfArenaBytes + kCpfTailBytes + kCpfZtBytes);  // [16][8]

    const int tid = static_cast<int>(threadIdx.x);
    const int role = static_cast<int>(blockIdx.x);
    const int t0 = static_cast<int>(blockIdx.y) * 16;
    const int grp = tid >> 8;
    const int lt = tid & 255;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const float* const hrole = a.h[role];
    const float cf = static_cast<float>(kCpfC);

    // ---------------- stage A: per-row scalars (message norms and weights, gate input norms) ----------------
    {
        const float* const query = a.query[role];
        float* const m_st = arena + grp * kCpfC;
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int rl = 4 * p + grp;
            const size_t ro = static_cast<size_t>(min(t0 + rl, rows - 1)) * kCpfC;
            const __nv_bfloat16* b0_ptr = bank0 + ro;
            const __nv_bfloat16* b1_ptr = bank1 + ro;
            float x0[9], x1[9];
            float ss[2] = {0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                const int i = lt + k * 256;
                const float v0 = bf_f(__ldg(b0_ptr + i));
                const float v1 = bf_f(__ldg(b1_ptr + i));
                x0[k] = v0;
                x1[k] = v1;
                ss[0] = __fmaf_rn(v0, v0, ss[0]);
                ss[1] = __fmaf_rn(v1, v1, ss[1]);
            }
            cpf_group_sums<2>(ss, shs + grp * 16);
            const float i0 = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], cf), eps));
            const float i1 = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], cf), eps));
            float dots[2] = {0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                const float q = __ldg(query + lt + k * 256);
                x0[k] = __fmul_rn(x0[k], i0);
                x1[k] = __fmul_rn(x1[k], i1);
                dots[0] = __fmaf_rn(q, x0[k], dots[0]);
                dots[1] = __fmaf_rn(q, x1[k], dots[1]);
            }
            cpf_group_sums<2>(dots, shs + 64 + grp * 16);
            const float qsc = query_scale(kCpfC);
            float w[2];
            softmax2(__fmul_rn(dots[0], qsc), __fmul_rn(dots[1], qsc), w);
            const float w0 = w[0], w1 = w[1];
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                m_st[lt + k * 256] = __fadd_rn(__fmul_rn(w0, x0[k]), __fmul_rn(w1, x1[k]));
            }
            __syncthreads();
            const float4* h4 = reinterpret_cast<const float4*>(hrole + ro);
            const float4* m4 = reinterpret_cast<const float4*>(m_st);
            float s2[2] = {0.0f, 0.0f};
#pragma unroll
            for (int e = 0; e < 3; ++e) {
                const int i = lt + e * 256;
                if (i < (kCpfC >> 2)) {
                    const float4 hq = h4[i];
                    const float4 mq = m4[i];
                    s2[0] = __fmaf_rn(hq.x, hq.x, __fmaf_rn(hq.y, hq.y, __fmaf_rn(hq.z, hq.z, __fmaf_rn(hq.w, hq.w, s2[0]))));
                    s2[1] = __fmaf_rn(mq.x, mq.x, __fmaf_rn(mq.y, mq.y, __fmaf_rn(mq.z, mq.z, __fmaf_rn(mq.w, mq.w, s2[1]))));
                }
            }
            cpf_group_sums<2>(s2, shs + 128 + grp * 16);
            if (lt == 0) {
                float* const scr = sc + rl * 8;
                scr[0] = i0;
                scr[1] = i1;
                scr[2] = w0;
                scr[3] = w1;
                scr[4] = rsqrtf(__fadd_rn(__fdiv_rn(s2[0], cf), eps));
                scr[5] = rsqrtf(__fadd_rn(__fdiv_rn(s2[1], cf), eps));
            }
        }
        __syncthreads();
    }

    // ---------------- stage B: gate down GEMM, zeta tile [16][64] ----------------
    // 18 steps of 256 columns. Threads 256..1023 stage step s into buffer s & 1 (arena and tail: 2 x 40,960 B); after
    // the barrier warps 0..7 run the mma of step s from that buffer while the other threads stage step s + 1 into
    // the other buffer: one barrier per step.
    {
        constexpr int kBuf = (16 + 64) * kCpfBK;                      // uint16 elements of one buffer: x [16][256], w [64][256]
        uint16_t* const sx = reinterpret_cast<uint16_t*>(arena);
        uint16_t* const sw = sx + 16 * kCpfBK;
        const __nv_bfloat16* const down = a.down[role];
        const bool prod = tid >= 256;
        const int p = tid - 256;                                       // 0..767
        // x units (4 columns of one row): p and, for p < 256, 768 + p. w pieces (8 columns of one w row): p, 768 + p
        // and, for p >= 256, 1536 + p - 256.
        const int xu[2] = {p, 768 + (p & 255)};
        const int wu[3] = {p, 768 + p, 1536 + ((p - 256) & 511)};
        const bool x2 = p < 256;
        size_t xoff[2];
        uint16_t* xdst[2];
        uint16_t* wdst[3];
        const __nv_bfloat16* wsrc[3];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int row = xu[q] >> 6, bj = xu[q] & 63;
            xoff[q] = static_cast<size_t>(min(t0 + row, rows - 1)) * kCpfC + 4 * bj;
            xdst[q] = sx + row * kCpfBK + 8 * cpf_swz(bj >> 1, row) + 4 * (bj & 1);
        }
#pragma unroll
        for (int q = 0; q < 3; ++q) {
            const int row = wu[q] >> 5, piece = wu[q] & 31;
            wdst[q] = sw + row * kCpfBK + 8 * cpf_swz(piece, row);
            wsrc[q] = down + static_cast<size_t>(row) * kCpfK + 8 * piece;
        }
        // warps 0..7: accumulators of the 8-column tile `warp` (reference: warp = warp >> 1, nt = warp & 1; same lanes).
        // ldmatrix lane: 8-element row r8 of matrix mi. A: (rows 0..7 | 8..15) x (columns 0..7 | 8..15) of 16 columns;
        // B: w rows 8 warp + r8, columns 8 mi of 32 columns.
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int r8 = lane & 7, mi = lane >> 3;
        const int xrow = r8 + 8 * (mi & 1), wrow = (warp & 7) * 8 + r8;
        const uint32_t xa_base = smem_u32(sx + xrow * kCpfBK), wb_base = smem_u32(sw + wrow * kCpfBK);
        // byte offsets inside a 128 B group for the pieces of 32 columns that start at piece 0 or 4 of the group
        uint32_t xo_lo[2], xo_hi[2], wo[2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            xo_lo[q] = 16u * static_cast<uint32_t>(cpf_swz(4 * q + (mi >> 1), xrow));
            xo_hi[q] = 16u * static_cast<uint32_t>(cpf_swz(4 * q + 2 + (mi >> 1), xrow));
            wo[q] = 16u * static_cast<uint32_t>(cpf_swz(4 * q + mi, wrow));
        }

        // the loads of step s are issued one step early
        float4 hv[2];
        uint2 xa[2], xb[2];
        uint4 wv[3];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            xa[q] = make_uint2(0u, 0u);
            xb[q] = make_uint2(0u, 0u);
            hv[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (prod && (q == 0 || x2)) hv[q] = *reinterpret_cast<const float4*>(hrole + xoff[q]);
        }
#pragma unroll
        for (int q = 0; q < 3; ++q) {
            wv[q] = make_uint4(0u, 0u, 0u, 0u);
            if (prod && (q < 2 || !x2)) wv[q] = __ldg(reinterpret_cast<const uint4*>(wsrc[q]));
        }
#pragma unroll 1
        for (int s = 0; s < kCpfSteps; ++s) {
            const int bo = (s & 1) * kBuf;
            if (prod) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    if (q == 0 || x2) {
                        const float4 s4 = *reinterpret_cast<const float4*>(sc + (xu[q] >> 6) * 8);        // i0, i1, w0, w1
                        const float2 s2 = *reinterpret_cast<const float2*>(sc + (xu[q] >> 6) * 8 + 4);    // ih, im
                        uint2 xo;
                        if (s < kCpfHSteps) {
                            xo = make_uint2(pack_bf16_pair(__fmul_rn(hv[q].x, s2.x), __fmul_rn(hv[q].y, s2.x)),
                                            pack_bf16_pair(__fmul_rn(hv[q].z, s2.x), __fmul_rn(hv[q].w, s2.x)));
                        } else {
                            const float m0 = __fadd_rn(__fmul_rn(s4.z, __fmul_rn(bf_u16(static_cast<uint16_t>(xa[q].x & 0xffffu)), s4.x)),
                                                       __fmul_rn(s4.w, __fmul_rn(bf_u16(static_cast<uint16_t>(xb[q].x & 0xffffu)), s4.y)));
                            const float m1 = __fadd_rn(__fmul_rn(s4.z, __fmul_rn(bf_u16(static_cast<uint16_t>(xa[q].x >> 16)), s4.x)),
                                                       __fmul_rn(s4.w, __fmul_rn(bf_u16(static_cast<uint16_t>(xb[q].x >> 16)), s4.y)));
                            const float m2 = __fadd_rn(__fmul_rn(s4.z, __fmul_rn(bf_u16(static_cast<uint16_t>(xa[q].y & 0xffffu)), s4.x)),
                                                       __fmul_rn(s4.w, __fmul_rn(bf_u16(static_cast<uint16_t>(xb[q].y & 0xffffu)), s4.y)));
                            const float m3 = __fadd_rn(__fmul_rn(s4.z, __fmul_rn(bf_u16(static_cast<uint16_t>(xa[q].y >> 16)), s4.x)),
                                                       __fmul_rn(s4.w, __fmul_rn(bf_u16(static_cast<uint16_t>(xb[q].y >> 16)), s4.y)));
                            xo = make_uint2(pack_bf16_pair(__fmul_rn(m0, s2.y), __fmul_rn(m1, s2.y)),
                                            pack_bf16_pair(__fmul_rn(m2, s2.y), __fmul_rn(m3, s2.y)));
                        }
                        *reinterpret_cast<uint2*>(xdst[q] + bo) = xo;
                    }
                }
#pragma unroll
                for (int q = 0; q < 3; ++q) {
                    if (q < 2 || !x2) *reinterpret_cast<uint4*>(wdst[q] + bo) = wv[q];
                }
                if (s + 1 < kCpfSteps) {
                    const int k1 = (s + 1) * kCpfBK;
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        if (q == 0 || x2) {
                            if (s + 1 < kCpfHSteps) {
                                hv[q] = *reinterpret_cast<const float4*>(hrole + xoff[q] + k1);
                            } else {
                                xa[q] = __ldg(reinterpret_cast<const uint2*>(bank0 + xoff[q] + (k1 - kCpfC)));
                                xb[q] = __ldg(reinterpret_cast<const uint2*>(bank1 + xoff[q] + (k1 - kCpfC)));
                            }
                        }
                    }
#pragma unroll
                    for (int q = 0; q < 3; ++q) {
                        if (q < 2 || !x2) wv[q] = __ldg(reinterpret_cast<const uint4*>(wsrc[q] + k1));
                    }
                }
            }
            __syncthreads();
            if (!prod) {
                const uint32_t bb = 2u * static_cast<uint32_t>(bo);
#pragma unroll
                for (int kk = 0; kk < kCpfBK; kk += 32) {
                    uint32_t a_lo[4], a_hi[4], b[4];
                    ldmatrix4(a_lo, xa_base + bb + 128 * (kk / 64) + xo_lo[(kk / 32) & 1]);
                    ldmatrix4(a_hi, xa_base + bb + 128 * (kk / 64) + xo_hi[(kk / 32) & 1]);
                    ldmatrix4(b, wb_base + bb + 128 * (kk / 64) + wo[(kk / 32) & 1]);
                    mma_bf16_m16n8k16(acc, a_lo[0], a_lo[1], a_lo[2], a_lo[3], b[0], b[1]);
                    mma_bf16_m16n8k16(acc, a_hi[0], a_hi[1], a_hi[2], a_hi[3], b[2], b[3]);
                }
            }
        }
        __syncthreads();
        if (!prod) {
            __nv_bfloat16* const zg = a.zeta[role];
            const int c0 = warp * 8 + 2 * t;
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[0], acc[1]);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[2], acc[3]);
            *reinterpret_cast<__nv_bfloat162*>(&zt[g * kCpfRank + 8 * cpf_swz(c0 >> 3, g) + (c0 & 7)]) = p0;
            *reinterpret_cast<__nv_bfloat162*>(&zt[(g + 8) * kCpfRank + 8 * cpf_swz(c0 >> 3, g + 8) + (c0 & 7)]) = p1;
            if (zg) {
                if (t0 + g < rows) *reinterpret_cast<__nv_bfloat162*>(zg + static_cast<size_t>(t0 + g) * kCpfRank + c0) = p0;
                if (t0 + g + 8 < rows) *reinterpret_cast<__nv_bfloat162*>(zg + static_cast<size_t>(t0 + g + 8) * kCpfRank + c0) = p1;
            }
        }
        __syncthreads();
    }

    // ---------------- stage C: gate up in 36 rounds of 64 channels, then RMSNorm ----------------
    {
        // tail area in the rounds: forget and gain stages [64][64] bf16 (2 x 8,192 B), sums [2][16][64] fp32 (8,192 B)
        uint16_t* const sfm = reinterpret_cast<uint16_t*>(shs);
        float* const sacc = shs + 4096;
        float* const gs = arena;                                       // [8][2304] gated rows (rows 0..7, then rows 8..15)
        // This thread makes one gate output per round: channel 64 r + cp of row cq in the even rounds and of row
        // cq ^ 8 in the odd rounds. Rows 0..7 go to shared memory at once, rows 8..15 stay in registers until the
        // RMSNorm of rows 0..7 is done (18 values per thread).
        const int cq = tid >> 6;
        const int cp = tid & 63;
        const uint32_t cro_e = static_cast<uint32_t>(min(t0 + cq, rows - 1)) * kCpfC + cp;      // rows * C < 2^32
        const uint32_t cro_o = static_cast<uint32_t>(min(t0 + (cq ^ 8), rows - 1)) * kCpfC + cp;
        // stage unit: 8 rank columns of forget (threads 0..511) or gain (threads 512..1023)
        const __nv_bfloat16* const wsrc = ((tid < 512) ? a.forget[role] : a.gain[role]) + static_cast<size_t>(tid & 511) * 8;
        // mma job of warps 0..15: 8-channel tile warp >> 1 of the round, forget (even warp) or gain (odd warp).
        // Reference: the accumulator of that tile (same fragments at the same lanes; lo, hi of rank columns 0..31,
        // then lo, hi of 32..63).
        const int r8 = lane & 7, mi = lane >> 3;
        const int jw = warp & 15;
        const int zrow = r8 + 8 * (mi & 1), frow = (jw >> 1) * 8 + r8;
        const uint32_t za_base = smem_u32(zt + zrow * kCpfRank);
        const uint32_t wb_base = smem_u32(sfm + (jw & 1) * (64 * kCpfRank) + frow * kCpfRank);
        float* const so = sacc + (jw & 1) * (16 * 64) + (jw >> 1) * 8 + 2 * t;
        float hold[18];
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(wsrc));
#pragma unroll
        for (int r = 0; r < 36; ++r) {
            const int crow = (r & 1) ? (cq ^ 8) : cq;
            const uint32_t cro = ((r & 1) ? cro_o : cro_e) + 64 * r;
            *reinterpret_cast<uint4*>(sfm + (tid >> 3) * kCpfRank + 8 * cpf_swz(tid & 7, (tid >> 3) & 63)) = wv;
            const float hval = hrole[cro];
            const float x0v = bf_f(__ldg(bank0 + cro));
            const float x1v = bf_f(__ldg(bank1 + cro));
            if (r + 1 < 36) wv = __ldg(reinterpret_cast<const uint4*>(wsrc + (r + 1) * 64 * kCpfRank));
            __syncthreads();
            if (tid < 512) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < kCpfRank; kk += 32) {
                    uint32_t a_lo[4], a_hi[4], b[4];
                    ldmatrix4(a_lo, za_base + 16u * static_cast<uint32_t>(cpf_swz(kk / 8 + (mi >> 1), zrow)));
                    ldmatrix4(a_hi, za_base + 16u * static_cast<uint32_t>(cpf_swz(kk / 8 + 2 + (mi >> 1), zrow)));
                    ldmatrix4(b, wb_base + 16u * static_cast<uint32_t>(cpf_swz(kk / 8 + mi, frow)));
                    mma_bf16_m16n8k16(acc, a_lo[0], a_lo[1], a_lo[2], a_lo[3], b[0], b[1]);
                    mma_bf16_m16n8k16(acc, a_hi[0], a_hi[1], a_hi[2], a_hi[3], b[2], b[3]);
                }
                *reinterpret_cast<float2*>(so + g * 64) = make_float2(acc[0], acc[1]);
                *reinterpret_cast<float2*>(so + (g + 8) * 64) = make_float2(acc[2], acc[3]);
            }
            __syncthreads();
            const float sf = sacc[crow * 64 + cp];
            const float sg = sacc[16 * 64 + crow * 64 + cp];
            const float4 s4 = *reinterpret_cast<const float4*>(sc + crow * 8);   // i0, i1, w0, w1 of the row
            const float mval = __fadd_rn(__fmul_rn(s4.z, __fmul_rn(x0v, s4.x)), __fmul_rn(s4.w, __fmul_rn(x1v, s4.y)));
            const float fg = tanhf(sf);
            const float gg = tanhf(sg);
            const float ov = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fg), hval), __fmul_rn(gg, mval));
            if (crow < 8) {
                gs[crow * kCpfC + 64 * r + cp] = ov;
            } else {
                hold[r >> 1] = ov;
            }
        }

        const uint4* const w8 = reinterpret_cast<const uint4*>(a.norm_w[role]);
        __nv_bfloat16* const uo = a.u[role];
        float* const go = a.gated[role];
        const float4* const x4 = reinterpret_cast<const float4*>(gs + grp * kCpfC);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            __syncthreads();
            if (e == 1) {
                // rows 8..15 of the tile: from the registers to shared memory (row cq of the odd rounds for cq < 8,
                // row cq of the even rounds for cq >= 8)
#pragma unroll
                for (int k = 0; k < 18; ++k) {
                    const int r = 2 * k + ((cq < 8) ? 1 : 0);
                    gs[(cq & 7) * kCpfC + 64 * r + cp] = hold[k];
                }
                __syncthreads();
            }
#pragma unroll
            for (int pp = 0; pp < 2; ++pp) {
                // group grp has gated row 4 * pp + grp of this half (shared memory row grp of the pass: see below)
                const int rr = t0 + 8 * e + 4 * pp + grp;
                const float4* const xr = x4 + pp * 4 * (kCpfC >> 2);
                float s[1] = {0.0f};
#pragma unroll
                for (int q = 0; q < 3; ++q) {
                    const int i = lt + q * 256;
                    if (i < (kCpfC >> 2)) {
                        const float4 v = xr[i];
                        s[0] = __fmaf_rn(v.x, v.x, s[0]);
                        s[0] = __fmaf_rn(v.y, v.y, s[0]);
                        s[0] = __fmaf_rn(v.z, v.z, s[0]);
                        s[0] = __fmaf_rn(v.w, v.w, s[0]);
                    }
                }
                cpf_group_sums<1>(s, shs + 192 + (2 * e + pp) * 32 + grp * 8);
                const float r = rsqrtf(__fadd_rn(__fdiv_rn(s[0], cf), eps));
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int i = lt + b * 256;
                    if (i < (kCpfC >> 3)) {
                        const float4 xa4 = xr[2 * i];
                        const float4 xb4 = xr[2 * i + 1];
                        const uint4 wv = __ldg(w8 + i);
                        const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
                        const float xv[8] = {xa4.x, xa4.y, xa4.z, xa4.w, xb4.x, xb4.y, xb4.z, xb4.w};
                        uint32_t os[4];
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float o0 = __fmul_rn(bf_u16(static_cast<uint16_t>(ws[k] & 0xffffu)), __fmul_rn(xv[2 * k], r));
                            const float o1 = __fmul_rn(bf_u16(static_cast<uint16_t>(ws[k] >> 16)), __fmul_rn(xv[2 * k + 1], r));
                            os[k] = pack_bf16_pair(o0, o1);
                        }
                        if (rr < rows) {
                            const size_t oo = static_cast<size_t>(rr) * kCpfC;
                            *reinterpret_cast<uint4*>(uo + oo + 8 * i) = make_uint4(os[0], os[1], os[2], os[3]);
                            if (go) {
                                float4* const g4o = reinterpret_cast<float4*>(go + oo);
                                g4o[2 * i] = xa4;
                                g4o[2 * i + 1] = xb4;
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

// perf/node-p7a: rel table of one stream without verify meta by the kernel that has no stack frame
// (rel_table_v8s_kernel). INK4060_REL_NOSTACK=0 gives rel_table_v8_kernel again (default on);
// set_rel_nostack_override: -1 = environment, 0 = off, 1 = on. The path is a part of bit 0 of INK4060_D10 (off when
// that bit is off or under INK4060_REFERENCE_KERNELS=1). rel_nostack_launches() counts its launches.
static std::atomic<int> g_rel_nostack_override{-1};
static std::atomic<uint64_t> g_rel_nostack_launches{0};
void set_rel_nostack_override(int mode) { g_rel_nostack_override.store(mode); }
uint64_t rel_nostack_launches() { return g_rel_nostack_launches.load(); }
static bool rel_nostack_on() {
    static const bool env_on = [] {
        const char* e = std::getenv("INK4060_REL_NOSTACK");
        return !(e && e[0]) || std::atoi(e) != 0;
    }();
    const int ov = g_rel_nostack_override.load(std::memory_order_relaxed);
    return ov < 0 ? env_on : ov != 0;
}

static bool d10_try_rel_table(
    const __nv_bfloat16* rel_raw, const __nv_bfloat16* rel_scale, const __nv_bfloat16* rel_proj,
    const RelMultiArgs& a, int total_rows, __nv_bfloat16* rel_tab,
    int heads, int d_rel, int rel_extent, int is_global, float rel_clip, float floor_pos, float alpha,
    cudaStream_t stream) {
    if (!d10_on(kD10Rel) || d_rel > 16 || (rel_extent & 7) != 0 || !d10_aligned16(rel_proj) || !d10_aligned16(rel_tab)) {
        return false;
    }
    d10_count(kD10Rel);
    if (a.num_streams == 1 && !a.meta[0] && rel_nostack_on()) {
        g_rel_nostack_launches.fetch_add(1, std::memory_order_relaxed);
        rel_table_v8s_kernel<<<total_rows * heads, 128, 0, stream>>>(
            rel_raw, rel_scale, rel_proj, a.pos0[0] - a.row_off[0], rel_tab, heads, d_rel, rel_extent, is_global, rel_clip, floor_pos, alpha);
        return true;
    }
    rel_table_v8_kernel<<<total_rows * heads, 128, 0, stream>>>(
        rel_raw, rel_scale, rel_proj, a, rel_tab, heads, d_rel, rel_extent, is_global, rel_clip, floor_pos, alpha);
    return true;
}

#define D10_AR_CASES(M)                                                                            \
    M(1, 1) M(2, 1) M(3, 1) M(4, 1) M(5, 1) M(1, 3) M(2, 3) M(3, 3) M(4, 3) M(5, 3)

static bool d10_try_attn_res(
    AttnResBlocks blocks, int n_blocks, const void* partial, int partial_bf16,
    const float* query, float* out_fp32, int nq, int rows, int C, float eps, cudaStream_t stream) {
    if (!d10_on(kD10Ar) || !query || n_blocks < 0 || n_blocks > 4 || C > 2304 || (nq != 1 && nq != 3)) return false;
    d10_count(kD10Ar);
    switch ((n_blocks + 1) * 4 + nq) {
#define D10_AR_LAUNCH(N, NQ)                                                                       \
    case (N) * 4 + (NQ):                                                                           \
        attn_res_n_kernel<N, NQ><<<rows, 256, 0, stream>>>(blocks, partial, partial_bf16, query, out_fp32, rows, C, eps); \
        break;
        D10_AR_CASES(D10_AR_LAUNCH)
#undef D10_AR_LAUNCH
    }
    return true;
}

static bool d10_head_tail_ok(const HeadTailArgs& t, int roles, int rows) {
    // the rowdots are those of launch_rowdot_bf16 for rows <= 16 (above, it uses another kernel)
    // (perf/node-speck: in a fused verify round of 17..32 rows launch_rowdot_bf16 keeps that kernel)
    if (t.n_dot < 0 || t.n_dot > 3 || (t.n_dot > 0 && rows > 16 && !speck_fused_rows(rows))) return false;
    for (int r = 0; r < roles; ++r) {
        if (!t.norm_w[r] || !t.u[r] || !d10_aligned16(t.norm_w[r]) || !d10_aligned16(t.u[r])) return false;
    }
    for (int d = 0; d < t.n_dot; ++d) {
        if (!t.dot_w[d] || t.dot_j[d] <= 0 || t.dot_role[d] < 0 || t.dot_role[d] >= roles || !d10_aligned16(t.dot_w[d])) return false;
    }
    if (t.pick && (t.n_dot < 1 || t.dot_j[0] > 128 || t.top_k < 1 || t.top_k > 32 || !t.wts)) return false;
    return true;
}

bool launch_ar_norm(
    AttnResBlocks blocks, int n_blocks, const void* partial, int partial_bf16, const float* query,
    const ArNormArgs& a, int nq, int rows, int C, float eps, cudaStream_t stream) {
    if (!d10_on(kD10Fuse) || rows <= 0 || n_blocks < 0 || n_blocks > 4 || C > 2304 || (C & 7) != 0 || (nq != 1 && nq != 3)) return false;
    if (!query && (n_blocks != 0 || nq != 1)) return false;
    if (!d10_head_tail_ok(a.t, nq, rows)) return false;
    d10_count(kD10Fuse);
    if (rows > 16 && a.t.n_dot > 0) speck_count(kSpeckFuse);
    switch ((n_blocks + 1) * 4 + nq) {
#define D10_HEAD_LAUNCH(N, NQ)                                                                     \
    case (N) * 4 + (NQ):                                                                           \
        ar_head_kernel<N, NQ><<<rows, 1024, 0, stream>>>(blocks, partial, partial_bf16, query, a, rows, C, eps); \
        break;
        D10_AR_CASES(D10_HEAD_LAUNCH)
#undef D10_HEAD_LAUNCH
    }
    return true;
}
#undef D10_AR_CASES

bool launch_loop_ctrl_multi(
    const __nv_bfloat16* bank0, const __nv_bfloat16* bank1, const CtrlMultiArgs& a, int roles,
    int rows, int C, int rank, float eps, cudaStream_t stream) {
    if (!d10_on(kD10Fuse) || roles < 1 || roles > 3 || rows < 2 || (rows > 16 && !speck_fused_rows(rows)) || C > 2304 ||
        (C & 7) != 0 || (rank & 7) != 0 || rank > 64) {
        return false;
    }
    if (a.t.norm_w[0] && !d10_head_tail_ok(a.t, roles, rows)) return false;
    d10_count(kD10Fuse);
    ctrl_msg_concat_kernel<<<dim3(rows, roles), 256, 0, stream>>>(bank0, bank1, a, C, eps);
    const dim3 dg(rank, roles);
    if (rows <= 4) ctrl_down_kernel<4><<<dg, 128, 0, stream>>>(a, rows, C, rank);
    else if (rows <= 8) ctrl_down_kernel<8><<<dg, 128, 0, stream>>>(a, rows, C, rank);
    else if (rows <= 16) ctrl_down_kernel<16><<<dg, 128, 0, stream>>>(a, rows, C, rank);
    else {
        // perf/node-speck: 17..32 rows of a fused verify round. The gate down kernel holds up to 16 rows per block:
        // one launch for each row tile of 16 (the other steps have one block per row or per 8 rows).
        speck_count(kSpeckFuse);
        for (int r0 = 0; r0 < rows; r0 += 16) {
            CtrlMultiArgs b = a;
            for (int r = 0; r < roles; ++r) {
                b.concat[r] = a.concat[r] + static_cast<size_t>(r0) * 2 * C;
                b.zeta[r] = a.zeta[r] + static_cast<size_t>(r0) * rank;
            }
            const int n = (rows - r0 < 16) ? rows - r0 : 16;
            if (n <= 4) ctrl_down_kernel<4><<<dg, 128, 0, stream>>>(b, n, C, rank);
            else if (n <= 8) ctrl_down_kernel<8><<<dg, 128, 0, stream>>>(b, n, C, rank);
            else ctrl_down_kernel<16><<<dg, 128, 0, stream>>>(b, n, C, rank);
        }
    }
    ctrl_up_kernel<<<dim3((C + 63) / 64, (rows + 7) / 8, roles), 64, 0, stream>>>(a, rows, C, rank);
    if (a.t.norm_w[0]) ctrl_tail_kernel<<<rows, 1024, 0, stream>>>(a, roles, C, eps);
    return true;
}

// ---- perf/node-p7a: fused prefill loop controller (section 15) ----
// INK4060_CTRL_PF=0 switches the path off (default on); set_ctrl_pf_override: -1 = environment, 0 = off, 1 = on.
// INK4060_REFERENCE_KERNELS=1 forces the reference launches. ctrl_pf_launches() counts the fused launches.
static std::atomic<int> g_ctrl_pf_override{-1};
static std::atomic<uint64_t> g_ctrl_pf_launches{0};
void set_ctrl_pf_override(int mode) { g_ctrl_pf_override.store(mode); }
uint64_t ctrl_pf_launches() { return g_ctrl_pf_launches.load(); }
static bool ctrl_pf_on() {
    if (reference_kernels_forced()) return false;
    static const bool env_on = [] {
        const char* e = std::getenv("INK4060_CTRL_PF");
        return !(e && e[0]) || std::atoi(e) != 0;
    }();
    const int ov = g_ctrl_pf_override.load(std::memory_order_relaxed);
    return ov < 0 ? env_on : ov != 0;
}
// The kernel needs 100,864 B of dynamic shared memory: one cudaFuncSetAttribute per process.
static bool ctrl_pf_smem_ready() {
    static const bool ok = cudaFuncSetAttribute(ctrl_pf_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kCpfSmemBytes) == cudaSuccess;
    return ok;
}

bool launch_loop_ctrl_prefill(
    const __nv_bfloat16* bank0, const __nv_bfloat16* bank1, const CtrlPfArgs& a, int roles,
    int rows, int C, int rank, float eps, cudaStream_t stream) {
    if (!ctrl_pf_on() || roles < 1 || roles > 3 || rows <= 16 || C != kCpfC || rank != kCpfRank || !attn_fast_arch_ok()) return false;
    if (!bank0 || !bank1 || !d10_aligned16(bank0) || !d10_aligned16(bank1)) return false;
    for (int r = 0; r < roles; ++r) {
        if (!a.query[r] || !a.h[r] || !a.down[r] || !a.forget[r] || !a.gain[r] || !a.norm_w[r] || !a.u[r]) return false;
        if (!d10_aligned16(a.query[r]) || !d10_aligned16(a.h[r]) || !d10_aligned16(a.down[r]) || !d10_aligned16(a.forget[r]) ||
            !d10_aligned16(a.gain[r]) || !d10_aligned16(a.norm_w[r]) || !d10_aligned16(a.u[r]) || !d10_aligned16(a.gated[r]) ||
            !d10_aligned16(a.zeta[r])) {
            return false;
        }
        // the optional outputs are scratch buffers of a single role
        if (roles > 1 && (a.gated[r] || a.zeta[r])) return false;
    }
    if (!ctrl_pf_smem_ready()) return false;
    g_ctrl_pf_launches.fetch_add(1, std::memory_order_relaxed);
    ctrl_pf_kernel<<<dim3(roles, (rows + 15) / 16), 1024, kCpfSmemBytes, stream>>>(bank0, bank1, a, rows, eps);
    return true;
}

static bool d10_try_gate_down_tc(
    const __nv_bfloat16* x_2c, const __nv_bfloat16* down, __nv_bfloat16* zeta, int rows, int rank, int K,
    cudaStream_t stream) {
    if (!d10_on(kD10PfTc) || !d10_aligned16(x_2c) || !d10_aligned16(down) || (K & 31) != 0) return false;
    d10_count(kD10PfTc);
    gemm_bf16_staged_kernel<<<dim3((rank + 63) / 64, (rows + 15) / 16), 128, 0, stream>>>(x_2c, down, zeta, rows, rank, K);
    return true;
}

static bool d10_try_gate_up_tc(
    const float* h, const float* m, const __nv_bfloat16* zeta, const __nv_bfloat16* forget, const __nv_bfloat16* gain,
    float* out, int rows, int C, int rank, cudaStream_t stream) {
    if (!d10_on(kD10PfTc) || (C & 63) != 0 || (rank & 31) != 0 || !d10_aligned16(h) || !d10_aligned16(m) ||
        !d10_aligned16(out) || !d10_aligned16(zeta) || !d10_aligned16(forget) || !d10_aligned16(gain)) {
        return false;
    }
    d10_count(kD10PfTc);
    dim3 grid(C / 64, (rows + 63) / 64);
    loop_gate_up_tc_staged_kernel<<<grid, 128, 0, stream>>>(h, m, zeta, forget, gain, out, rows, C, rank);
    return true;
}

static bool d10_try_topk(
    const float* scores, const float* bias, int32_t* pick, float* wts,
    int rows, int E, int K, float route_scale, cudaStream_t stream) {
    if (!d10_on(kD10Moe) || E > 128 || K > 32) return false;
    d10_count(kD10Moe);
    moe_topk_warp_kernel<<<rows, 32, 0, stream>>>(scores, bias, pick, wts, E, K, route_scale);
    return true;
}

static bool d10_try_plan(
    const int32_t* pick, int32_t* items, int32_t* members, int32_t* item_count,
    int rows, int top_k, int E, int tile, cudaStream_t stream) {
    if (!d10_on(kD10Moe) || E > 256 || tile <= 0) return false;
    d10_count(kD10Moe);
    moe_plan_scan_kernel<<<1, 256, 0, stream>>>(pick, items, members, item_count, rows, top_k, E, tile);
    return true;
}

static bool d10_try_combine(
    const __nv_bfloat16* scratch_w2, const int32_t* pick, const float* wts,
    __nv_bfloat16* out, int rows, int top_k, int N, cudaStream_t stream) {
    if (!d10_on(kD10Moe)) return false;
    d10_count(kD10Moe);
    dim3 grid((N + 255) / 256, rows);
    moe_combine_rank_kernel<<<grid, 256, 0, stream>>>(scratch_w2, pick, wts, out, rows, top_k, N);
    return true;
}

// =============================================================================
// 15. perf/node-speck: fused verify rounds of 17..32 rows (4 streams x 5..8 rows)
// =============================================================================
// Row class. Some launchers of this file select another kernel above 16 rows (the tensor-core kernels of the
// prefill: launch_rowdot_bf16, launch_loop_gate), with other output bits than the kernels of a round of <= 16
// rows. While a VerifyRows32Scope is open on the calling thread, a launch of 17..32 rows keeps the kernels of the
// 16-row class: each row has the bits that the same row has in a launch of 16 rows. The scope has no effect on
// launches of <= 16 rows or of more than kVerifyClassMaxRows rows, and no effect without the scope (prefill).
// INK4060_SPECK=<bit mask> (default: all): bit 1 kSpeckFuse and bit 2 kSpeckDense select fast paths. Bit 0
// kSpeckClass is always on from the environment; only set_speck_override can turn it off (the launch rules of the
// code before this node: other bits above 16 rows; diagnostic and tests). INK4060_REFERENCE_KERNELS=1
// turns the fast-path bits off; it does not turn the row class off (the row class selects the reference kernels
// of the 16-row class). set_speck_override(mask): run-time selection (-1 = environment). speck_launches(bit index)
// counts the launches that took a path of this node (a graph capture counts once).
static std::atomic<int> g_speck_override{-1};
static std::atomic<uint64_t> g_speck_launches[kSpeckNumBits];
static thread_local int t_verify_rows32_depth = 0;
void set_speck_override(int mask) { g_speck_override.store(mask); }
uint64_t speck_launches(int bit_index) {
    return (bit_index >= 0 && bit_index < kSpeckNumBits) ? g_speck_launches[bit_index].load() : 0;
}
bool speck_on(int bit) {
    if (bit != kSpeckClass && reference_kernels_forced()) return false;
    static const int env_mask = [] {
        const char* e = std::getenv("INK4060_SPECK");
        // The environment selects the fast paths only: the row class stays on (0 = reference launches, same bits).
        return ((e && e[0]) ? std::atoi(e) : ((1 << kSpeckNumBits) - 1)) | kSpeckClass;
    }();
    const int ov = g_speck_override.load(std::memory_order_relaxed);
    return (((ov < 0) ? env_mask : ov) & bit) != 0;
}
VerifyRows32Scope::VerifyRows32Scope() { ++t_verify_rows32_depth; }
VerifyRows32Scope::~VerifyRows32Scope() { --t_verify_rows32_depth; }
bool verify_rows32_active() { return t_verify_rows32_depth > 0 && speck_on(kSpeckClass); }
static bool speck_class_rows(int rows) { return rows > 16 && rows <= kVerifyClassMaxRows && verify_rows32_active(); }
static bool speck_fused_rows(int rows) { return speck_class_rows(rows) && speck_on(kSpeckFuse); }
static void speck_count(int bit) {
    int idx = 0;
    while ((1 << idx) != bit) ++idx;
    g_speck_launches[idx].fetch_add(1, std::memory_order_relaxed);
}

}  // namespace ink4060
