#include "format/ik4060_format.hpp"
#include "ink4060_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace ink4060;

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(err__));                                               \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static float h_bf16_to_f32(__nv_bfloat16 b) { return __bfloat162float(b); }
static __nv_bfloat16 h_f32_to_bf16(float f) { return __float2bfloat16_rn(f); }
static float h_bf_round(float f) { return h_bf16_to_f32(h_f32_to_bf16(f)); }

static float h_e2m1(uint32_t n) {
    const uint32_t s = (n & 8u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 1) & 3u, m = n & 1u;
    uint32_t bits = (!e) ? (s | (m ? 0x3f000000u : 0u)) : (s | ((e + 126u) << 23) | (m << 22));
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static float h_e4m3(uint32_t n) {
    const uint32_t s = (n & 128u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 3) & 15u, m = n & 7u;
    if (!e) return (s ? -1.0f : 1.0f) * static_cast<float>(m) * 0.001953125f;
    uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static float h_e8m0(uint32_t n) {
    if (n == 0u) return std::ldexp(1.0f, -127);
    uint32_t bits = n << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

struct Rng {
    uint64_t s = 0x123456789abcdefULL;
    uint32_t next_u32() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<uint32_t>(s);
    }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xffffffu) / 16777216.0f);
    }
};

static int test_and_bench_nvfp4_moe(cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1,
                                    double& out_w13_us, double& out_w2_us) {
    const int E = 16, top_k = 8, M = 1152, K = 2304;
    Rng rng;
    std::vector<__nv_bfloat16> h_x(K);
    for (int i = 0; i < K; ++i) h_x[i] = h_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));

    std::vector<int32_t> h_ids = {0, 2, 4, 6, 8, 10, 12, 15};
    std::vector<float> h_wts = {0.9f, 1.1f, 0.8f, 1.2f, 1.0f, 0.7f, 1.3f, 1.0f};
    std::vector<float> h_amax(E);
    for (int e = 0; e < E; ++e) h_amax[e] = 0.5f + 0.05f * e;
    float h_den = 16.0f;

    // W13: [E, 2*M, K/2] codes, [E, 2*M, K/16] scales
    std::vector<uint8_t> h_w13_c(static_cast<size_t>(E) * 2 * M * (K / 2));
    std::vector<uint8_t> h_w13_s(static_cast<size_t>(E) * 2 * M * (K / 16));
    for (auto& b : h_w13_c) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& b : h_w13_s) b = static_cast<uint8_t>(0x20u + (rng.next_u32() % 0x30u));

    // W2: [E, K, M/2] codes, [E, K, M/16] scales
    std::vector<uint8_t> h_w2_c(static_cast<size_t>(E) * K * (M / 2));
    std::vector<uint8_t> h_w2_s(static_cast<size_t>(E) * K * (M / 16));
    for (auto& b : h_w2_c) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& b : h_w2_s) b = static_cast<uint8_t>(0x20u + (rng.next_u32() % 0x30u));

    // CPU reference check on first 8 outputs of slot 0 for W13+SwiGLU
    std::vector<float> ref_act(top_k * M, 0.0f);
    for (int s = 0; s < top_k; ++s) {
        const int e = h_ids[s];
        const float outer = h_bf_round(h_amax[e]) / h_bf_round(h_den);
        for (int m = 0; m < 8; ++m) {
            auto dot_row = [&](int r) {
                const size_t base = static_cast<size_t>(e) * 2 * M + r;
                float sum = 0.0f;
                for (int g = 0; g < K / 16; ++g) {
                    const float sc = h_e4m3(h_w13_s[base * (K / 16) + g]) * outer;
                    const uint8_t* p = h_w13_c.data() + base * (K / 2) + g * 8;
                    float loc = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        loc += h_e2m1(p[j] & 15u) * h_bf16_to_f32(h_x[g * 16 + 2 * j]);
                        loc += h_e2m1(p[j] >> 4) * h_bf16_to_f32(h_x[g * 16 + 2 * j + 1]);
                    }
                    sum += loc * sc;
                }
                return h_bf_round(sum);
            };
            const float rg = dot_row(2 * m);
            const float ru = dot_row(2 * m + 1);
            const float g = 4.0f * std::tanh(rg / 4.0f);
            const float u = 25.0f * std::tanh(ru / 25.0f);
            const float sig = 1.0f / (1.0f + std::exp(-rg));
            ref_act[s * M + m] = h_bf_round(g * sig * u);
        }
    }

    __nv_bfloat16 *d_x, *d_act, *d_scratch, *d_out;
    int32_t* d_ids;
    float *d_wts, *d_amax, *d_den;
    uint8_t *d_w13_c, *d_w13_s, *d_w2_c, *d_w2_s;
    CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_act, top_k * M * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_scratch, top_k * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ids, top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_amax, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_den, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w13_c, h_w13_c.size()));
    CUDA_CHECK(cudaMalloc(&d_w13_s, h_w13_s.size()));
    CUDA_CHECK(cudaMalloc(&d_w2_c, h_w2_c.size()));
    CUDA_CHECK(cudaMalloc(&d_w2_s, h_w2_s.size()));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), top_k * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_amax, h_amax.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_den, &h_den, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w13_c, h_w13_c.data(), h_w13_c.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w13_s, h_w13_s.data(), h_w13_s.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_c, h_w2_c.data(), h_w2_c.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_s, h_w2_s.data(), h_w2_s.size(), cudaMemcpyHostToDevice));

    launch_moe_nvfp4_w13_swiglu_decode(d_x, d_ids, d_w13_c, d_w13_s, d_amax, d_den, d_act, top_k, M, K, 4.0f, 25.0f, stream);
    launch_moe_nvfp4_w2_combine_decode(d_act, d_ids, d_wts, d_w2_c, d_w2_s, d_amax, d_den, d_scratch, d_out, top_k, K, M, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_act_gpu(top_k * M), h_out_gpu(K);
    CUDA_CHECK(cudaMemcpy(h_act_gpu.data(), d_act, top_k * M * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_gpu.data(), d_out, K * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    float max_err_w13 = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        for (int m = 0; m < 8; ++m) {
            max_err_w13 = std::max(max_err_w13, std::fabs(h_bf16_to_f32(h_act_gpu[s * M + m]) - ref_act[s * M + m]));
        }
    }
    CHECK(max_err_w13 < 0.05f);

    // Check W2+combine on first 8 output rows vs CPU
    float max_err_w2 = 0.0f;
    for (int r = 0; r < 8; ++r) {
        float tot = 0.0f;
        for (int s = 0; s < top_k; ++s) {
            const int e = h_ids[s];
            const float outer = h_bf_round(h_amax[e]) / h_bf_round(h_den);
            const size_t base = static_cast<size_t>(e) * K + r;
            float sum = 0.0f;
            for (int g = 0; g < M / 16; ++g) {
                const float sc = h_e4m3(h_w2_s[base * (M / 16) + g]) * outer;
                const uint8_t* p = h_w2_c.data() + base * (M / 2) + g * 8;
                float loc = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    loc += h_e2m1(p[j] & 15u) * h_bf16_to_f32(h_act_gpu[s * M + g * 16 + 2 * j]);
                    loc += h_e2m1(p[j] >> 4) * h_bf16_to_f32(h_act_gpu[s * M + g * 16 + 2 * j + 1]);
                }
                sum += loc * sc;
            }
            tot += h_wts[s] * h_bf_round(sum);
        }
        max_err_w2 = std::max(max_err_w2, std::fabs(h_bf16_to_f32(h_out_gpu[r]) - h_bf_round(tot)));
    }
    CHECK(max_err_w2 < 0.25f);

    // Verify ascending-expert-id combine invariance: permute router selection order -> MUST produce bit-identical output!
    {
        std::vector<int32_t> h_ids_perm = {15, 0, 12, 2, 10, 4, 8, 6};
        std::vector<float> h_wts_perm = {1.0f, 0.9f, 1.3f, 1.1f, 0.7f, 0.8f, 1.0f, 1.2f};
        __nv_bfloat16 *d_act_p, *d_out_p;
        int32_t* d_ids_p;
        float* d_wts_p;
        CUDA_CHECK(cudaMalloc(&d_act_p, top_k * M * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out_p, K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ids_p, top_k * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_wts_p, top_k * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_ids_p, h_ids_perm.data(), top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts_p, h_wts_perm.data(), top_k * sizeof(float), cudaMemcpyHostToDevice));
        launch_moe_nvfp4_w13_swiglu_decode(d_x, d_ids_p, d_w13_c, d_w13_s, d_amax, d_den, d_act_p, top_k, M, K, 4.0f, 25.0f, stream);
        launch_moe_nvfp4_w2_combine_decode(d_act_p, d_ids_p, d_wts_p, d_w2_c, d_w2_s, d_amax, d_den, d_scratch, d_out_p, top_k, K, M, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_out_p(K);
        CUDA_CHECK(cudaMemcpy(h_out_p.data(), d_out_p, K * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(h_out_p.data(), h_out_gpu.data(), K * sizeof(__nv_bfloat16)) == 0);
        cudaFree(d_act_p); cudaFree(d_out_p); cudaFree(d_ids_p); cudaFree(d_wts_p);
    }

    // Microbenchmark (100 iters)
    const int iters = 100;
    for (int w = 0; w < 10; ++w)
        launch_moe_nvfp4_w13_swiglu_decode(d_x, d_ids, d_w13_c, d_w13_s, d_amax, d_den, d_act, top_k, M, K, 4.0f, 25.0f, stream);
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < iters; ++it)
        launch_moe_nvfp4_w13_swiglu_decode(d_x, d_ids, d_w13_c, d_w13_s, d_amax, d_den, d_act, top_k, M, K, 4.0f, 25.0f, stream);
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms13 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms13, ev0, ev1));

    for (int w = 0; w < 10; ++w)
        launch_moe_nvfp4_w2_combine_decode(d_act, d_ids, d_wts, d_w2_c, d_w2_s, d_amax, d_den, d_scratch, d_out, top_k, K, M, stream);
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < iters; ++it)
        launch_moe_nvfp4_w2_combine_decode(d_act, d_ids, d_wts, d_w2_c, d_w2_s, d_amax, d_den, d_scratch, d_out, top_k, K, M, stream);
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms2 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms2, ev0, ev1));

    out_w13_us = (ms13 * 1000.0) / iters;
    out_w2_us = (ms2 * 1000.0) / iters;
    const double bytes_w13 = top_k * (2.0 * M * (K / 2.0 + K / 16.0));
    const double bytes_w2 = top_k * (1.0 * K * (M / 2.0 + M / 16.0));
    std::printf("[PASS] NVFP4 MoE Top-8 (Loop-Core) | W13+SwiGLU: %6.1f us (%5.1f GB/s, err=%.4f) | W2+Comb: %6.1f us (%5.1f GB/s, err=%.4f)\n",
                out_w13_us, bytes_w13 / (out_w13_us * 1e3), max_err_w13,
                out_w2_us, bytes_w2 / (out_w2_us * 1e3), max_err_w2);

    cudaFree(d_x); cudaFree(d_act); cudaFree(d_scratch); cudaFree(d_out); cudaFree(d_ids); cudaFree(d_wts);
    cudaFree(d_amax); cudaFree(d_den); cudaFree(d_w13_c); cudaFree(d_w13_s); cudaFree(d_w2_c); cudaFree(d_w2_s);
    return 0;
}


static int test_and_bench_nf3_moe(cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1,
                                  double& out_w13_us, double& out_w2_us) {
    const int E = 16, top_k = 8, M = 1152, K = 2304;
    Rng rng;
    std::vector<__nv_bfloat16> h_x(K);
    for (int i = 0; i < K; ++i) h_x[i] = h_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    std::vector<int32_t> h_ids = {1, 3, 5, 7, 9, 11, 13, 14};
    std::vector<float> h_wts = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> h_outer(E, 0.02f);

    const size_t g13 = static_cast<size_t>(E) * 2 * M * (K / 32);
    const size_t g2 = static_cast<size_t>(E) * K * (M / 32);
    std::vector<uint32_t> h_lo13(g13 * 2), h_hi13(g13), h_lo2(g2 * 2), h_hi2(g2);
    std::vector<uint8_t> h_sc13(g13), h_sc2(g2);
    for (auto& v : h_lo13) v = rng.next_u32();
    for (auto& v : h_hi13) v = rng.next_u32();
    for (auto& v : h_sc13) v = static_cast<uint8_t>(0x20u + (rng.next_u32() % 0x30u));
    for (auto& v : h_lo2) v = rng.next_u32();
    for (auto& v : h_hi2) v = rng.next_u32();
    for (auto& v : h_sc2) v = static_cast<uint8_t>(0x20u + (rng.next_u32() % 0x30u));

    __nv_bfloat16 *d_x, *d_act, *d_scratch, *d_out;
    int32_t* d_ids;
    float *d_wts, *d_outer;
    uint32_t *d_lo13, *d_hi13, *d_lo2, *d_hi2;
    uint8_t *d_sc13, *d_sc2;
    CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_act, top_k * M * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_scratch, top_k * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ids, top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_outer, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lo13, h_lo13.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_hi13, h_hi13.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sc13, h_sc13.size()));
    CUDA_CHECK(cudaMalloc(&d_lo2, h_lo2.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_hi2, h_hi2.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sc2, h_sc2.size()));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), top_k * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_outer, h_outer.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lo13, h_lo13.data(), h_lo13.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hi13, h_hi13.data(), h_hi13.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc13, h_sc13.data(), h_sc13.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lo2, h_lo2.data(), h_lo2.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hi2, h_hi2.data(), h_hi2.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc2, h_sc2.data(), h_sc2.size(), cudaMemcpyHostToDevice));

    launch_moe_nf3_w13_swiglu_decode(d_x, d_ids, d_lo13, d_hi13, d_sc13, d_outer, d_act, top_k, M, K, 4.0f, 25.0f, stream);
    launch_moe_nf3_w2_combine_decode(d_act, d_ids, d_wts, d_lo2, d_hi2, d_sc2, d_outer, d_scratch, d_out, top_k, K, M, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_act_gpu(top_k * M), h_out_gpu(K);
    CUDA_CHECK(cudaMemcpy(h_act_gpu.data(), d_act, top_k * M * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_gpu.data(), d_out, K * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // Verify first 8 outputs of slot 0 against CPU NF3 W13 reference
    float max_err = 0.0f;
    const int e0 = h_ids[0];
    const size_t gpr = K / 32;
    for (int m = 0; m < 8; ++m) {
        auto dot_row = [&](int r) {
            const size_t base = static_cast<size_t>(e0) * 2 * M + r;
            float sum = 0.0f;
            for (size_t g = 0; g < gpr; ++g) {
                const float sc = h_e4m3(h_sc13[base * gpr + g]) * h_outer[e0];
                const uint32_t l0 = h_lo13[(base * gpr + g) * 2];
                const uint32_t l1 = h_lo13[(base * gpr + g) * 2 + 1];
                const uint32_t hi = h_hi13[base * gpr + g];
                float loc = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    uint32_t q = ((l0 >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
                    loc += kNf3Levels[q] * h_bf16_to_f32(h_x[g * 32 + i]);
                }
                for (int i = 0; i < 16; ++i) {
                    uint32_t q = ((l1 >> (2 * i)) & 3u) | (((hi >> (16 + i)) & 1u) << 2);
                    loc += kNf3Levels[q] * h_bf16_to_f32(h_x[g * 32 + 16 + i]);
                }
                sum += loc * sc;
            }
            return h_bf_round(sum);
        };
        const float rg = dot_row(2 * m), ru = dot_row(2 * m + 1);
        const float ref = h_bf_round((4.0f * std::tanh(rg / 4.0f)) * (1.0f / (1.0f + std::exp(-rg))) *
                                     (25.0f * std::tanh(ru / 25.0f)));
        max_err = std::max(max_err, std::fabs(h_bf16_to_f32(h_act_gpu[m]) - ref));
    }
    CHECK(max_err < 0.05f);

    // Verify first 8 outputs of NF3 W2 + Combine against CPU reference!
    float max_err_w2 = 0.0f;
    const size_t gpr2 = M / 32;
    for (int r = 0; r < 8; ++r) {
        float tot = 0.0f;
        for (int s = 0; s < top_k; ++s) {
            const int e = h_ids[s];
            const size_t base = static_cast<size_t>(e) * K + r;
            float sum = 0.0f;
            for (size_t g = 0; g < gpr2; ++g) {
                const float sc = h_e4m3(h_sc2[base * gpr2 + g]) * h_outer[e];
                const uint32_t l0 = h_lo2[(base * gpr2 + g) * 2];
                const uint32_t l1 = h_lo2[(base * gpr2 + g) * 2 + 1];
                const uint32_t hi = h_hi2[base * gpr2 + g];
                float loc = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    uint32_t q = ((l0 >> (2 * i)) & 3u) | (((hi >> i) & 1u) << 2);
                    loc += kNf3Levels[q] * h_bf16_to_f32(h_act_gpu[s * M + g * 32 + i]);
                }
                for (int i = 0; i < 16; ++i) {
                    uint32_t q = ((l1 >> (2 * i)) & 3u) | (((hi >> (16 + i)) & 1u) << 2);
                    loc += kNf3Levels[q] * h_bf16_to_f32(h_act_gpu[s * M + g * 32 + 16 + i]);
                }
                sum += loc * sc;
            }
            tot += h_wts[s] * h_bf_round(sum);
        }
        max_err_w2 = std::max(max_err_w2, std::fabs(h_bf16_to_f32(h_out_gpu[r]) - h_bf_round(tot)));
    }
    CHECK(max_err_w2 < 0.25f);

    const int iters = 100;
    for (int w = 0; w < 10; ++w)
        launch_moe_nf3_w13_swiglu_decode(d_x, d_ids, d_lo13, d_hi13, d_sc13, d_outer, d_act, top_k, M, K, 4.0f, 25.0f, stream);
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < iters; ++it)
        launch_moe_nf3_w13_swiglu_decode(d_x, d_ids, d_lo13, d_hi13, d_sc13, d_outer, d_act, top_k, M, K, 4.0f, 25.0f, stream);
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms13 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms13, ev0, ev1));

    for (int w = 0; w < 10; ++w)
        launch_moe_nf3_w2_combine_decode(d_act, d_ids, d_wts, d_lo2, d_hi2, d_sc2, d_outer, d_scratch, d_out, top_k, K, M, stream);
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < iters; ++it)
        launch_moe_nf3_w2_combine_decode(d_act, d_ids, d_wts, d_lo2, d_hi2, d_sc2, d_outer, d_scratch, d_out, top_k, K, M, stream);
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms2 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms2, ev0, ev1));

    out_w13_us = (ms13 * 1000.0) / iters;
    out_w2_us = (ms2 * 1000.0) / iters;
    const double bytes_w13 = top_k * (2.0 * M * (K / 32.0) * 13.0);
    const double bytes_w2 = top_k * (1.0 * K * (M / 32.0) * 13.0);
    std::printf("[PASS] NF3_G32 MoE Top-8 (Outer)   | W13+SwiGLU: %6.1f us (%5.1f GB/s, err=%.4f) | W2+Comb: %6.1f us (%5.1f GB/s, err=%.4f)\n",
                out_w13_us, bytes_w13 / (out_w13_us * 1e3), max_err,
                out_w2_us, bytes_w2 / (out_w2_us * 1e3), max_err_w2);

    cudaFree(d_x); cudaFree(d_act); cudaFree(d_scratch); cudaFree(d_out); cudaFree(d_ids); cudaFree(d_wts);
    cudaFree(d_outer); cudaFree(d_lo13); cudaFree(d_hi13); cudaFree(d_sc13);
    cudaFree(d_lo2); cudaFree(d_hi2); cudaFree(d_sc2);
    return 0;
}


static int test_and_bench_paged_attn_k8v4(cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1,
                                          double& out_attn_4k_us, double& out_attn_16k_us) {
    const int heads = 24, kv_heads = 8, head_dim = 128, num_gvisits = 8, gvisit = 3;
    const int max_seq = 16384;
    const int num_blocks = max_seq / 16;  // 1024 blocks * 212992 B = 208 MiB VRAM (safe alongside Strata!)
    const size_t block_bytes = static_cast<size_t>(num_gvisits) * 16 * 1664;

    uint8_t* d_slab;
    int32_t* d_bt;
    float* d_part_o;
    float2* d_part_ml;
    __nv_bfloat16 *d_q, *d_qs, *d_k, *d_v, *d_sink, *d_gate, *d_out;
    CUDA_CHECK(cudaMalloc(&d_slab, static_cast<size_t>(num_blocks) * block_bytes));
    CUDA_CHECK(cudaMemset(d_slab, 0, static_cast<size_t>(num_blocks) * block_bytes));
    CUDA_CHECK(cudaMalloc(&d_bt, num_blocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_part_o, static_cast<size_t>(heads) * kAttnMaxSplits * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part_ml, static_cast<size_t>(heads) * kAttnMaxSplits * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_q, heads * head_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_qs, heads * head_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_k, kv_heads * head_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_v, kv_heads * head_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sink, heads * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_gate, heads * head_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, heads * head_dim * sizeof(__nv_bfloat16)));

    // Scrambled non-contiguous block table to prove genuine PagedAttention indirection!
    std::vector<int32_t> h_bt(num_blocks);
    for (int i = 0; i < num_blocks; ++i) h_bt[i] = (num_blocks - 1) - i;
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), num_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));

    Rng rng;
    std::vector<__nv_bfloat16> h_q(heads * head_dim), h_qs(heads * head_dim), h_sink(heads), h_gate(heads * head_dim);
    for (auto& v : h_q) v = h_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    for (auto& v : h_qs) v = h_f32_to_bf16(1.0f);
    for (auto& v : h_sink) v = h_f32_to_bf16(-2.0f);
    for (auto& v : h_gate) v = h_f32_to_bf16(0.5f);
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qs, h_qs.data(), h_qs.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice));

    // Prepare non-null rel_tab [heads, 1024] to test relative bias & rel_extent cutoff!
    const int rel_extent = 1024;
    std::vector<__nv_bfloat16> h_rel(static_cast<size_t>(heads) * rel_extent);
    for (auto& v : h_rel) v = h_f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
    __nv_bfloat16* d_rel;
    CUDA_CHECK(cudaMalloc(&d_rel, h_rel.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Write 1025 tokens via kv_write_paged_k8v4 and verify PagedAttention at boundary lengths
    // seq_len in {1, 15, 16, 17, 257, 1025} with rel_tab != nullptr and log_scaling (floor_pos=512 -> tau>1 at 1025)!
    const int max_verify_len = 1025;
    std::vector<std::vector<float>> ref_k(max_verify_len, std::vector<float>(kv_heads * head_dim));
    std::vector<std::vector<float>> ref_v(max_verify_len, std::vector<float>(kv_heads * head_dim));
    for (int p = 0; p < max_verify_len; ++p) {
        std::vector<__nv_bfloat16> hk(kv_heads * head_dim), hv(kv_heads * head_dim);
        for (int i = 0; i < kv_heads * head_dim; ++i) {
            hk[i] = h_f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            hv[i] = h_f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            ref_k[p][i] = h_bf16_to_f32(hk[i]);
            ref_v[p][i] = h_bf16_to_f32(hv[i]);
        }
        // Apply CPU K clip & V RMSNorm
        for (int h = 0; h < kv_heads; ++h) {
            float ks = 0.0f, vs = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                ks += ref_k[p][h * 128 + d] * ref_k[p][h * 128 + d];
                vs += ref_v[p][h * 128 + d] * ref_v[p][h * 128 + d];
            }
            float kf = std::min(22.627417f / (std::sqrt(ks) + 1e-6f), 1.0f);
            float vr = 1.0f / std::sqrt(vs / 128.0f + 1e-6f);
            for (int d = 0; d < head_dim; ++d) {
                ref_k[p][h * 128 + d] *= kf;
                ref_v[p][h * 128 + d] *= vr;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_k, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
        launch_kv_write_paged_k8v4(d_k, d_v, d_slab, d_bt, p, gvisit, num_gvisits, kv_heads, head_dim, 22.627417f, 1e-6f, stream);
    }

    const float test_floor = 512.0f;
    const float test_alpha = 0.1f;
    const int verify_lens[] = {1, 15, 16, 17, 257, 1025};
    float max_diff = 0.0f;
    std::vector<__nv_bfloat16> h_out(heads * head_dim);
    for (int vlen : verify_lens) {
        launch_paged_attn_k8v4_decode(d_q, d_qs, d_rel, d_sink, d_gate, d_slab, d_bt, d_part_o, d_part_ml, d_out,
                                      vlen, gvisit, num_gvisits, heads, kv_heads, head_dim, rel_extent,
                                      22.627417f, test_floor, test_alpha, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));

        const float tau = 1.0f + test_alpha * std::log(std::max(static_cast<float>(vlen) / test_floor, 1.0f));
        // Check heads 0, 1, 2 (full GQA-3 group) and head 23 (last head)
        const int check_heads[] = {0, 1, 2, 23};
        for (int h : check_heads) {
            const int kvh = h / 3;
            std::vector<float> qh(128);
            float qss = 0.0f;
            for (int d = 0; d < 128; ++d) {
                qh[d] = h_bf16_to_f32(h_q[h * 128 + d]) * h_bf16_to_f32(h_qs[h * 128 + d]);
                qss += qh[d] * qh[d];
            }
            const float qf = std::min(22.627417f / (std::sqrt(qss) + 1e-6f), 1.0f);
            for (int d = 0; d < 128; ++d) qh[d] = h_bf_round(h_bf_round(qh[d] * qf) * tau) / std::sqrt(128.0f);

            std::vector<float> scores(vlen);
            float mx = h_bf16_to_f32(h_sink[h]);
            for (int p = 0; p < vlen; ++p) {
                float sc = 0.0f;
                for (int d = 0; d < 128; ++d) sc += qh[d] * ref_k[p][kvh * 128 + d];
                const int dist = (vlen - 1) - p;
                if (dist < rel_extent) sc += h_bf16_to_f32(h_rel[static_cast<size_t>(h) * rel_extent + dist]);
                scores[p] = sc;
                mx = std::max(mx, sc);
            }
            float denom = std::exp(h_bf16_to_f32(h_sink[h]) - mx);
            for (int p = 0; p < vlen; ++p) denom += std::exp(scores[p] - mx);
            for (int d = 0; d < 128; ++d) {
                float acc = 0.0f;
                for (int p = 0; p < vlen; ++p) acc += std::exp(scores[p] - mx) * ref_v[p][kvh * 128 + d];
                float y = (acc / denom) * (1.0f / (1.0f + std::exp(-h_bf16_to_f32(h_gate[h * 128 + d]))));
                max_diff = std::max(max_diff, std::fabs(h_bf16_to_f32(h_out[h * 128 + d]) - y));
            }
        }
    }
    CHECK(max_diff < 0.15f);

    // Benchmark 4K and 16K paged global attention (with rel_tab active!)
    auto bench_len = [&](int len) {
        for (int w = 0; w < 5; ++w)
            launch_paged_attn_k8v4_decode(d_q, d_qs, d_rel, d_sink, d_gate, d_slab, d_bt, d_part_o, d_part_ml, d_out,
                                          len, gvisit, num_gvisits, heads, kv_heads, head_dim, rel_extent,
                                          22.627417f, 8192.0f, 0.1f, stream);
        cudaEventRecord(ev0, stream);
        for (int it = 0; it < 50; ++it)
            launch_paged_attn_k8v4_decode(d_q, d_qs, d_rel, d_sink, d_gate, d_slab, d_bt, d_part_o, d_part_ml, d_out,
                                          len, gvisit, num_gvisits, heads, kv_heads, head_dim, rel_extent,
                                          22.627417f, 8192.0f, 0.1f, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        return (ms * 1000.0) / 50.0;
    };
    out_attn_4k_us = bench_len(4096);
    out_attn_16k_us = bench_len(16384);
    std::printf("[PASS] Paged k8v4 GQA-24/8 Attn    | 4K: %6.1f us (%5.1f GB/s) | 16K: %6.1f us (%5.1f GB/s) | rel+log+splitk err=%.4f\n",
                out_attn_4k_us, (4096.0 * 1664.0) / (out_attn_4k_us * 1e3),
                out_attn_16k_us, (16384.0 * 1664.0) / (out_attn_16k_us * 1e3), max_diff);

    cudaFree(d_rel);
    cudaFree(d_slab); cudaFree(d_bt); cudaFree(d_part_o); cudaFree(d_part_ml); cudaFree(d_q); cudaFree(d_qs); cudaFree(d_k);
    cudaFree(d_v); cudaFree(d_sink); cudaFree(d_gate); cudaFree(d_out);
    return 0;
}


static int test_and_bench_q6_q8_dense(cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1, double& out_qkv_us) {
    // Include non-multiple-of-16 tail test (N_tail = 3075) to verify sub-warp mask safety!
    const int N = 3072, N_tail = 3075, K = 2304;
    Rng rng;
    std::vector<__nv_bfloat16> h_x(K);
    for (auto& v : h_x) v = h_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    std::vector<uint8_t> h_lo4(static_cast<size_t>(N_tail) * (K / 2)), h_hi2(static_cast<size_t>(N_tail) * (K / 4));
    std::vector<__half> h_sc(static_cast<size_t>(N_tail) * (K / 32));
    for (auto& v : h_lo4) v = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& v : h_hi2) v = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& v : h_sc) v = __float2half_rn(0.01f);

    __nv_bfloat16 *d_x, *d_out;
    float* d_out_f32;
    uint8_t *d_lo4, *d_hi2;
    __half* d_sc;
    CUDA_CHECK(cudaMalloc(&d_x, K * 2));
    CUDA_CHECK(cudaMalloc(&d_out, N_tail * 2));
    CUDA_CHECK(cudaMalloc(&d_out_f32, N_tail * 4));
    CUDA_CHECK(cudaMalloc(&d_lo4, h_lo4.size()));
    CUDA_CHECK(cudaMalloc(&d_hi2, h_hi2.size()));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lo4, h_lo4.data(), h_lo4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hi2, h_hi2.data(), h_hi2.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 2, cudaMemcpyHostToDevice));

    launch_gemv_q6_g32(d_x, d_lo4, d_hi2, d_sc, d_out, d_out_f32, N_tail, K, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_out(N_tail);
    std::vector<float> h_out_f32(N_tail);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N_tail * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_f32.data(), d_out_f32, N_tail * 4, cudaMemcpyDeviceToHost));

    // Verify first 8 rows AND last 4 tail rows (including non-multiple-of-16 boundary!) vs CPU
    float max_err = 0.0f;
    const int check_rows[] = {0, 1, 2, 7, 15, 3071, 3072, 3073, 3074};
    for (int r : check_rows) {
        float sum = 0.0f;
        for (int g = 0; g < K / 32; ++g) {
            float sc = __half2float(h_sc[r * (K / 32) + g]);
            float loc = 0.0f;
            for (int i = 0; i < 32; ++i) {
                uint8_t b4 = h_lo4[r * (K / 2) + g * 16 + (i / 2)];
                uint8_t lo = (i & 1) ? (b4 >> 4) : (b4 & 0xfu);
                uint8_t b2 = h_hi2[r * (K / 4) + g * 8 + (i / 4)];
                uint8_t hi = (b2 >> (2 * (i & 3))) & 3u;
                int q = static_cast<int>(lo | (hi << 4)) - 32;
                loc += static_cast<float>(q) * h_bf16_to_f32(h_x[g * 32 + i]);
            }
            sum += loc * sc;
        }
        max_err = std::max(max_err, std::fabs(h_bf16_to_f32(h_out[r]) - h_bf_round(sum)));
        max_err = std::max(max_err, std::fabs(h_out_f32[r] - sum));
    }
    CHECK(max_err < 0.05f);

    for (int w = 0; w < 10; ++w) launch_gemv_q6_g32(d_x, d_lo4, d_hi2, d_sc, d_out, nullptr, N, K, stream);
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < 200; ++it) launch_gemv_q6_g32(d_x, d_lo4, d_hi2, d_sc, d_out, nullptr, N, K, stream);
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    out_qkv_us = (ms * 1000.0) / 200.0;
    const double bytes = static_cast<double>(N) * K * 0.8125;
    std::printf("[PASS] Q6_G32 Dense GEMV (3072x2304)| %6.1f us (%5.1f GB/s, err=%.4f, tail+fp32 OK)\n",
                out_qkv_us, bytes / (out_qkv_us * 1e3), max_err);

    // Also test & benchmark Q8_G32 GEMV (used by DSpark drafter & 12g profile)!
    std::vector<int8_t> h_q8(static_cast<size_t>(N_tail) * K);
    for (auto& v : h_q8) v = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 255) - 127);
    int8_t* d_q8;
    CUDA_CHECK(cudaMalloc(&d_q8, h_q8.size()));
    CUDA_CHECK(cudaMemcpy(d_q8, h_q8.data(), h_q8.size(), cudaMemcpyHostToDevice));
    launch_gemv_q8_g32(d_x, d_q8, d_sc, d_out, d_out_f32, N_tail, K, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N_tail * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_f32.data(), d_out_f32, N_tail * 4, cudaMemcpyDeviceToHost));
    float max_err_q8 = 0.0f;
    for (int r : check_rows) {
        float sum = 0.0f;
        for (int g = 0; g < K / 32; ++g) {
            float sc = __half2float(h_sc[r * (K / 32) + g]);
            float loc = 0.0f;
            for (int i = 0; i < 32; ++i) loc += static_cast<float>(h_q8[r * K + g * 32 + i]) * h_bf16_to_f32(h_x[g * 32 + i]);
            sum += loc * sc;
        }
        max_err_q8 = std::max(max_err_q8, std::fabs(h_bf16_to_f32(h_out[r]) - h_bf_round(sum)));
        max_err_q8 = std::max(max_err_q8, std::fabs(h_out_f32[r] - sum));
    }
    CHECK(max_err_q8 < 0.05f);
    for (int w = 0; w < 10; ++w) launch_gemv_q8_g32(d_x, d_q8, d_sc, d_out, nullptr, N, K, stream);
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < 200; ++it) launch_gemv_q8_g32(d_x, d_q8, d_sc, d_out, nullptr, N, K, stream);
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms8 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms8, ev0, ev1));
    const double q8_us = (ms8 * 1000.0) / 200.0;
    const double bytes8 = static_cast<double>(N) * K * 1.0625;
    std::printf("[PASS] Q8_G32 Dense GEMV (3072x2304)| %6.1f us (%5.1f GB/s, err=%.4f, tail+fp32 OK)\n",
                q8_us, bytes8 / (q8_us * 1e3), max_err_q8);

    cudaFree(d_q8); cudaFree(d_x); cudaFree(d_out); cudaFree(d_out_f32); cudaFree(d_lo4); cudaFree(d_hi2); cudaFree(d_sc);
    return 0;
}


static int test_sconv(cudaStream_t stream) {
    // 1. Static ShortConv (C = 2304)
    {
        const int C = 2304;
        Rng rng;
        std::vector<__nv_bfloat16> h_x(C), h_w(C * 4), h_out(C);
        std::vector<float> h_st(3 * C);
        for (auto& v : h_x) v = h_f32_to_bf16(rng.next_f32());
        for (auto& v : h_w) v = h_f32_to_bf16(rng.next_f32());
        for (auto& v : h_st) v = rng.next_f32();

        __nv_bfloat16 *d_x, *d_w, *d_out;
        float* d_st;
        CUDA_CHECK(cudaMalloc(&d_x, C * 2));
        CUDA_CHECK(cudaMalloc(&d_w, C * 4 * 2));
        CUDA_CHECK(cudaMalloc(&d_out, C * 2));
        CUDA_CHECK(cudaMalloc(&d_st, 3 * C * 4));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), C * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), C * 4 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_st, h_st.data(), 3 * C * 4, cudaMemcpyHostToDevice));

        launch_sconv_decode_step(d_x, d_st, d_w, nullptr, d_out, 1, C, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_st_after(3 * C);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, C * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_st_after.data(), d_st, 3 * C * 4, cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (int c = 0; c < C; ++c) {
            float xv = h_bf16_to_f32(h_x[c]);
            float y = (h_bf16_to_f32(h_w[c * 4 + 0]) * h_st[c] +
                       h_bf16_to_f32(h_w[c * 4 + 1]) * h_st[C + c] +
                       h_bf16_to_f32(h_w[c * 4 + 2]) * h_st[2 * C + c] +
                       h_bf16_to_f32(h_w[c * 4 + 3]) * xv + xv) / 2.2360679774997896f;
            max_err = std::max(max_err, std::fabs(h_bf16_to_f32(h_out[c]) - h_bf_round(y)));
            CHECK(h_st_after[c] == h_st[C + c]);
            CHECK(h_st_after[C + c] == h_st[2 * C + c]);
            CHECK(h_st_after[2 * C + c] == xv);
        }
        CHECK(max_err < 1e-3f);
        std::printf("[PASS] ShortConv 4-tap Static      | max_err=%.6f, state shift bit-exact!\n", max_err);
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_out); cudaFree(d_st);
    }

    // 2. Dynamic Global ShortConv (heads = 8, C = 1024, static_w [4, C] + dyn_taps [8, 4])
    {
        const int heads = 8, C = 1024;
        Rng rng;
        std::vector<__nv_bfloat16> h_x(C), h_w(4 * C), h_out(C);
        std::vector<float> h_st(3 * C), h_dyn(heads * 4);
        for (auto& v : h_x) v = h_f32_to_bf16(rng.next_f32());
        for (auto& v : h_w) v = h_f32_to_bf16(rng.next_f32());
        for (auto& v : h_st) v = rng.next_f32();
        for (auto& v : h_dyn) v = rng.next_f32(-0.5f, 0.5f);

        __nv_bfloat16 *d_x, *d_w, *d_out;
        float *d_st, *d_dyn;
        CUDA_CHECK(cudaMalloc(&d_x, C * 2));
        CUDA_CHECK(cudaMalloc(&d_w, 4 * C * 2));
        CUDA_CHECK(cudaMalloc(&d_out, C * 2));
        CUDA_CHECK(cudaMalloc(&d_st, 3 * C * 4));
        CUDA_CHECK(cudaMalloc(&d_dyn, heads * 4 * 4));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), C * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), 4 * C * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_st, h_st.data(), 3 * C * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dyn, h_dyn.data(), heads * 4 * 4, cudaMemcpyHostToDevice));

        launch_sconv_decode_step(d_x, d_st, d_w, d_dyn, d_out, heads, C, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> h_st_after(3 * C);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, C * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_st_after.data(), d_st, 3 * C * 4, cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (int c = 0; c < C; ++c) {
            const int hd = c / (C / heads);
            const float xv = h_bf16_to_f32(h_x[c]);
            const float* d = h_dyn.data() + hd * 4;
            float y = ((h_bf16_to_f32(h_w[c]) + d[0]) * xv +
                       (h_bf16_to_f32(h_w[C + c]) + d[1]) * h_st[2 * C + c] +
                       (h_bf16_to_f32(h_w[2 * C + c]) + d[2]) * h_st[C + c] +
                       (h_bf16_to_f32(h_w[3 * C + c]) + d[3]) * h_st[c] + xv) / 3.0f;
            max_err = std::max(max_err, std::fabs(h_bf16_to_f32(h_out[c]) - h_bf_round(y)));
            CHECK(h_st_after[c] == h_st[C + c]);
            CHECK(h_st_after[C + c] == h_st[2 * C + c]);
            CHECK(h_st_after[2 * C + c] == xv);
        }
        CHECK(max_err < 1e-2f);
        std::printf("[PASS] ShortConv 4-tap Dynamic     | max_err=%.6f, state shift bit-exact!\n", max_err);
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_out); cudaFree(d_st); cudaFree(d_dyn);
    }
    return 0;
}



static int test_mxfp8_moe_and_q8_dequant(cudaStream_t stream) {
    // 1. Native MXFP8 MoE decode + prefill (TC) against exact CPU FP32 reference
    const int E = 4, top_k = 2, rows = 17, M = 128, K = 256;
    Rng rng;
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(rows) * K);
    for (auto& v : h_x) v = h_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));

    std::vector<int32_t> h_pick(static_cast<size_t>(rows) * top_k);
    std::vector<float> h_wts(static_cast<size_t>(rows) * top_k);
    for (int r = 0; r < rows; ++r) {
        h_pick[r * top_k + 0] = r % E;
        h_pick[r * top_k + 1] = (r + 1) % E;
        h_wts[r * top_k + 0] = 0.6f;
        h_wts[r * top_k + 1] = 0.4f;
    }

    auto make_e4m3_byte = [&]() -> uint8_t {
        uint8_t b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        if ((b & 0x7fu) == 0x7fu) b = 0x7eu;  // avoid E4M3 NaN
        return b;
    };
    std::vector<uint8_t> h_c13(static_cast<size_t>(E) * 2 * M * K);
    std::vector<uint8_t> h_s13(static_cast<size_t>(E) * 2 * M * (K / 32));
    std::vector<uint8_t> h_c2(static_cast<size_t>(E) * K * M);
    std::vector<uint8_t> h_s2(static_cast<size_t>(E) * K * (M / 32));
    for (auto& b : h_c13) b = make_e4m3_byte();
    for (auto& b : h_s13) b = static_cast<uint8_t>(120u + (rng.next_u32() % 8u));  // 2^-7 .. 2^0
    for (auto& b : h_c2) b = make_e4m3_byte();
    for (auto& b : h_s2) b = static_cast<uint8_t>(120u + (rng.next_u32() % 8u));

    __nv_bfloat16 *d_x, *d_act_dec, *d_w2_dec, *d_out_dec, *d_act_pre, *d_w2_pre, *d_out_pre;
    int32_t *d_pick, *d_items, *d_members, *d_icnt;
    float* d_wts;
    uint8_t *d_c13, *d_s13, *d_c2, *d_s2;
    const int max_items = rows * top_k + E;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_act_dec, top_k * M * 2));
    CUDA_CHECK(cudaMalloc(&d_w2_dec, top_k * K * 2));
    CUDA_CHECK(cudaMalloc(&d_out_dec, K * 2));
    CUDA_CHECK(cudaMalloc(&d_act_pre, static_cast<size_t>(rows) * top_k * M * 2));
    CUDA_CHECK(cudaMalloc(&d_w2_pre, static_cast<size_t>(rows) * top_k * K * 2));
    CUDA_CHECK(cudaMalloc(&d_out_pre, static_cast<size_t>(rows) * K * 2));
    CUDA_CHECK(cudaMalloc(&d_pick, h_pick.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_items, static_cast<size_t>(max_items) * 3 * 4));
    CUDA_CHECK(cudaMalloc(&d_members, static_cast<size_t>(rows) * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_icnt, 4));
    CUDA_CHECK(cudaMalloc(&d_c13, h_c13.size()));
    CUDA_CHECK(cudaMalloc(&d_s13, h_s13.size()));
    CUDA_CHECK(cudaMalloc(&d_c2, h_c2.size()));
    CUDA_CHECK(cudaMalloc(&d_s2, h_s2.size()));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pick, h_pick.data(), h_pick.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c13, h_c13.data(), h_c13.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s13, h_s13.data(), h_s13.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c2, h_c2.data(), h_c2.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2, h_s2.data(), h_s2.size(), cudaMemcpyHostToDevice));

    // Decode row 0
    launch_moe_mxfp8_w13_swiglu_decode(d_x, d_pick, d_c13, d_s13, d_act_dec, top_k, M, K, 4.0f, 25.0f, stream);
    launch_moe_mxfp8_w2_combine_decode(d_act_dec, d_pick, d_wts, d_c2, d_s2, d_w2_dec, d_out_dec, top_k, K, M, stream);
    // Prefill all 17 rows via Tensor Core grouped MXFP8
    launch_moe_plan(d_pick, d_items, d_members, d_icnt, rows, top_k, E, 64, stream);
    launch_moe_mxfp8_w13_swiglu_prefill(d_x, d_items, d_icnt, d_members, d_c13, d_s13, d_act_pre, max_items, top_k, M, K, 4.0f, 25.0f, stream);
    launch_moe_mxfp8_w2_prefill(d_act_pre, d_items, d_icnt, d_members, d_c2, d_s2, d_w2_pre, max_items, K, M, stream);
    launch_moe_combine_batch(d_w2_pre, d_pick, d_wts, d_out_pre, rows, top_k, K, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_out_dec(K), h_out_pre(static_cast<size_t>(rows) * K);
    CUDA_CHECK(cudaMemcpy(h_out_dec.data(), d_out_dec, K * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_pre.data(), d_out_pre, h_out_pre.size() * 2, cudaMemcpyDeviceToHost));

    // CPU FP32 reference for rows 0 and 16
    float max_dec_err = 0.0f, max_pre_err = 0.0f;
    for (int r : {0, 16}) {
        std::vector<float> act(top_k * M, 0.0f);
        for (int s = 0; s < top_k; ++s) {
            const int e = h_pick[r * top_k + s];
            for (int m = 0; m < M; ++m) {
                auto dot13 = [&](int row_off) {
                    const size_t gr = static_cast<size_t>(e) * 2 * M + row_off;
                    float sum = 0.0f;
                    for (int g = 0; g < K / 32; ++g) {
                        const float sc = h_e8m0(h_s13[gr * (K / 32) + g]);
                        float loc = 0.0f;
                        for (int j = 0; j < 32; ++j)
                            loc += h_e4m3(h_c13[gr * K + g * 32 + j]) * h_bf16_to_f32(h_x[r * K + g * 32 + j]);
                        sum += loc * sc;
                    }
                    return h_bf_round(sum);
                };
                const float rg = dot13(2 * m), ru = dot13(2 * m + 1);
                act[s * M + m] = h_bf_round((4.0f * std::tanh(rg / 4.0f)) * (1.0f / (1.0f + std::exp(-rg))) * (25.0f * std::tanh(ru / 25.0f)));
            }
        }
        for (int c = 0; c < K; ++c) {
            float tot = 0.0f;
            for (int s = 0; s < top_k; ++s) {
                const int e = h_pick[r * top_k + s];
                const size_t gr = static_cast<size_t>(e) * K + c;
                float sum = 0.0f;
                for (int g = 0; g < M / 32; ++g) {
                    const float sc = h_e8m0(h_s2[gr * (M / 32) + g]);
                    float loc = 0.0f;
                    for (int j = 0; j < 32; ++j)
                        loc += h_e4m3(h_c2[gr * M + g * 32 + j]) * act[s * M + g * 32 + j];
                    sum += loc * sc;
                }
                tot += h_wts[r * top_k + s] * h_bf_round(sum);
            }
            const float ref = h_bf_round(tot);
            max_pre_err = std::max(max_pre_err, std::fabs(h_bf16_to_f32(h_out_pre[r * K + c]) - ref));
            if (r == 0) max_dec_err = std::max(max_dec_err, std::fabs(h_bf16_to_f32(h_out_dec[c]) - ref));
        }
    }
    CHECK(max_dec_err < 0.05f);
    CHECK(max_pre_err < 0.15f);
    std::printf("[PASS] MXFP8 MoE Decode + TC Prefill | decode_err=%.4f | prefill_err=%.4f\n", max_dec_err, max_pre_err);

    cudaFree(d_x); cudaFree(d_act_dec); cudaFree(d_w2_dec); cudaFree(d_out_dec);
    cudaFree(d_act_pre); cudaFree(d_w2_pre); cudaFree(d_out_pre);
    cudaFree(d_pick); cudaFree(d_wts); cudaFree(d_items); cudaFree(d_members); cudaFree(d_icnt);
    cudaFree(d_c13); cudaFree(d_s13); cudaFree(d_c2); cudaFree(d_s2);

    // 2. DSpark Q8_G32 row dequantizer (fixes sq15-lossless / 12g unembed folding!)
    const int V = 64, DK = 128;
    std::vector<int8_t> h_q8c(V * DK);
    std::vector<__half> h_q8s(V * (DK / 32));
    for (auto& c : h_q8c) c = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 255) - 127);
    for (auto& s : h_q8s) s = __float2half_rn(0.015f + 0.005f * (rng.next_u32() & 7u));
    int8_t* d_q8c;
    __half* d_q8s;
    __nv_bfloat16* d_q8out;
    CUDA_CHECK(cudaMalloc(&d_q8c, h_q8c.size()));
    CUDA_CHECK(cudaMalloc(&d_q8s, h_q8s.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_q8out, 32 * DK * 2));
    CUDA_CHECK(cudaMemcpy(d_q8c, h_q8c.data(), h_q8c.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q8s, h_q8s.data(), h_q8s.size() * 2, cudaMemcpyHostToDevice));
    launch_dspark_dequant_q8_rows(d_q8c, d_q8s, d_q8out, 17, 32, DK, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_q8out(32 * DK);
    CUDA_CHECK(cudaMemcpy(h_q8out.data(), d_q8out, h_q8out.size() * 2, cudaMemcpyDeviceToHost));
    float max_dq8 = 0.0f;
    for (int r = 0; r < 32; ++r) {
        for (int k = 0; k < DK; ++k) {
            const float ref = h_bf_round(static_cast<float>(h_q8c[(17 + r) * DK + k]) * __half2float(h_q8s[(17 + r) * (DK / 32) + (k / 32)]));
            max_dq8 = std::max(max_dq8, std::fabs(h_bf16_to_f32(h_q8out[r * DK + k]) - ref));
        }
    }
    CHECK(max_dq8 == 0.0f);
    std::printf("[PASS] DSpark Q8_G32 Unembed Dequant | max_err=%.6f (bit-exact)\n", max_dq8);
    cudaFree(d_q8c); cudaFree(d_q8s); cudaFree(d_q8out);
    return 0;
}

static int test_k4v4_and_tc_prefill_tiered(cudaStream_t stream) {
    // Verify BOTH k8v4 and k4v4 across a Two-Tier VRAM (8 blks) + cudaHostAllocMapped Host RAM (8 blks) slab,
    // checking TC FlashAttention-2 prefill (rows=129, pos0=0 -> then rows=17, pos0=129) + decode_meta vs CPU FP32!
    const int heads = 24, kv_heads = 8, head_dim = 128, num_gvisits = 8, gvisit = 2;
    const int vram_blocks = 8, host_blocks = 8, total_blocks = vram_blocks + host_blocks;
    const int total_toks = 146;  // 129 + 17 = 146 -> spans Tier-0 VRAM (0..127) AND Tier-1 Host RAM (128..145)!
    const int rel_extent = 1024;
    Rng rng;

    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(total_toks) * heads * head_dim);
    std::vector<__nv_bfloat16> h_k(static_cast<size_t>(total_toks) * kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_v(static_cast<size_t>(total_toks) * kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_qs(heads * head_dim), h_sink(static_cast<size_t>(total_toks) * heads);
    std::vector<__nv_bfloat16> h_gate(static_cast<size_t>(total_toks) * heads * head_dim);
    for (auto& v : h_q) v = h_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    for (auto& v : h_k) v = h_f32_to_bf16(rng.next_f32(-0.8f, 0.8f));
    for (auto& v : h_v) v = h_f32_to_bf16(rng.next_f32(-0.8f, 0.8f));
    for (auto& v : h_qs) v = h_f32_to_bf16(1.0f);
    for (auto& v : h_sink) v = h_f32_to_bf16(-1.5f);
    for (auto& v : h_gate) v = h_f32_to_bf16(0.5f);

    // Precompute clipped K & RMSNorm'd V on CPU for reference attention
    std::vector<float> ref_k(h_k.size()), ref_v(h_v.size());
    for (int p = 0; p < total_toks; ++p) {
        for (int h = 0; h < kv_heads; ++h) {
            float ks = 0.0f, vs = 0.0f;
            for (int d = 0; d < 128; ++d) {
                const float kv = h_bf16_to_f32(h_k[(p * kv_heads + h) * 128 + d]);
                const float vv = h_bf16_to_f32(h_v[(p * kv_heads + h) * 128 + d]);
                ks += kv * kv; vs += vv * vv;
            }
            const float kf = std::min(22.627417f / (std::sqrt(ks) + 1e-6f), 1.0f);
            const float vr = 1.0f / std::sqrt(vs / 128.0f + 1e-6f);
            for (int d = 0; d < 128; ++d) {
                ref_k[(p * kv_heads + h) * 128 + d] = h_bf16_to_f32(h_k[(p * kv_heads + h) * 128 + d]) * kf;
                ref_v[(p * kv_heads + h) * 128 + d] = h_bf16_to_f32(h_v[(p * kv_heads + h) * 128 + d]) * vr;
            }
        }
    }

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_qs, *d_sink, *d_gate, *d_out_pre, *d_out_dec;
    int32_t* d_bt;
    DecodeStepMeta* d_meta;
    float* d_part_o;
    float2* d_part_ml;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_qs, h_qs.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_sink, h_sink.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_gate, h_gate.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_pre, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_dec, heads * head_dim * 2));
    CUDA_CHECK(cudaMalloc(&d_bt, total_blocks * 4));
    CUDA_CHECK(cudaMalloc(&d_meta, sizeof(DecodeStepMeta)));
    CUDA_CHECK(cudaMalloc(&d_part_o, static_cast<size_t>(heads) * kAttnMaxSplits * 128 * 4));
    CUDA_CHECK(cudaMalloc(&d_part_ml, static_cast<size_t>(heads) * kAttnMaxSplits * sizeof(float2)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qs, h_qs.data(), h_qs.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice));

    // Scrambled Two-Tier block table: blocks 0..7 in Tier-0 VRAM, blocks 8..15 in Tier-1 cudaHostAllocMapped!
    std::vector<int32_t> h_bt(total_blocks);
    for (int i = 0; i < vram_blocks; ++i) h_bt[i] = (vram_blocks - 1) - i;
    for (int i = 0; i < host_blocks; ++i) h_bt[vram_blocks + i] = vram_blocks + (host_blocks - 1) - i;
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), total_blocks * 4, cudaMemcpyHostToDevice));

    for (int kv_is_k4v4 : {0, 1}) {
        const size_t tok_bytes = static_cast<size_t>(kv_heads) * (kv_is_k4v4 ? 144 : 208);
        const size_t blk_bytes = static_cast<size_t>(num_gvisits) * 16 * tok_bytes;
        uint8_t* d_vram_slab = nullptr;
        uint8_t* h_host_slab = nullptr;
        uint8_t* d_host_slab = nullptr;
        CUDA_CHECK(cudaMalloc(&d_vram_slab, static_cast<size_t>(vram_blocks) * blk_bytes));
        CUDA_CHECK(cudaMemset(d_vram_slab, 0, static_cast<size_t>(vram_blocks) * blk_bytes));
        CUDA_CHECK(cudaHostAlloc(&h_host_slab, static_cast<size_t>(host_blocks) * blk_bytes, cudaHostAllocMapped));
        std::memset(h_host_slab, 0, static_cast<size_t>(host_blocks) * blk_bytes);
        CUDA_CHECK(cudaHostGetDevicePointer(&d_host_slab, h_host_slab, 0));

        // Chunk 1: pos0=0, rows=129 (spills token 128 into Tier-1 Host RAM!)
        launch_kv_write_paged_k8v4_prefill(d_k, d_v, d_vram_slab, d_bt, 0, 129, gvisit, num_gvisits, kv_heads, 22.627417f, 1e-6f, stream, d_host_slab, vram_blocks, kv_is_k4v4);
        launch_attn_k8v4_prefill(d_q, d_qs, nullptr, d_sink, d_gate, d_vram_slab, d_bt, nullptr, d_out_pre,
                                 0, 129, 1, gvisit, num_gvisits, 1024, heads, kv_heads, rel_extent,
                                 22.627417f, 8192.0f, 0.1f, stream, d_host_slab, vram_blocks, kv_is_k4v4);
        // Chunk 2: pos0=129, rows=17 (attends across Tier-0 VRAM 0..127 AND Tier-1 Host 128..145!)
        const size_t q_off = 129ULL * heads * head_dim;
        const size_t kv_off = 129ULL * kv_heads * head_dim;
        const size_t s_off = 129ULL * heads;
        launch_kv_write_paged_k8v4_prefill(d_k + kv_off, d_v + kv_off, d_vram_slab, d_bt, 129, 17, gvisit, num_gvisits, kv_heads, 22.627417f, 1e-6f, stream, d_host_slab, vram_blocks, kv_is_k4v4);
        launch_attn_k8v4_prefill(d_q + q_off, d_qs, nullptr, d_sink + s_off, d_gate + q_off, d_vram_slab, d_bt, nullptr, d_out_pre + q_off,
                                 129, 17, 1, gvisit, num_gvisits, 1024, heads, kv_heads, rel_extent,
                                 22.627417f, 8192.0f, 0.1f, stream, d_host_slab, vram_blocks, kv_is_k4v4);

        // Also run decode_meta at pos=145 (last token) across both tiers
        DecodeStepMeta hm{145, 146};
        CUDA_CHECK(cudaMemcpyAsync(d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, stream));
        const size_t last_q = 145ULL * heads * head_dim;
        launch_paged_attn_k8v4_decode_meta(d_q + last_q, d_qs, nullptr, d_sink + 145ULL * heads, d_gate + last_q,
                                           d_vram_slab, d_bt, d_meta, d_part_o, d_part_ml, d_out_dec,
                                           gvisit, num_gvisits, heads, kv_heads, rel_extent,
                                           22.627417f, 8192.0f, 0.1f, stream, d_host_slab, vram_blocks, kv_is_k4v4);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_pre(h_q.size()), h_dec(heads * head_dim);
        CUDA_CHECK(cudaMemcpy(h_pre.data(), d_out_pre, h_pre.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_dec.data(), d_out_dec, h_dec.size() * 2, cudaMemcpyDeviceToHost));

        // Compare TC Prefill row 145 vs Decode row 145 AND vs CPU FP32 reference!
        float pre_vs_dec = 0.0f, pre_vs_cpu = 0.0f;
        for (int h = 0; h < heads; ++h) {
            const int kvh = h / 3;
            std::vector<float> qh(128);
            float qss = 0.0f;
            for (int d = 0; d < 128; ++d) {
                qh[d] = h_bf16_to_f32(h_q[(145 * heads + h) * 128 + d]);
                qss += qh[d] * qh[d];
            }
            const float qf = std::min(22.627417f / (std::sqrt(qss) + 1e-6f), 1.0f);
            for (int d = 0; d < 128; ++d) qh[d] = h_bf_round(qh[d] * qf) / std::sqrt(128.0f);
            float mx = h_bf16_to_f32(h_sink[145 * heads + h]);
            std::vector<float> scs(total_toks);
            for (int p = 0; p < total_toks; ++p) {
                float s = 0.0f;
                for (int d = 0; d < 128; ++d) s += qh[d] * ref_k[(p * kv_heads + kvh) * 128 + d];
                scs[p] = s;
                mx = std::max(mx, s);
            }
            float den = std::exp(h_bf16_to_f32(h_sink[145 * heads + h]) - mx);
            for (int p = 0; p < total_toks; ++p) den += std::exp(scs[p] - mx);
            for (int d = 0; d < 128; ++d) {
                float acc = 0.0f;
                for (int p = 0; p < total_toks; ++p) acc += std::exp(scs[p] - mx) * ref_v[(p * kv_heads + kvh) * 128 + d];
                const float g = 1.0f / (1.0f + std::exp(-h_bf16_to_f32(h_gate[(145 * heads + h) * 128 + d])));
                const float y_ref = (acc / den) * g;
                const float y_pre = h_bf16_to_f32(h_pre[(145 * heads + h) * 128 + d]);
                const float y_dec = h_bf16_to_f32(h_dec[h * 128 + d]);
                pre_vs_dec = std::max(pre_vs_dec, std::fabs(y_pre - y_dec));
                pre_vs_cpu = std::max(pre_vs_cpu, std::fabs(y_pre - y_ref));
            }
        }
        CHECK(pre_vs_dec < 0.02f);
        CHECK(pre_vs_cpu < (kv_is_k4v4 ? 0.25f : 0.15f));
        std::printf("[PASS] Two-Tier VRAM+HostMapped %s TC-FA2 | TC_vs_Dec=%.5f | TC_vs_CPU=%.4f (129+17 tok across both tiers)\n",
                    kv_is_k4v4 ? "k4v4" : "k8v4", pre_vs_dec, pre_vs_cpu);

        cudaFree(d_vram_slab);
        cudaFreeHost(h_host_slab);
    }

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_qs); cudaFree(d_sink); cudaFree(d_gate);
    cudaFree(d_out_pre); cudaFree(d_out_dec); cudaFree(d_bt); cudaFree(d_meta);
    cudaFree(d_part_o); cudaFree(d_part_ml);
    return 0;
}

static int test_vision_kernels_vs_cpu(cudaStream_t stream) {
    // Verify all 6 Inkling-2 Vision CUDA kernels against exact CPU FP32 reference:
    //   1) vision_add_posemb_and_cls (bilinear patch-center interpolation)
    //   2) vision_layernorm_bf16
    //   3) vision_rope2d_inplace (col on first half, row on second half, CLS unrotated)
    //   4) vision_bidir_attn_bf16 (head_dim=64, H=16, bidirectional flash attention)
    //   5) vision_layerscale_residual_bf16
    //   6) vision_gelu_bf16
    Rng rng;
    const int D = 1024, H = 16, HD = 64, G = 4;
    const int Gh = 6, Gw = 8;
    const int N_patches = Gh * Gw;  // 48
    const int T = 1 + N_patches;    // 49

    std::vector<__nv_bfloat16> h_pe(N_patches * D), h_cls(D), h_cls_pos(D), h_pos(G * G * D);
    std::vector<__nv_bfloat16> h_lnw(D), h_lnb(D), h_gamma(D);
    std::vector<int32_t> h_meta(T * 2);
    h_meta[0] = -1; h_meta[1] = -1;
    for (int r = 0; r < Gh; ++r) {
        for (int c = 0; c < Gw; ++c) {
            const int t = 1 + r * Gw + c;
            h_meta[2 * t] = r;
            h_meta[2 * t + 1] = c;
        }
    }
    for (auto& v : h_pe) v = h_f32_to_bf16(rng.next_f32(-0.6f, 0.6f));
    for (auto& v : h_cls) v = h_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    for (auto& v : h_cls_pos) v = h_f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
    for (auto& v : h_pos) v = h_f32_to_bf16(rng.next_f32(-0.4f, 0.4f));
    for (auto& v : h_lnw) v = h_f32_to_bf16(rng.next_f32(0.7f, 1.3f));
    for (auto& v : h_lnb) v = h_f32_to_bf16(rng.next_f32(-0.2f, 0.2f));
    for (auto& v : h_gamma) v = h_f32_to_bf16(rng.next_f32(0.05f, 0.25f));

    __nv_bfloat16 *d_pe, *d_cls, *d_cls_pos, *d_pos, *d_x, *d_h, *d_lnw, *d_lnb, *d_gamma;
    __nv_bfloat16 *d_q, *d_k, *d_v, *d_attn;
    int32_t* d_meta;
    CUDA_CHECK(cudaMalloc(&d_pe, h_pe.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_cls, D * 2));
    CUDA_CHECK(cudaMalloc(&d_cls_pos, D * 2));
    CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_x, T * D * 2));
    CUDA_CHECK(cudaMalloc(&d_h, T * D * 2));
    CUDA_CHECK(cudaMalloc(&d_lnw, D * 2));
    CUDA_CHECK(cudaMalloc(&d_lnb, D * 2));
    CUDA_CHECK(cudaMalloc(&d_gamma, D * 2));
    CUDA_CHECK(cudaMalloc(&d_q, T * D * 2));
    CUDA_CHECK(cudaMalloc(&d_k, T * D * 2));
    CUDA_CHECK(cudaMalloc(&d_v, T * D * 2));
    CUDA_CHECK(cudaMalloc(&d_attn, T * D * 2));
    CUDA_CHECK(cudaMalloc(&d_meta, h_meta.size() * 4));

    CUDA_CHECK(cudaMemcpy(d_pe, h_pe.data(), h_pe.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cls, h_cls.data(), D * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cls_pos, h_cls_pos.data(), D * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lnw, h_lnw.data(), D * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lnb, h_lnb.data(), D * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), D * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_meta, h_meta.data(), h_meta.size() * 4, cudaMemcpyHostToDevice));

    // 1. Add PosEmb + CLS
    launch_vision_add_posemb_and_cls(d_pe, d_cls, d_cls_pos, d_pos, d_meta, d_x, T, D, G, Gh, Gw, stream);
    // 2. LayerNorm
    launch_vision_layernorm_bf16(d_x, d_lnw, d_lnb, d_h, T, D, 1e-5f, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_x_gpu(T * D), h_ln_gpu(T * D);
    CUDA_CHECK(cudaMemcpy(h_x_gpu.data(), d_x, T * D * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ln_gpu.data(), d_h, T * D * 2, cudaMemcpyDeviceToHost));

    float err_pos = 0.0f, err_ln = 0.0f;
    for (int t = 0; t < T; ++t) {
        std::vector<float> ref_x(D);
        if (t == 0) {
            for (int c = 0; c < D; ++c) {
                ref_x[c] = h_bf_round(h_bf16_to_f32(h_cls[c]) + h_bf16_to_f32(h_cls_pos[c]));
                err_pos = std::max(err_pos, std::fabs(h_bf16_to_f32(h_x_gpu[c]) - ref_x[c]));
            }
        } else {
            const int row = h_meta[2 * t], col = h_meta[2 * t + 1];
            float fy = std::clamp((row + 0.5f) * G / Gh - 0.5f, 0.0f, float(G - 1));
            float fx = std::clamp((col + 0.5f) * G / Gw - 0.5f, 0.0f, float(G - 1));
            int y0 = (int)std::floor(fy), x0 = (int)std::floor(fx);
            int y1 = std::min(y0 + 1, G - 1), x1 = std::min(x0 + 1, G - 1);
            float wy = fy - y0, wx = fx - x0;
            for (int c = 0; c < D; ++c) {
                float p = (1 - wy) * (1 - wx) * h_bf16_to_f32(h_pos[(y0 * G + x0) * D + c]) +
                          (1 - wy) * wx * h_bf16_to_f32(h_pos[(y0 * G + x1) * D + c]) +
                          wy * (1 - wx) * h_bf16_to_f32(h_pos[(y1 * G + x0) * D + c]) +
                          wy * wx * h_bf16_to_f32(h_pos[(y1 * G + x1) * D + c]);
                ref_x[c] = h_bf_round(h_bf16_to_f32(h_pe[(t - 1) * D + c]) + p);
                err_pos = std::max(err_pos, std::fabs(h_bf16_to_f32(h_x_gpu[t * D + c]) - ref_x[c]));
            }
        }
        double mean = 0.0, var = 0.0;
        for (int c = 0; c < D; ++c) mean += ref_x[c];
        mean /= D;
        for (int c = 0; c < D; ++c) { double d = ref_x[c] - mean; var += d * d; }
        double inv = 1.0 / std::sqrt(var / D + 1e-5);
        for (int c = 0; c < D; ++c) {
            float ref_ln = static_cast<float>((ref_x[c] - mean) * inv * h_bf16_to_f32(h_lnw[c]) + h_bf16_to_f32(h_lnb[c]));
            err_ln = std::max(err_ln, std::fabs(h_bf16_to_f32(h_ln_gpu[t * D + c]) - ref_ln));
        }
    }
    CHECK(err_pos < 0.01f);
    CHECK(err_ln < 0.02f);

    // 3. 2D RoPE + Bidirectional Attention
    std::vector<__nv_bfloat16> h_q(T * D), h_k(T * D), h_v(T * D);
    for (auto& v : h_q) v = h_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    for (auto& v : h_k) v = h_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    for (auto& v : h_v) v = h_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), T * D * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), T * D * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), T * D * 2, cudaMemcpyHostToDevice));

    launch_vision_rope2d_inplace(d_q, d_k, d_meta, T, H, HD, 10000.0f, stream);
    launch_vision_bidir_attn_bf16(d_q, d_k, d_v, d_attn, T, H, HD, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_q_rot(T * D), h_k_rot(T * D), h_attn_gpu(T * D);
    CUDA_CHECK(cudaMemcpy(h_q_rot.data(), d_q, T * D * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_k_rot.data(), d_k, T * D * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_attn_gpu.data(), d_attn, T * D * 2, cudaMemcpyDeviceToHost));

    // Check CLS unrotated bit-exact and patches rotated accurately
    float err_rope = 0.0f;
    for (int d = 0; d < D; ++d) {
        err_rope = std::max(err_rope, std::fabs(h_bf16_to_f32(h_q_rot[d]) - h_bf16_to_f32(h_q[d])));
    }
    for (int t = 1; t < T; ++t) {
        const int row = h_meta[2 * t], col = h_meta[2 * t + 1];
        for (int h = 0; h < H; ++h) {
            for (int p = 0; p < HD / 2; ++p) {
                float angle = (p < 16) ? (col * std::pow(10000.0f, -float(p) / 16.0f))
                                       : (row * std::pow(10000.0f, -float(p - 16) / 16.0f));
                float cv = std::cos(angle), sv = std::sin(angle);
                int idx = (t * H + h) * HD + 2 * p;
                float u = h_bf16_to_f32(h_q[idx]), v = h_bf16_to_f32(h_q[idx + 1]);
                err_rope = std::max(err_rope, std::fabs(h_bf16_to_f32(h_q_rot[idx]) - (u * cv - v * sv)));
                err_rope = std::max(err_rope, std::fabs(h_bf16_to_f32(h_q_rot[idx + 1]) - (u * sv + v * cv)));
            }
        }
    }
    CHECK(err_rope < 0.01f);

    float err_attn = 0.0f;
    for (int t = 0; t < T; t += 7) {
        for (int h = 0; h < H; h += 5) {
            std::vector<float> sc(T);
            float mx = -1e30f;
            for (int j = 0; j < T; ++j) {
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) {
                    dot += h_bf16_to_f32(h_q_rot[(t * H + h) * HD + d]) * h_bf16_to_f32(h_k_rot[(j * H + h) * HD + d]);
                }
                sc[j] = dot * 0.125f;
                mx = std::max(mx, sc[j]);
            }
            float den = 0.0f;
            for (int j = 0; j < T; ++j) den += std::exp(sc[j] - mx);
            for (int d = 0; d < HD; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < T; ++j) acc += std::exp(sc[j] - mx) * h_bf16_to_f32(h_v[(j * H + h) * HD + d]);
                err_attn = std::max(err_attn, std::fabs(h_bf16_to_f32(h_attn_gpu[(t * H + h) * HD + d]) - acc / den));
            }
        }
    }
    CHECK(err_attn < 0.015f);

    // 4. LayerScale + GELU
    launch_vision_layerscale_residual_bf16(d_x, d_attn, d_gamma, T, D, stream);
    launch_vision_gelu_bf16(d_x, static_cast<int64_t>(T) * D, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_out(T * D);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_x, T * D * 2, cudaMemcpyDeviceToHost));
    float err_ls_gelu = 0.0f;
    for (int i = 0; i < T * D; i += 13) {
        float v = h_bf_round(h_bf16_to_f32(h_x_gpu[i]) + h_bf16_to_f32(h_gamma[i % D]) * h_bf16_to_f32(h_attn_gpu[i]));
        float g = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475244f));
        err_ls_gelu = std::max(err_ls_gelu, std::fabs(h_bf16_to_f32(h_out[i]) - g));
    }
    CHECK(err_ls_gelu < 0.015f);

    std::printf("[PASS] Inkling-2 Vision Kernels vs CPU | pos=%.5f ln=%.5f rope2d=%.5f bidir_attn=%.5f ls+gelu=%.5f\n",
                err_pos, err_ln, err_rope, err_attn, err_ls_gelu);
    cudaFree(d_pe); cudaFree(d_cls); cudaFree(d_cls_pos); cudaFree(d_pos);
    cudaFree(d_x); cudaFree(d_h); cudaFree(d_lnw); cudaFree(d_lnb); cudaFree(d_gamma);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_attn); cudaFree(d_meta);
    return 0;
}

static int test_dspark_markov_q8_top1(cudaStream_t stream) {
    Rng rng(0xD5A1C0DEULL);
    const int rank = 256;
    const int ngrp = rank / 32;
    const float softcap = 30.0f;
    const int vocabs[2] = {4117, 200058};

    for (int vi = 0; vi < 2; ++vi) {
        const int vocab = vocabs[vi];
        const int n_blocks = (vocab + 31) / 32;

        std::vector<__nv_bfloat16> h_latent(static_cast<size_t>(rank));
        std::vector<int8_t> h_codes(static_cast<size_t>(vocab) * rank);
        std::vector<__half> h_sc(static_cast<size_t>(vocab) * ngrp);
        std::vector<float> h_base(static_cast<size_t>(vocab));
        std::vector<float> h_bias(static_cast<size_t>(vocab));

        for (int k = 0; k < rank; ++k) h_latent[static_cast<size_t>(k)] = h_f32_to_bf16(rng.next_f32(-0.8f, 0.8f));
        for (size_t i = 0; i < h_codes.size(); ++i) h_codes[i] = static_cast<int8_t>((rng.next_u32() % 255u) - 127);
        for (size_t i = 0; i < h_sc.size(); ++i) h_sc[i] = __float2half(rng.next_f32(0.002f, 0.03f));
        for (int v = 0; v < vocab; ++v) {
            h_base[static_cast<size_t>(v)] = rng.next_f32(-6.0f, 6.0f);
            h_bias[static_cast<size_t>(v)] = rng.next_f32(-0.5f, 0.5f);
        }
        // Inject a clear winner in the tail (past last multiple of 32) on case 0 and near mid on case 1
        const int planted = (vi == 0) ? (vocab - 3) : 137921;
        h_base[static_cast<size_t>(planted)] += 12.0f;

        // Exact CPU FP32 reference
        int32_t cpu_best_id = -1;
        float cpu_best_val = -1e30f;
        for (int v = 0; v < vocab; ++v) {
            float dot = 0.0f;
            for (int g = 0; g < ngrp; ++g) {
                const float sc = __half2float(h_sc[static_cast<size_t>(v) * ngrp + g]);
                float gsum = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const int k = g * 32 + j;
                    gsum += h_bf16_to_f32(h_latent[static_cast<size_t>(k)]) *
                            static_cast<float>(h_codes[static_cast<size_t>(v) * rank + k]);
                }
                dot += gsum * sc;
            }
            float val = dot + h_base[static_cast<size_t>(v)] + h_bias[static_cast<size_t>(v)];
            if (softcap > 0.0f) val = softcap * std::tanh(val / softcap);
            if (val > cpu_best_val) {
                cpu_best_val = val;
                cpu_best_id = v;
            }
        }

        __nv_bfloat16* d_latent = nullptr;
        int8_t* d_codes = nullptr;
        __half* d_sc = nullptr;
        float* d_base = nullptr;
        float* d_bias = nullptr;
        float* d_pvals = nullptr;
        int32_t* d_pids = nullptr;
        int32_t* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_latent, h_latent.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_codes, h_codes.size() * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_base, h_base.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pvals, static_cast<size_t>(n_blocks) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pids, static_cast<size_t>(n_blocks) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_out, sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_latent, h_latent.data(), h_latent.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_codes, h_codes.data(), h_codes.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_base, h_base.data(), h_base.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));

        launch_dspark_markov_q8_top1(d_latent, d_codes, d_sc, d_base, d_bias,
                                     d_pvals, d_pids, d_out, vocab, rank, softcap, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        int32_t gpu_best_id = -1;
        CUDA_CHECK(cudaMemcpy(&gpu_best_id, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(gpu_best_id == cpu_best_id);

        cudaFree(d_latent);
        cudaFree(d_codes);
        cudaFree(d_sc);
        cudaFree(d_base);
        cudaFree(d_bias);
        cudaFree(d_pvals);
        cudaFree(d_pids);
        cudaFree(d_out);
    }

    std::printf("[PASS] DSpark Fused Markov Q8 Top-1 (launch_dspark_markov_q8_top1) vs CPU | vocab=4117 & 200058 EXACT\n");
    return 0;
}

// Joint-verify small-M kernels (gemm_q6_g32 m16 path, grouped NVFP4/NF3 m16 MoE) must be bit-identical to the
// 64x64-tile tensor-core kernels they replace: same fragments and mma order. The 64x64 dense kernel is reached
// with rows > 16; output rows are independent, so the first rows of both runs must match bit for bit.
template <typename T>
static bool bits_equal(const std::vector<T>& a, const std::vector<T>& b, size_t n) {
    return std::memcmp(a.data(), b.data(), n * sizeof(T)) == 0;
}

static int test_small_m_bit_identity(cudaStream_t stream) {
    Rng rng;
    // ---- Dense Q6_G32: N not a multiple of 64 (tail tile), rows 2..16 vs the 64x64-tile kernel at 20 rows
    {
        const int N = 1000, K = 2304, RB = 20;
        std::vector<uint8_t> lo4(static_cast<size_t>(N) * K / 2), hi2(static_cast<size_t>(N) * K / 4);
        std::vector<__half> sc(static_cast<size_t>(N) * K / 32);
        std::vector<__nv_bfloat16> x(static_cast<size_t>(RB) * K);
        for (auto& b : lo4) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& b : hi2) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& v : sc) v = __float2half(rng.next_f32(0.001f, 0.02f));
        for (auto& v : x) v = h_f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
        uint8_t *d_lo, *d_hi;
        __half* d_sc;
        __nv_bfloat16 *d_x, *d_ob;
        float* d_of;
        CUDA_CHECK(cudaMalloc(&d_lo, lo4.size()));
        CUDA_CHECK(cudaMalloc(&d_hi, hi2.size()));
        CUDA_CHECK(cudaMalloc(&d_sc, sc.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_x, x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ob, static_cast<size_t>(RB) * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_of, static_cast<size_t>(RB) * N * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_lo, lo4.data(), lo4.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hi, hi2.data(), hi2.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc, sc.data(), sc.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, x.data(), x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        launch_gemm_q6_g32_prefill(d_x, d_lo, d_hi, d_sc, d_ob, d_of, RB, N, K, stream);
        std::vector<__nv_bfloat16> ref_b(static_cast<size_t>(RB) * N), out_b(ref_b.size());
        std::vector<float> ref_f(ref_b.size()), out_f(ref_b.size());
        CUDA_CHECK(cudaMemcpyAsync(ref_b.data(), d_ob, ref_b.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(ref_f.data(), d_of, ref_f.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int rows : {9, 12, 16}) {
            CUDA_CHECK(cudaMemset(d_ob, 0, ref_b.size() * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemset(d_of, 0, ref_f.size() * sizeof(float)));
            launch_gemm_q6_g32_prefill(d_x, d_lo, d_hi, d_sc, d_ob, d_of, rows, N, K, stream);
            CUDA_CHECK(cudaMemcpyAsync(out_b.data(), d_ob, out_b.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(out_f.data(), d_of, out_f.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(bits_equal(ref_b, out_b, static_cast<size_t>(rows) * N));
            CHECK(bits_equal(ref_f, out_f, static_cast<size_t>(rows) * N));
        }
        cudaFree(d_lo); cudaFree(d_hi); cudaFree(d_sc); cudaFree(d_x); cudaFree(d_ob); cudaFree(d_of);
    }

    // ---- Grouped MoE (NVFP4 and NF3): m16 launchers vs prefill launchers on the same tile-16 plan
    const int E = 16, top_k = 8, M = 1152, C = 2304, rows = 16;
    std::vector<int32_t> pick(static_cast<size_t>(rows) * top_k);
    for (int r = 0; r < rows; ++r) {
        int perm[16];
        for (int i = 0; i < E; ++i) perm[i] = i;
        for (int i = E - 1; i > 0; --i) std::swap(perm[i], perm[rng.next_u32() % (i + 1)]);
        for (int k = 0; k < top_k; ++k) pick[static_cast<size_t>(r) * top_k + k] = perm[k];
    }
    std::vector<__nv_bfloat16> x(static_cast<size_t>(rows) * C), act(static_cast<size_t>(rows) * top_k * M);
    for (auto& v : x) v = h_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    for (auto& v : act) v = h_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    int32_t *d_pick, *d_items, *d_members, *d_icnt;
    __nv_bfloat16 *d_x, *d_act, *d_o1, *d_o2;
    const size_t act_n = static_cast<size_t>(rows) * top_k * M, w2_n = static_cast<size_t>(rows) * top_k * C;
    CUDA_CHECK(cudaMalloc(&d_pick, pick.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_items, 3 * 128 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_members, pick.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_icnt, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_x, x.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_act, act.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o1, w2_n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o2, w2_n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_pick, pick.data(), pick.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_act, act.data(), act.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    launch_moe_plan(d_pick, d_items, d_members, d_icnt, rows, top_k, E, 16, stream);
    const int max_items = std::min(rows * top_k, E);
    auto compare = [&](size_t n, bool& same) -> int {
        std::vector<__nv_bfloat16> a(n), b(n);
        CUDA_CHECK(cudaMemcpyAsync(a.data(), d_o1, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(b.data(), d_o2, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        same = bits_equal(a, b, n);
        return 0;
    };
    auto clear = [&]() -> int {
        CUDA_CHECK(cudaMemset(d_o1, 0, w2_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_o2, 0xff, w2_n * sizeof(__nv_bfloat16)));
        return 0;
    };
    bool same = false;
    // Any non-NaN E4M3 scale byte (zero, subnormal, negative and the largest values included), so the table
    // decode of the m16 kernels is checked over the full scale range.
    auto any_e4m3 = [&]() -> uint8_t {
        const uint8_t b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        return (b & 0x7fu) == 0x7fu ? static_cast<uint8_t>(b - 1u) : b;
    };
    {
        std::vector<uint8_t> c13(static_cast<size_t>(E) * 2 * M * (C / 2)), s13(static_cast<size_t>(E) * 2 * M * (C / 16));
        std::vector<uint8_t> c2(static_cast<size_t>(E) * C * (M / 2)), s2(static_cast<size_t>(E) * C * (M / 16));
        for (auto& b : c13) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& b : s13) b = any_e4m3();
        for (auto& b : c2) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& b : s2) b = any_e4m3();
        std::vector<float> amax(E);
        for (int e = 0; e < E; ++e) amax[e] = 0.5f + 0.05f * e;
        const float den = 16.0f;
        uint8_t *d_c13, *d_s13, *d_c2, *d_s2;
        float *d_amax, *d_den;
        CUDA_CHECK(cudaMalloc(&d_c13, c13.size()));
        CUDA_CHECK(cudaMalloc(&d_s13, s13.size()));
        CUDA_CHECK(cudaMalloc(&d_c2, c2.size()));
        CUDA_CHECK(cudaMalloc(&d_s2, s2.size()));
        CUDA_CHECK(cudaMalloc(&d_amax, E * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_den, sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_c13, c13.data(), c13.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s13, s13.data(), s13.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_c2, c2.data(), c2.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s2, s2.data(), s2.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_amax, amax.data(), E * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_den, &den, sizeof(float), cudaMemcpyHostToDevice));
        if (clear()) return 1;
        launch_moe_nvfp4_w13_swiglu_prefill(d_x, d_items, d_icnt, d_members, d_c13, d_s13, d_amax, d_den, d_o1,
                                            max_items, top_k, M, C, 4.0f, 25.0f, stream);
        launch_moe_nvfp4_w13_swiglu_m16(d_x, d_items, d_icnt, d_members, d_c13, d_s13, d_amax, d_den, d_o2,
                                        max_items, top_k, M, C, 4.0f, 25.0f, stream);
        if (compare(act_n, same)) return 1;
        CHECK(same);
        if (clear()) return 1;
        launch_moe_nvfp4_w2_prefill(d_act, d_items, d_icnt, d_members, d_c2, d_s2, d_amax, d_den, d_o1, max_items, C, M, stream);
        launch_moe_nvfp4_w2_m16(d_act, d_items, d_icnt, d_members, d_c2, d_s2, d_amax, d_den, d_o2, max_items, C, M, stream);
        if (compare(w2_n, same)) return 1;
        CHECK(same);
        cudaFree(d_c13); cudaFree(d_s13); cudaFree(d_c2); cudaFree(d_s2); cudaFree(d_amax); cudaFree(d_den);
    }
    {
        const size_t g13 = static_cast<size_t>(E) * 2 * M * (C / 32), g2 = static_cast<size_t>(E) * C * (M / 32);
        std::vector<uint32_t> lo13(g13 * 2), hi13(g13), lo2(g2 * 2), hi2(g2);
        std::vector<uint8_t> sc13(g13), sc2(g2);
        for (auto& v : lo13) v = rng.next_u32();
        for (auto& v : hi13) v = rng.next_u32();
        for (auto& v : lo2) v = rng.next_u32();
        for (auto& v : hi2) v = rng.next_u32();
        for (auto& v : sc13) v = any_e4m3();
        for (auto& v : sc2) v = any_e4m3();
        std::vector<float> outer(E);
        for (int e = 0; e < E; ++e) outer[e] = 0.01f + 0.001f * e;
        uint32_t *d_lo13, *d_hi13, *d_lo2, *d_hi2;
        uint8_t *d_sc13, *d_sc2;
        float* d_outer;
        CUDA_CHECK(cudaMalloc(&d_lo13, lo13.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_hi13, hi13.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_lo2, lo2.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_hi2, hi2.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_sc13, sc13.size()));
        CUDA_CHECK(cudaMalloc(&d_sc2, sc2.size()));
        CUDA_CHECK(cudaMalloc(&d_outer, E * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_lo13, lo13.data(), lo13.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hi13, hi13.data(), hi13.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lo2, lo2.data(), lo2.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hi2, hi2.data(), hi2.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc13, sc13.data(), sc13.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc2, sc2.data(), sc2.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_outer, outer.data(), E * sizeof(float), cudaMemcpyHostToDevice));
        if (clear()) return 1;
        launch_moe_nf3_w13_swiglu_prefill(d_x, d_items, d_icnt, d_members, d_lo13, d_hi13, d_sc13, d_outer, d_o1,
                                          max_items, top_k, M, C, 4.0f, 25.0f, stream);
        launch_moe_nf3_w13_swiglu_m16(d_x, d_items, d_icnt, d_members, d_lo13, d_hi13, d_sc13, d_outer, d_o2,
                                      max_items, top_k, M, C, 4.0f, 25.0f, stream);
        if (compare(act_n, same)) return 1;
        CHECK(same);
        if (clear()) return 1;
        launch_moe_nf3_w2_prefill(d_act, d_items, d_icnt, d_members, d_lo2, d_hi2, d_sc2, d_outer, d_o1, max_items, C, M, stream);
        launch_moe_nf3_w2_m16(d_act, d_items, d_icnt, d_members, d_lo2, d_hi2, d_sc2, d_outer, d_o2, max_items, C, M, stream);
        if (compare(w2_n, same)) return 1;
        CHECK(same);
        cudaFree(d_lo13); cudaFree(d_hi13); cudaFree(d_lo2); cudaFree(d_hi2);
        cudaFree(d_sc13); cudaFree(d_sc2); cudaFree(d_outer);
    }
    cudaFree(d_pick); cudaFree(d_items); cudaFree(d_members); cudaFree(d_icnt);
    cudaFree(d_x); cudaFree(d_act); cudaFree(d_o1); cudaFree(d_o2);
    std::printf("[PASS] Small-M verify kernels bit-identical | Q6 m16 (rows 9/12/16, N tail) | NVFP4+NF3 m16 MoE W13+W2 (16 rows)\n");
    return 0;
}

// 4-way verify fusion (INK4060_MULTI_FUSE): multi-stream ShortConv(+save), rel table and local SWA attention must
// be bit-identical to the per-stream launches they replace.
// Shared-memory staged Q6 m16 path: grouped launch == the 64x64-tile prefill kernel (reached with rows > 16; output
// rows are independent) for N with a partial last n8 tile; refusal cases; direct-load fallback for K % 256 != 0.
static int test_q6_m16_group(cudaStream_t stream) {
    Rng rng;
    const int K = 2304, RB = 20, NM = 3;
    const int Ns[NM] = {1000, 384, 260};  // 260: partial last n8 tile
    uint8_t* d_lo[NM]; uint8_t* d_hi[NM]; __half* d_sc[NM]; __nv_bfloat16* d_x[NM];
    __nv_bfloat16* d_ob[NM]; float* d_of[NM];
    size_t outn[NM];
    for (int i = 0; i < NM; ++i) {
        const size_t p = static_cast<size_t>(Ns[i]) * K;
        std::vector<uint8_t> lo(p / 2), hi(p / 4);
        std::vector<__half> sc(p / 32);
        std::vector<__nv_bfloat16> x(static_cast<size_t>(RB) * K);
        for (auto& b : lo) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& b : hi) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& v : sc) v = __float2half(rng.next_f32(0.001f, 0.02f));
        for (auto& v : x) v = h_f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
        outn[i] = static_cast<size_t>(RB) * Ns[i];
        CUDA_CHECK(cudaMalloc(&d_lo[i], lo.size()));
        CUDA_CHECK(cudaMalloc(&d_hi[i], hi.size()));
        CUDA_CHECK(cudaMalloc(&d_sc[i], sc.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_x[i], x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ob[i], outn[i] * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_of[i], outn[i] * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_lo[i], lo.data(), lo.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hi[i], hi.data(), hi.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc[i], sc.data(), sc.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x[i], x.data(), x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    auto fetch = [&](int i, std::vector<__nv_bfloat16>& b, std::vector<float>& f) {
        b.resize(outn[i]); f.resize(outn[i]);
        CUDA_CHECK(cudaMemcpyAsync(b.data(), d_ob[i], outn[i] * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(f.data(), d_of[i], outn[i] * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return 0;
    };
    auto clear = [&]() {
        for (int i = 0; i < NM; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_ob[i], 0, outn[i] * sizeof(__nv_bfloat16), stream));
            CUDA_CHECK(cudaMemsetAsync(d_of[i], 0, outn[i] * sizeof(float), stream));
        }
        return 0;
    };
    Q6LinearDesc d[kQ6GroupMax + 1];
    for (int i = 0; i < kQ6GroupMax + 1; ++i) {
        const int j = i % NM;
        d[i] = Q6LinearDesc{d_x[j], d_lo[j], d_hi[j], d_sc[j], d_ob[j], d_of[j], Ns[j]};
    }
    for (int rows : {9, 12, 16}) {
        std::vector<__nv_bfloat16> rb[NM], ob;
        std::vector<float> rf[NM], of;
        if (clear()) return 1;
        for (int i = 0; i < NM; ++i) {
            launch_gemm_q6_g32_prefill(d_x[i], d_lo[i], d_hi[i], d_sc[i], d_ob[i], d_of[i], RB, Ns[i], K, stream);
            if (fetch(i, rb[i], rf[i])) return 1;
        }
        if (clear()) return 1;
        CHECK(launch_gemm_q6_g32_m16_group(d, NM, rows, K, stream));
        for (int i = 0; i < NM; ++i) {
            if (fetch(i, ob, of)) return 1;
            CHECK(bits_equal(rb[i], ob, static_cast<size_t>(rows) * Ns[i]));
            CHECK(bits_equal(rf[i], of, static_cast<size_t>(rows) * Ns[i]));
        }
    }
    // refusals: nothing is launched
    CHECK(!launch_gemm_q6_g32_m16_group(d, NM, 8, K, stream));                 // rows 2..8 use the batched GEMV
    CHECK(!launch_gemm_q6_g32_m16_group(d, NM, 17, K, stream));
    CHECK(!launch_gemm_q6_g32_m16_group(d, 0, 16, K, stream));
    CHECK(!launch_gemm_q6_g32_m16_group(d, kQ6GroupMax + 1, 16, K, stream));
    CHECK(!launch_gemm_q6_g32_m16_group(d, NM, 16, K - 32, stream));           // K % 256 != 0
    CHECK(!launch_gemm_q6_g32_m16_group(d, NM, 16, 0, stream));
    Q6LinearDesc bad = d[0];
    bad.N = 0;
    CHECK(!launch_gemm_q6_g32_m16_group(&bad, 1, 16, K, stream));
    bad = d[0];
    bad.lo4 = d_lo[0] + 8;                                                       // not 16 B aligned
    CHECK(!launch_gemm_q6_g32_m16_group(&bad, 1, 16, K, stream));
    // direct-load fallback of launch_gemm_q6_g32_prefill (K % 256 != 0) vs the 64x64-tile kernel
    for (int kk : {K - 32}) {
        const uint8_t* lo = d_lo[0];
        std::vector<__nv_bfloat16> rb, ob;
        std::vector<float> rf, of;
        if (clear()) return 1;
        launch_gemm_q6_g32_prefill(d_x[0], lo, d_hi[0], d_sc[0], d_ob[0], d_of[0], RB, 200, kk, stream);
        if (fetch(0, rb, rf)) return 1;
        if (clear()) return 1;
        launch_gemm_q6_g32_prefill(d_x[0], lo, d_hi[0], d_sc[0], d_ob[0], d_of[0], 16, 200, kk, stream);
        if (fetch(0, ob, of)) return 1;
        CHECK(bits_equal(rb, ob, static_cast<size_t>(16) * 200));
        CHECK(bits_equal(rf, of, static_cast<size_t>(16) * 200));
    }
    for (int i = 0; i < NM; ++i) {
        cudaFree(d_lo[i]); cudaFree(d_hi[i]); cudaFree(d_sc[i]); cudaFree(d_x[i]); cudaFree(d_ob[i]); cudaFree(d_of[i]);
    }
    std::printf("[PASS] Q6 m16 smem path | grouped == 64x64 kernel (rows 9/12/16, N tail 260) | refusals | direct-load fallback (K % 256 != 0)\n");
    return 0;
}

template <typename T>
static int upload(T** d, const std::vector<T>& h) {
    CUDA_CHECK(cudaMalloc(d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(*d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return 0;
}
template <typename T>
static int download(std::vector<T>& h, const T* d) {
    CUDA_CHECK(cudaMemcpy(h.data(), d, h.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return 0;
}

static int test_multi_stream_fusion_bit_identity(cudaStream_t stream) {
    Rng rng;
    const int NS = 4, rows = 4, R = NS * rows;
    auto rand_bf = [&](size_t n, float lo, float hi) {
        std::vector<__nv_bfloat16> v(n);
        for (auto& x : v) x = h_f32_to_bf16(rng.next_f32(lo, hi));
        return v;
    };
    auto rand_f = [&](size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (auto& x : v) x = rng.next_f32(lo, hi);
        return v;
    };
    // ---- ShortConv: mode 0 with dynamic taps (K/V pair), mode 1 (resid from base), mode 2 (resid -> out)
    for (int mode = 0; mode < 3; ++mode) {
        const int C = (mode == 0) ? 1024 : 2304, heads = (mode == 0) ? 8 : 0;
        const int ntens = (mode == 0) ? 2 : 1;
        auto x = rand_bf(static_cast<size_t>(ntens) * R * C, -1.0f, 1.0f);
        auto st = rand_f(static_cast<size_t>(ntens) * NS * 3 * C, -1.0f, 1.0f);
        auto w = rand_bf(static_cast<size_t>(ntens) * 4 * C, -0.5f, 0.5f);
        auto dyn = rand_f(static_cast<size_t>(ntens) * R * 8 * 4, -0.2f, 0.2f);
        auto base = rand_bf(static_cast<size_t>(R) * C, -1.0f, 1.0f);
        auto resid = rand_f(static_cast<size_t>(R) * C, -1.0f, 1.0f);
        __nv_bfloat16 *d_x, *d_w, *d_base, *d_out[2], *d_save[2];
        float *d_st[2], *d_dyn, *d_resid[2];
        if (upload(&d_x, x) || upload(&d_w, w) || upload(&d_dyn, dyn) || upload(&d_base, base)) return 1;
        const size_t out_n = static_cast<size_t>(ntens) * R * C;
        for (int k = 0; k < 2; ++k) {
            if (upload(&d_st[k], st) || upload(&d_resid[k], resid)) return 1;
            CUDA_CHECK(cudaMalloc(&d_out[k], out_n * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_save[k], out_n * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemset(d_out[k], 0, out_n * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemset(d_save[k], 0, out_n * sizeof(__nv_bfloat16)));
        }
        SconvMultiArgs ar[2] = {};
        for (int t = 0; t < ntens; ++t) {
            for (int s = 0; s < NS; ++s) {
                const size_t ro = static_cast<size_t>(t) * R * C + static_cast<size_t>(s) * rows * C;
                const __nv_bfloat16* xs = d_x + ro;
                float* sts0 = d_st[0] + (static_cast<size_t>(t) * NS + s) * 3 * C;
                const float* dy = (mode == 0) ? d_dyn + (static_cast<size_t>(t) * R + s * rows) * 8 * 4 : nullptr;
                const __nv_bfloat16* bs = (mode == 1) ? d_base + static_cast<size_t>(s) * rows * C : nullptr;
                float* rs0 = (mode == 0) ? nullptr : d_resid[0] + static_cast<size_t>(s) * rows * C;
                __nv_bfloat16* os0 = (mode == 1) ? nullptr : d_out[0] + ro;
                // reference: per-stream copy + launch_sconv_batch
                CUDA_CHECK(cudaMemcpyAsync(d_save[0] + ro, xs, static_cast<size_t>(rows) * C * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToDevice, stream));
                launch_sconv_batch(xs, sts0, d_w + static_cast<size_t>(t) * 4 * C, dy, bs, rs0, os0, rows, heads, C, mode, stream);
                ar[t].x[s] = xs;
                ar[t].state[s] = d_st[1] + (static_cast<size_t>(t) * NS + s) * 3 * C;
                ar[t].dyn[s] = dy;
                ar[t].base[s] = bs;
                ar[t].resid[s] = (mode == 0) ? nullptr : d_resid[1] + static_cast<size_t>(s) * rows * C;
                ar[t].out[s] = (mode == 1) ? nullptr : d_out[1] + ro;
                ar[t].save[s] = d_save[1] + ro;
                ar[t].rows[s] = rows;
            }
        }
        launch_sconv_multi(ar[0], ntens == 2 ? &ar[1] : nullptr, d_w, ntens == 2 ? d_w + 4 * C : nullptr, NS, heads, C, mode, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> a_st(st.size()), b_st(st.size()), a_r(resid.size()), b_r(resid.size());
        std::vector<__nv_bfloat16> a_o(out_n), b_o(out_n), a_s(out_n), b_s(out_n);
        if (download(a_st, d_st[0]) || download(b_st, d_st[1]) || download(a_r, d_resid[0]) || download(b_r, d_resid[1]) ||
            download(a_o, d_out[0]) || download(b_o, d_out[1]) || download(a_s, d_save[0]) || download(b_s, d_save[1])) return 1;
        CHECK(bits_equal(a_st, b_st, st.size()));
        CHECK(bits_equal(a_r, b_r, resid.size()));
        CHECK(bits_equal(a_o, b_o, out_n));
        CHECK(bits_equal(a_s, b_s, out_n));
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_dyn); cudaFree(d_base);
        for (int k = 0; k < 2; ++k) { cudaFree(d_st[k]); cudaFree(d_resid[k]); cudaFree(d_out[k]); cudaFree(d_save[k]); }
    }

    // ---- Rel table (global, per-stream positions via meta) and local SWA attention (k4v4 ring + chunk)
    const int H = 24, KVH = 8, DREL = 16, REXT = 1024, WIN = 1024;
    const int pos0s[NS] = {37, 300, 1100, 5};
    std::vector<DecodeStepMeta> h_meta(NS);
    for (int s = 0; s < NS; ++s) h_meta[s] = {pos0s[s], pos0s[s] + rows};
    DecodeStepMeta* d_meta;
    if (upload(&d_meta, h_meta)) return 1;
    auto rel_raw = rand_bf(static_cast<size_t>(R) * H * DREL, -2.0f, 2.0f);
    auto rel_sc = rand_bf(static_cast<size_t>(H) * DREL, 0.5f, 1.5f);
    auto rel_pj = rand_bf(static_cast<size_t>(DREL) * REXT, -0.5f, 0.5f);
    __nv_bfloat16 *d_rr, *d_rs, *d_rp, *d_rt0, *d_rt1;
    if (upload(&d_rr, rel_raw) || upload(&d_rs, rel_sc) || upload(&d_rp, rel_pj)) return 1;
    const size_t rt_n = static_cast<size_t>(R) * H * REXT;
    CUDA_CHECK(cudaMalloc(&d_rt0, rt_n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_rt1, rt_n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_rt0, 0, rt_n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_rt1, 0, rt_n * sizeof(__nv_bfloat16)));
    RelMultiArgs ra{};
    ra.num_streams = NS;
    for (int s = 0; s < NS; ++s) {
        const size_t ro = static_cast<size_t>(s) * rows;
        launch_rel_table_prefill(d_rr + ro * H * DREL, d_rs, d_rp, 0, d_rt0 + ro * H * REXT, rows, H, DREL, REXT, 1,
                                 8.0f, 8192.0f, 0.1f, stream, d_meta + s);
        ra.meta[s] = d_meta + s;
        ra.row_off[s] = s * rows;
    }
    launch_rel_table_multi(d_rr, d_rs, d_rp, ra, R, d_rt1, H, DREL, REXT, 1, 8.0f, 8192.0f, 0.1f, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    {
        std::vector<__nv_bfloat16> a(rt_n), b(rt_n);
        if (download(a, d_rt0) || download(b, d_rt1)) return 1;
        CHECK(bits_equal(a, b, rt_n));
    }

    const int Qw = H * 128, nlv = 4, vis = 2;
    const size_t tok_b = static_cast<size_t>(KVH) * 144;
    const size_t ring_b = static_cast<size_t>(nlv) * WIN * tok_b;
    auto q = rand_bf(static_cast<size_t>(R) * Qw, -1.0f, 1.0f);
    auto qs = rand_bf(Qw, 0.5f, 1.5f);
    auto sink = rand_bf(static_cast<size_t>(R) * H, -1.0f, 1.0f);
    auto gate = rand_bf(static_cast<size_t>(R) * Qw, -2.0f, 2.0f);
    std::vector<uint8_t> ring(ring_b * NS), chunk(static_cast<size_t>(R) * tok_b);
    for (auto& b : ring) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& b : chunk) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    // keep fp16 scale bytes finite: clear the exponent MSB of every odd byte
    for (size_t i = 1; i < ring.size(); i += 2) ring[i] &= 0x3fu;
    for (size_t i = 1; i < chunk.size(); i += 2) chunk[i] &= 0x3fu;
    __nv_bfloat16 *d_q, *d_qs, *d_sink, *d_gate, *d_o0, *d_o1;
    uint8_t *d_ring, *d_chunk;
    if (upload(&d_q, q) || upload(&d_qs, qs) || upload(&d_sink, sink) || upload(&d_gate, gate) ||
        upload(&d_ring, ring) || upload(&d_chunk, chunk)) return 1;
    CUDA_CHECK(cudaMalloc(&d_o0, q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_o1, q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_o0, 0, q.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_o1, 0, q.size() * sizeof(__nv_bfloat16)));
    AttnLocalMultiArgs la{};
    for (int s = 0; s < NS; ++s) {
        const size_t ro = static_cast<size_t>(s) * rows;
        launch_attn_k8v4_prefill(d_q + ro * Qw, d_qs, d_rt1 + ro * H * REXT, d_sink + ro * H, d_gate + ro * Qw,
                                 d_ring + s * ring_b, nullptr, d_chunk + ro * tok_b, d_o0 + ro * Qw, 0, rows, 0, vis, 8, WIN,
                                 H, KVH, REXT, 22.6f, 8192.0f, 0.1f, stream, nullptr, 0, 1, d_meta + s);
        la.q_raw[s] = d_q + ro * Qw;
        la.rel_tab[s] = d_rt1 + ro * H * REXT;
        la.sink[s] = d_sink + ro * H;
        la.gate[s] = d_gate + ro * Qw;
        la.ring[s] = d_ring + s * ring_b;
        la.chunk[s] = d_chunk + ro * tok_b;
        la.out[s] = d_o1 + ro * Qw;
        la.meta[s] = d_meta + s;
        la.pos0[s] = 0;
        la.rows[s] = rows;
    }
    launch_attn_k8v4_local_multi(la, NS, d_qs, vis, 8, WIN, H, KVH, REXT, 22.6f, 8192.0f, 0.1f, 1, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    {
        std::vector<__nv_bfloat16> a(q.size()), b(q.size());
        if (download(a, d_o0) || download(b, d_o1)) return 1;
        CHECK(bits_equal(a, b, q.size()));
    }
    cudaFree(d_meta); cudaFree(d_rr); cudaFree(d_rs); cudaFree(d_rp); cudaFree(d_rt0); cudaFree(d_rt1);
    cudaFree(d_q); cudaFree(d_qs); cudaFree(d_sink); cudaFree(d_gate); cudaFree(d_o0); cudaFree(d_o1);
    cudaFree(d_ring); cudaFree(d_chunk);
    std::printf("[PASS] 4-way verify fusion bit-identical | ShortConv multi (modes 0/1/2 + save) | rel table multi | local SWA attention multi\n");
    return 0;
}

// Local (SWA) prefill attention: the cp.async-staged kernel against the previous TC kernel
// (set_local_prefill_staged_override(0)), bit for bit. Covers G = 3 / 2 / 1, routing fallbacks (odd kv_heads,
// unaligned ring, chunk or bias rows, window < 64, rel_extent not a multiple of 8), the master switch and the prefill reference
// selection, partial CTAs and warps, positions around the 64-key tile and window boundaries, ring wrap (window
// 128 and 1024), keys from the ring only (no chunk buffer), relative bias off / shorter than the window, several
// visits in the ring and typical, any-byte and tiny fp16 scales.
static int test_local_staged_prefill_bit_identity(cudaStream_t stream) {
    Rng rng;
    const int CODE = 3;
    const int shapes[][2] = {{24, 8}, {16, 8}, {8, 8}, {12, 4}, {9, 3}};
    const int rows_l[] = {9, 43, 128, 171, 512, 1024};
    const int pos_l[] = {0, 1, 63, 64, 500, 1023, 1024, 1500, 9000};
    int n = 0, cases = 0, staged_cases = 0;
    for (const auto& hk : shapes) {
        for (int rows : rows_l) {
            for (int pos0 : pos_l) {
                if (hk[0] != 24 && (n++ % 3) != 0) continue;  // every case for the production shape, a sample for the others
                const int idx = cases++;
                const int H = hk[0], KVH = hk[1];
                const int WIN = (idx % 11) == 7 ? 48 : ((idx % 4) == 2 ? 128 : 1024);
                const int REXT = (idx % 13) == 4 ? 100 : ((idx % 6) == 3 ? 256 : 1024);
                const int NV = 1 + (idx % 3), visit = idx % NV;
                const int scale_mode = idx % 3;
                const bool use_rel = (idx % 5) != 0, use_chunk = (idx % 9) != 2;
                const size_t kv_off = ((idx % 7) == 3) ? 8 : 0;
                // unaligned chunk (8 B) or bias rows (4 values = 8 B): the launcher must fall back
                const size_t chunk_off = ((idx % 17) == 5) ? 8 : 0;
                const size_t rel_off = ((idx % 19) == 6) ? 4 : 0;
                const size_t tok = static_cast<size_t>(KVH) * 144;
                auto rand_kv = [&](size_t tokens) {
                    std::vector<uint8_t> kv(tokens * tok);
                    for (auto& b : kv) b = static_cast<uint8_t>(rng.next_u32() >> 9);
                    for (size_t t = 0; t < tokens; ++t) {
                        for (size_t off : {static_cast<size_t>(KVH) * 64, static_cast<size_t>(KVH) * 136}) {
                            uint8_t* sc = &kv[t * tok + off];
                            for (int i = 1; i < KVH * 8; i += 2) {  // high byte of each fp16 scale
                                if (scale_mode == 0) sc[i] &= 0x3f;            // finite, up to about 2
                                else if (scale_mode == 2) sc[i] &= 0x03;       // zero, subnormal and tiny
                            }
                        }
                    }
                    return kv;
                };
                auto ring = rand_kv(static_cast<size_t>(NV) * WIN);
                auto chunk0 = rand_kv(static_cast<size_t>(rows));
                std::vector<uint8_t> chunk(chunk_off + chunk0.size());
                std::memcpy(chunk.data() + chunk_off, chunk0.data(), chunk0.size());
                std::vector<uint8_t> ring_buf(kv_off + ring.size() + 16);
                std::memcpy(ring_buf.data() + kv_off, ring.data(), ring.size());
                auto rand_bf = [&](size_t count, float lo, float hi) {
                    std::vector<__nv_bfloat16> v(count);
                    for (auto& x : v) x = h_f32_to_bf16(rng.next_f32(lo, hi));
                    return v;
                };
                const size_t Qw = static_cast<size_t>(H) * 128, on = static_cast<size_t>(rows) * Qw;
                auto q = rand_bf(on, -1.5f, 1.5f);
                auto qs = rand_bf(Qw, -0.6f, 0.6f);
                auto rel = rand_bf(rel_off + static_cast<size_t>(rows) * H * REXT, -1.0f, 1.0f);
                auto sink = rand_bf(static_cast<size_t>(rows) * H, -2.0f, 2.0f);
                auto gate = rand_bf(on, -2.0f, 2.0f);
                __nv_bfloat16 *d_q, *d_qs, *d_rel, *d_sink, *d_gate, *d_ref, *d_new;
                uint8_t *d_ring, *d_chunk;
                if (upload(&d_q, q) || upload(&d_qs, qs) || upload(&d_rel, rel) || upload(&d_sink, sink) ||
                    upload(&d_gate, gate) || upload(&d_ring, ring_buf) || upload(&d_chunk, chunk)) return 1;
                CUDA_CHECK(cudaMalloc(&d_ref, on * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_new, on * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMemset(d_ref, 0x5a, on * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMemset(d_new, 0xa5, on * sizeof(__nv_bfloat16)));
                const uint8_t* ring_p = d_ring + kv_off;
                const uint8_t* chunk_p = use_chunk ? d_chunk + chunk_off : nullptr;
                auto run = [&](__nv_bfloat16* out) {
                    launch_attn_k8v4_prefill(d_q, d_qs, use_rel ? d_rel + rel_off : nullptr, d_sink, d_gate, ring_p, nullptr, chunk_p, out,
                                             pos0, rows, 0, visit, 8, WIN, H, KVH, REXT, 22.627417f, 8192.0f, 0.1f, stream,
                                             nullptr, 0, CODE, nullptr);
                };
                if (idx % 4 == 0) {
                    // master switch and prefill reference selection: no staged launch with the switch on
                    set_reference_kernels_override(1);
                    const uint64_t m0 = prefill_staged_local_launches();
                    run(d_new);
                    set_reference_kernels_override(-1);
                    const bool prev = set_prefill_reference_kernels(true);
                    run(d_new);
                    set_prefill_reference_kernels(prev);
                    CHECK(prefill_staged_local_launches() == m0);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaMemset(d_new, 0xa5, on * sizeof(__nv_bfloat16)));
                }
                set_local_prefill_staged_override(0);
                const uint64_t n0 = prefill_staged_local_launches();
                run(d_ref);
                const uint64_t n1 = prefill_staged_local_launches();
                set_local_prefill_staged_override(idx % 2 ? 1 : -1);  // -1: environment default (on)
                run(d_new);
                const uint64_t n2 = prefill_staged_local_launches();
                set_local_prefill_staged_override(-1);
                const uint64_t want_staged =
                    (KVH % 2 == 0 && kv_off == 0 && WIN >= 64 && (!use_chunk || chunk_off == 0) &&
                     (!use_rel || (REXT % 8 == 0 && rel_off == 0))) ? 1u : 0u;
                if (n1 != n0 || n2 - n1 != want_staged) {
                    std::fprintf(stderr, "local staged prefill routing error: H=%d KVH=%d rows=%d pos0=%d WIN=%d REXT=%d kv_off=%zu: "
                                         "staged launches %llu (off), %llu (on), expected 0 and %llu\n",
                                 H, KVH, rows, pos0, WIN, REXT, kv_off, static_cast<unsigned long long>(n1 - n0),
                                 static_cast<unsigned long long>(n2 - n1), static_cast<unsigned long long>(want_staged));
                    return 1;
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> a(on), b(on);
                if (download(a, d_ref) || download(b, d_new)) return 1;
                if (!bits_equal(a, b, on)) {
                    std::fprintf(stderr, "local staged prefill mismatch: H=%d KVH=%d rows=%d pos0=%d WIN=%d REXT=%d NV=%d visit=%d "
                                         "scale=%d rel=%d chunk=%d\n",
                                 H, KVH, rows, pos0, WIN, REXT, NV, visit, scale_mode, use_rel ? 1 : 0, use_chunk ? 1 : 0);
                    return 1;
                }
                staged_cases += static_cast<int>(want_staged);
                cudaFree(d_q); cudaFree(d_qs); cudaFree(d_rel); cudaFree(d_sink); cudaFree(d_gate);
                cudaFree(d_ring); cudaFree(d_chunk); cudaFree(d_ref); cudaFree(d_new);
            }
        }
    }
    CHECK(staged_cases > 60 && cases - staged_cases > 20);
    std::printf("[PASS] local staged prefill attention bit-identical to the previous TC kernel (%d staged cases, %d fallback cases)\n",
                staged_cases, cases - staged_cases);
    return 0;
}

// Global k3v3 prefill attention: the interleaved kernel (default) and the cp.async-staged kernel
// (set_prefill_attn_interleaved(false)) against the pre-staging kernel (set_prefill_reference_kernels(true)),
// bit for bit. Covers G = 3 / 2 / 1, an odd kv_heads count (no
// staging: the launcher must fall back), partial CTAs and warps, positions around the 64-key tile and 16-token
// block boundaries, the relative-bias window, shuffled block tables, the two-tier (VRAM + host) slab and three
// scale ranges (typical, any byte, zero and subnormal).
static int test_global_k3v3_staged_prefill_bit_identity(cudaStream_t stream) {
    Rng rng;
    const int REXT = 256, WIN = 1024, CODE = 3;
    const int shapes[][2] = {{24, 8}, {16, 8}, {8, 8}, {12, 4}, {6, 2}, {9, 3}};
    const int rows_l[] = {9, 16, 43, 128, 171, 300, 512, 1024};
    const int pos_l[] = {0, 1, 15, 63, 64, 65, 250, 1023, 1024, 4100, 9000};
    int n = 0, cases = 0, staged_cases = 0, unaligned_cases = 0;
    for (const auto& hk : shapes) {
        for (int rows : rows_l) {
            for (int pos0 : pos_l) {
                if (hk[0] != 24 && (n++ % 4) != 0) continue;  // every case for the production shape, a sample for the others
                const int idx = cases++;  // drives the configuration, so every shape sees every combination
                const int H = hk[0], KVH = hk[1];
                const int NV = 1 + (idx % 8), visit = idx % NV;
                const int scale_mode = idx % 3;
                // rel_extent 0: no bias window, so the last tile of a row can take the fast path without a next tile
                const int rext = ((idx % 9) == 4) ? 0 : REXT;
                const bool use_rel = (idx % 5) != 0 && rext != 0, host_split = (idx % 4) == 1;
                // A slab that is not 16 B aligned cannot be staged: the launcher must use the reference kernel.
                const size_t kv_off = ((idx % 7) == 3) ? 8 : 0;
                const size_t tok = static_cast<size_t>(KVH) * 104;
                const size_t blocks = (static_cast<size_t>(pos0) + rows + 15) / 16;
                const size_t blk_bytes = static_cast<size_t>(NV) * 16 * tok;
                std::vector<uint8_t> kv(blocks * blk_bytes);
                for (auto& b : kv) b = static_cast<uint8_t>(rng.next_u32() >> 9);
                for (size_t t = 0; t < blocks * NV * 16; ++t) {
                    uint8_t* sc = &kv[t * tok + static_cast<size_t>(KVH) * 96];
                    for (int i = 0; i < KVH * 8; ++i) {
                        if (scale_mode == 0) sc[i] = static_cast<uint8_t>(((3 + (sc[i] >> 6)) << 3) | (sc[i] & 7));
                        else if (scale_mode == 2) sc[i] = static_cast<uint8_t>(sc[i] & ((sc[i] & 0x80) ? 0x0f : 0x07));
                    }
                }
                std::vector<int32_t> bt(blocks);
                for (size_t i = 0; i < blocks; ++i) bt[i] = static_cast<int32_t>(i);
                for (size_t i = blocks; i > 1; --i) std::swap(bt[i - 1], bt[rng.next_u32() % i]);
                const size_t vram_blocks = host_split ? blocks / 2 : blocks;
                std::vector<uint8_t> kv_vram(kv_off + vram_blocks * blk_bytes + 16), kv_host(kv.size() - vram_blocks * blk_bytes + 16);
                std::memcpy(kv_vram.data() + kv_off, kv.data(), vram_blocks * blk_bytes);
                std::memcpy(kv_host.data(), kv.data() + vram_blocks * blk_bytes, kv.size() - vram_blocks * blk_bytes);
                auto rand_bf = [&](size_t count, float lo, float hi) {
                    std::vector<__nv_bfloat16> v(count);
                    for (auto& x : v) x = h_f32_to_bf16(rng.next_f32(lo, hi));
                    return v;
                };
                const size_t Qw = static_cast<size_t>(H) * 128, on = static_cast<size_t>(rows) * Qw;
                auto q = rand_bf(on, -1.5f, 1.5f);
                auto qs = rand_bf(Qw, -0.6f, 0.6f);
                auto rel = rand_bf(static_cast<size_t>(rows) * H * REXT, -1.0f, 1.0f);
                auto sink = rand_bf(static_cast<size_t>(rows) * H, -2.0f, 2.0f);
                auto gate = rand_bf(on, -2.0f, 2.0f);
                __nv_bfloat16 *d_q, *d_qs, *d_rel, *d_sink, *d_gate, *d_ref, *d_new, *d_stg;
                uint8_t *d_kv, *d_host = nullptr;
                int32_t* d_bt;
                if (upload(&d_q, q) || upload(&d_qs, qs) || upload(&d_rel, rel) || upload(&d_sink, sink) ||
                    upload(&d_gate, gate) || upload(&d_kv, kv_vram) || upload(&d_bt, bt)) return 1;
                if (host_split && upload(&d_host, kv_host)) return 1;
                CUDA_CHECK(cudaMalloc(&d_ref, on * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_new, on * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMemset(d_ref, 0x5a, on * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMemset(d_new, 0xa5, on * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_stg, on * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMemset(d_stg, 0x3c, on * sizeof(__nv_bfloat16)));
                if (idx % 4 == 0) {
                    // master switch: the reference kernel runs with the default (staged) selection
                    set_reference_kernels_override(1);
                    const uint64_t m0 = prefill_staged_attn_launches(), mi0 = prefill_il_attn_launches();
                    launch_attn_k8v4_prefill(d_q, d_qs, use_rel ? d_rel : nullptr, d_sink, d_gate, d_kv + kv_off, d_bt, nullptr,
                                             d_new, pos0, rows, 1, visit, NV, WIN, H, KVH, rext, 22.627417f, 8192.0f,
                                             0.1f, stream, d_host, static_cast<int32_t>(vram_blocks), CODE, nullptr);
                    const uint64_t m1 = prefill_staged_attn_launches();
                    set_reference_kernels_override(-1);
                    CHECK(m1 == m0 && prefill_il_attn_launches() == mi0);
                    // poison d_new again: the staged launch below must write every output element by itself
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaMemset(d_new, 0xa5, on * sizeof(__nv_bfloat16)));
                }
                const bool prev_il0 = set_prefill_attn_interleaved(true);  // not the value of INK4060_PREFILL_ATTN_IL
                const bool prev_sel = set_prefill_reference_kernels(true);
                const uint64_t n0 = prefill_staged_attn_launches(), i0 = prefill_il_attn_launches();
                launch_attn_k8v4_prefill(d_q, d_qs, use_rel ? d_rel : nullptr, d_sink, d_gate, d_kv + kv_off, d_bt, nullptr,
                                         d_ref, pos0, rows, 1, visit, NV, WIN, H, KVH, rext, 22.627417f, 8192.0f,
                                         0.1f, stream, d_host, static_cast<int32_t>(vram_blocks), CODE, nullptr);
                const uint64_t n1 = prefill_staged_attn_launches(), i1 = prefill_il_attn_launches();
                set_prefill_reference_kernels(false);
                launch_attn_k8v4_prefill(d_q, d_qs, use_rel ? d_rel : nullptr, d_sink, d_gate, d_kv + kv_off, d_bt, nullptr,
                                         d_new, pos0, rows, 1, visit, NV, WIN, H, KVH, rext, 22.627417f, 8192.0f,
                                         0.1f, stream, d_host, static_cast<int32_t>(vram_blocks), CODE, nullptr);
                const uint64_t n2 = prefill_staged_attn_launches(), i2 = prefill_il_attn_launches();
                // the cp.async-staged kernel without the interleaved variant
                const bool prev_il = set_prefill_attn_interleaved(false);
                launch_attn_k8v4_prefill(d_q, d_qs, use_rel ? d_rel : nullptr, d_sink, d_gate, d_kv + kv_off, d_bt, nullptr,
                                         d_stg, pos0, rows, 1, visit, NV, WIN, H, KVH, rext, 22.627417f, 8192.0f,
                                         0.1f, stream, d_host, static_cast<int32_t>(vram_blocks), CODE, nullptr);
                const uint64_t n3 = prefill_staged_attn_launches(), i3 = prefill_il_attn_launches();
                CHECK(prev_il && set_prefill_attn_interleaved(true) == false);
                set_prefill_reference_kernels(prev_sel);
                set_prefill_attn_interleaved(prev_il0);
                // routing: the reference selection never uses the staged kernel; the default selection uses it for
                // an even kv_heads count on a 16 B aligned slab only
                const uint64_t want_staged = (KVH % 2 == 0 && kv_off == 0) ? 1u : 0u;
                if (n1 != n0 || n2 - n1 != want_staged || i1 != i0 || i2 - i1 != want_staged || n3 - n2 != want_staged || i3 != i2) {
                    std::fprintf(stderr, "staged prefill routing error: H=%d KVH=%d rows=%d pos0=%d kv_off=%zu: staged launches %llu "
                                         "(reference selection), %llu (default selection), expected 0 and %llu\n",
                                 H, KVH, rows, pos0, kv_off, static_cast<unsigned long long>(n1 - n0),
                                 static_cast<unsigned long long>(n2 - n1), static_cast<unsigned long long>(want_staged));
                    return 1;
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> a(on), b(on);
                if (download(a, d_ref) || download(b, d_new)) return 1;
                std::vector<__nv_bfloat16> c(on);
                if (download(c, d_stg)) return 1;
                if (!bits_equal(a, b, on) || !bits_equal(a, c, on)) {
                    std::fprintf(stderr, "staged prefill mismatch: H=%d KVH=%d rows=%d pos0=%d NV=%d visit=%d scale=%d rel=%d host=%d\n",
                                 H, KVH, rows, pos0, NV, visit, scale_mode, use_rel ? 1 : 0, host_split ? 1 : 0);
                    return 1;
                }
                staged_cases += (KVH % 2 == 0 && kv_off == 0) ? 1 : 0;
                unaligned_cases += (kv_off != 0) ? 1 : 0;
                cudaFree(d_q); cudaFree(d_qs); cudaFree(d_rel); cudaFree(d_sink); cudaFree(d_gate);
                cudaFree(d_kv); cudaFree(d_bt); cudaFree(d_ref); cudaFree(d_new); cudaFree(d_stg);
                if (d_host) cudaFree(d_host);
            }
        }
    }
    CHECK(staged_cases > 100 && unaligned_cases > 10);
    std::printf("[PASS] global k3v3 interleaved and staged prefill attention bit-identical to the reference kernel (%d staged cases, %d fallback cases)\n",
                staged_cases, cases - staged_cases);
    return 0;
}

// Tail split of the global k3v3 prefill attention (attn_g3_prefill_tail_kernel: a prefix launch that keeps the
// state of the last CTAs, then the main launch) against the reference kernel, bit for bit. The plan is set to
// 2..23 SMs and a smallest short part of 1 tile, so that small grids split: G = 3 / 2 / 1, partial CTAs and warps,
// short parts of 1 tile and more, a CTA with no tile before its short part, even and odd first tiles, positions
// around the tile and block boundaries, the bias window in the short part and in both parts, shuffled block
// tables, the two-tier slab, three scale ranges, a second CUDA stream. Also: the switches (override 0, interleaved
// kernel off, master switch), plans that do not split (one wave, no partial wave, short part below the limit), the
// default plan at a production shape, and the buffers.
static int test_global_k3v3_prefill_tail_split_bit_identity(cudaStream_t stream) {
    Rng rng;
    const int REXT = 256, WIN = 1024, CODE = 3;
    cudaStream_t stream2;
    CUDA_CHECK(cudaStreamCreate(&stream2));
    int dev = 0, dev_sms = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&dev_sms, cudaDevAttrMultiProcessorCount, dev));
    int cc_major = 0, cc_minor = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev));
    const bool arch_ok = (cc_major == 8 && cc_minor == 9);   // the split is used on compute capability 8.9 only
    const bool prev_il = set_prefill_attn_interleaved(true);
    const int prev_tail = set_prefill_attn_tail_split(1);
    CHECK(set_prefill_attn_tail_split(1) == 1);
    // {heads, kv_heads, rows, pos0, plan SMs, smallest short part (0 = default 64)}
    const int cfg[][6] = {
        {24, 8, 43, 0, 3, 1},      {24, 8, 43, 65, 7, 1},     {24, 8, 171, 1023, 5, 1},   {24, 8, 171, 4100, 7, 1},
        {24, 8, 300, 250, 5, 1},   {24, 8, 300, 9000, 7, 1},  {24, 8, 512, 0, 7, 1},      {24, 8, 512, 4100, 5, 1},
        {24, 8, 1024, 63, 7, 1},   {24, 8, 1024, 1024, 5, 1}, {24, 8, 1024, 9000, 7, 1},  {24, 8, 1024, 4100, 3, 1},
        {16, 8, 300, 4100, 3, 1},  {16, 8, 512, 65, 7, 1},    {8, 8, 512, 4100, 3, 1},    {8, 8, 1024, 1023, 5, 1},
        {12, 4, 512, 9000, 7, 1},  {6, 2, 1024, 4100, 5, 1},  {24, 8, 9, 4100, 3, 1},     {24, 8, 128, 4100, 2, 1},
        {24, 8, 512, 4100, 3, 1},  {24, 8, 1024, 4100, 7, 0}, {24, 8, 1024, 16384, 0, 0}, {24, 8, 512, 9000, 7, 40},
        {6, 2, 100, 4100, 7, 1},   {24, 8, 1024, 0, 23, 1},   {8, 8, 512, 4164, 3, 1},
    };
    int cases = 0, split_cases = 0;
    for (const auto& c : cfg) {
        const int idx = cases++;
        const int H = c[0], KVH = c[1], rows = c[2], pos0 = c[3], plan_sms = c[4], plan_min = c[5];
        const int G = H / KVH;
        const int NV = 1 + (idx % 3), visit = idx % NV;
        const int scale_mode = idx % 3;
        const bool use_rel = (idx % 5) != 0, host_split = (idx % 4) == 1;
        cudaStream_t st = (idx % 6) == 2 ? stream2 : stream;
        const size_t tok = static_cast<size_t>(KVH) * 104;
        const size_t blocks = (static_cast<size_t>(pos0) + rows + 15) / 16;
        const size_t blk_bytes = static_cast<size_t>(NV) * 16 * tok;
        std::vector<uint8_t> kv(blocks * blk_bytes);
        for (auto& b : kv) b = static_cast<uint8_t>(rng.next_u32() >> 9);
        for (size_t t = 0; t < blocks * NV * 16; ++t) {
            uint8_t* sc = &kv[t * tok + static_cast<size_t>(KVH) * 96];
            for (int i = 0; i < KVH * 8; ++i) {
                if (scale_mode == 0) sc[i] = static_cast<uint8_t>(((3 + (sc[i] >> 6)) << 3) | (sc[i] & 7));
                else if (scale_mode == 2) sc[i] = static_cast<uint8_t>(sc[i] & ((sc[i] & 0x80) ? 0x0f : 0x07));
            }
        }
        std::vector<int32_t> bt(blocks);
        for (size_t i = 0; i < blocks; ++i) bt[i] = static_cast<int32_t>(i);
        for (size_t i = blocks; i > 1; --i) std::swap(bt[i - 1], bt[rng.next_u32() % i]);
        const size_t vram_blocks = host_split ? blocks / 2 : blocks;
        std::vector<uint8_t> kv_vram(vram_blocks * blk_bytes + 16), kv_host(kv.size() - vram_blocks * blk_bytes + 16);
        std::memcpy(kv_vram.data(), kv.data(), vram_blocks * blk_bytes);
        std::memcpy(kv_host.data(), kv.data() + vram_blocks * blk_bytes, kv.size() - vram_blocks * blk_bytes);
        auto rand_bf = [&](size_t count, float lo, float hi) {
            std::vector<__nv_bfloat16> v(count);
            for (auto& x : v) x = h_f32_to_bf16(rng.next_f32(lo, hi));
            return v;
        };
        const size_t Qw = static_cast<size_t>(H) * 128, on = static_cast<size_t>(rows) * Qw;
        auto q = rand_bf(on, -1.5f, 1.5f);
        auto qs = rand_bf(Qw, -0.6f, 0.6f);
        auto rel = rand_bf(static_cast<size_t>(rows) * H * REXT, -1.0f, 1.0f);
        auto sink = rand_bf(static_cast<size_t>(rows) * H, -2.0f, 2.0f);
        auto gate = rand_bf(on, -2.0f, 2.0f);
        __nv_bfloat16 *d_q, *d_qs, *d_rel, *d_sink, *d_gate, *d_ref, *d_new;
        uint8_t *d_kv, *d_host = nullptr;
        int32_t* d_bt;
        if (upload(&d_q, q) || upload(&d_qs, qs) || upload(&d_rel, rel) || upload(&d_sink, sink) || upload(&d_gate, gate) ||
            upload(&d_kv, kv_vram) || upload(&d_bt, bt))
            return 1;
        if (host_split && upload(&d_host, kv_host)) return 1;
        CUDA_CHECK(cudaMalloc(&d_ref, on * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_new, on * sizeof(__nv_bfloat16)));
        auto launch = [&](__nv_bfloat16* o) {
            launch_attn_k8v4_prefill(d_q, d_qs, use_rel ? d_rel : nullptr, d_sink, d_gate, d_kv, d_bt, nullptr, o, pos0, rows, 1,
                                     visit, NV, WIN, H, KVH, REXT, 22.627417f, 8192.0f, 0.1f, st, d_host,
                                     static_cast<int32_t>(vram_blocks), CODE, nullptr);
        };
        std::vector<__nv_bfloat16> a(on), b(on);
        auto same_as_ref = [&](const char* what) {
            if (cudaStreamSynchronize(st) != cudaSuccess || download(b, d_new)) return false;
            if (bits_equal(a, b, on)) return true;
            std::fprintf(stderr, "tail split mismatch (%s): H=%d KVH=%d rows=%d pos0=%d sms=%d NV=%d visit=%d scale=%d rel=%d host=%d\n",
                         what, H, KVH, rows, pos0, plan_sms, NV, visit, scale_mode, use_rel ? 1 : 0, host_split ? 1 : 0);
            return false;
        };
        CUDA_CHECK(cudaMemset(d_ref, 0x5a, on * sizeof(__nv_bfloat16)));
        set_prefill_attn_tail_plan(plan_sms, plan_min);
        const uint64_t r0 = prefill_tail_attn_launches(), ri0 = prefill_il_attn_launches();
        set_prefill_reference_kernels(true);
        launch(d_ref);
        set_prefill_reference_kernels(false);
        CHECK(prefill_tail_attn_launches() == r0 && prefill_il_attn_launches() == ri0);   // the reference is the old kernel
        CUDA_CHECK(cudaStreamSynchronize(st));
        if (download(a, d_ref)) return 1;

        // the plan of the launcher, computed again here
        const int S = plan_sms > 0 ? std::min(plan_sms, dev_sms) : dev_sms;
        const int n_cta = ((rows * G + 127) / 128) * KVH;
        bool want = false;
        int short_tiles = 0;
        if (arch_ok && n_cta > S && n_cta % S != 0) {
            const int idle = S - n_cta % S, den = (S + idle - 1) / idle;
            short_tiles = static_cast<int>(static_cast<long long>((pos0 + rows / 2) / 64 + 1) * 85 / (100 * den));
            want = short_tiles >= (plan_min > 0 ? plan_min : 64);
        }
        CUDA_CHECK(cudaMemset(d_new, 0xa5, on * sizeof(__nv_bfloat16)));
        const uint64_t t0 = prefill_tail_attn_launches(), i0 = prefill_il_attn_launches(), s0 = prefill_staged_attn_launches();
        launch(d_new);
        CHECK(prefill_tail_attn_launches() - t0 == (want ? 1u : 0u));
        CHECK(prefill_il_attn_launches() - i0 == 1u && prefill_staged_attn_launches() - s0 == 1u);
        if (!same_as_ref("split")) return 1;
        split_cases += want ? 1 : 0;

        // the switches: no split launch, same bits
        for (int sw = 0; sw < 3; ++sw) {
            if (sw == 0) CHECK(set_prefill_attn_tail_split(0) == 1);
            if (sw == 1) CHECK(set_prefill_attn_interleaved(false));
            if (sw == 2) set_reference_kernels_override(1);
            CUDA_CHECK(cudaMemset(d_new, 0xa5, on * sizeof(__nv_bfloat16)));
            const uint64_t t1 = prefill_tail_attn_launches();
            launch(d_new);
            CHECK(prefill_tail_attn_launches() == t1);
            if (sw == 0) CHECK(set_prefill_attn_tail_split(1) == 0);
            if (sw == 1) CHECK(!set_prefill_attn_interleaved(true));
            if (sw == 2) set_reference_kernels_override(-1);
            if (!same_as_ref(sw == 0 ? "tail off" : sw == 1 ? "interleaved off" : "master switch")) return 1;
        }
        cudaFree(d_q); cudaFree(d_qs); cudaFree(d_rel); cudaFree(d_sink); cudaFree(d_gate);
        cudaFree(d_kv); cudaFree(d_bt); cudaFree(d_ref); cudaFree(d_new);
        if (d_host) cudaFree(d_host);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamSynchronize(stream2));
    set_prefill_attn_tail_plan(0, 0);
    CHECK(set_prefill_attn_tail_split(-1) == 1);
    set_prefill_attn_tail_split(prev_tail);
    set_prefill_attn_interleaved(prev_il);
    if (arch_ok) {
        CHECK(split_cases >= 17 && cases - split_cases >= 5);
        CHECK(release_prefill_attn_tail_buffers() == 2);   // one buffer for each of the two streams
    }
    CHECK(release_prefill_attn_tail_buffers() == 0);
    CUDA_CHECK(cudaStreamDestroy(stream2));
    std::printf("[PASS] global k3v3 prefill attention tail split bit-identical to the reference kernel (%d split cases of %d, %d SMs)\n",
                split_cases, cases, dev_sms);
    return 0;
}

// Relative bias made in the prefill attention kernels (launch_attn_k8v4_prefill with rel_src: rel_r_prefill_kernel
// + the RB = 1 instantiations of the staged local kernel and of the interleaved global kernel) against the
// materialised table (launch_rel_table_prefill, then the same attention launch with the table), bit for bit, and
// for a part of the cases against the reference kernels. Covers local and global, G = 3 / 2 / 1, partial CTAs and
// warps, rows that start in the previous CTA, positions around the tile, window and rel_extent boundaries and
// above the log-scaling floor (global tau != 1), rel_extent shorter than the window, three clip ranges, and the
// fallbacks to the table: 8 rows, odd kv_heads, window < 64, rel_extent not a multiple of 8, d_rel != 16,
// rel_proj or the scratch buffer not on a 16 B boundary, the switch mask (override and INK4060_REL_INLINE=0), the master
// switch, the prefill reference selection, the staged local kernel off and the interleaved global kernel off.
static int test_prefill_rel_inline_bit_identity(cudaStream_t stream) {
#ifdef _WIN32
    _putenv_s("INK4060_REL_INLINE", "0");
#else
    setenv("INK4060_REL_INLINE", "0", 1);
#endif
    CHECK(!prefill_rel_inline_on(false) && !prefill_rel_inline_on(true));   // the environment value (first read here): off
    set_prefill_rel_inline_override(1);                                     // bit 0 = local visits, bit 1 = global visits
    CHECK(prefill_rel_inline_on(false) && !prefill_rel_inline_on(true));
    set_prefill_rel_inline_override(2);
    CHECK(!prefill_rel_inline_on(false) && prefill_rel_inline_on(true));
    set_prefill_rel_inline_override(3);
    CHECK(prefill_rel_inline_on(false) && prefill_rel_inline_on(true));
    set_reference_kernels_override(1);
    CHECK(!prefill_rel_inline_on(false) && !prefill_rel_inline_on(true));   // the master switch wins over the override
    set_reference_kernels_override(-1);
    Rng rng;
    const int CODE = 3;
    const int shapes[][2] = {{24, 8}, {16, 8}, {8, 8}, {12, 4}, {9, 3}};
    const int rows_l[] = {8, 9, 43, 128, 171, 512, 1024};
    const int pos_l[] = {0, 1, 63, 64, 500, 1023, 1024, 1500, 9000};
    int n = 0, cases = 0, inline_cases = 0, ref_cases = 0;
    for (int is_global = 0; is_global < 2; ++is_global) {
        for (const auto& hk : shapes) {
            for (int rows : rows_l) {
                for (int pos0 : pos_l) {
                    if (hk[0] != 24 && (n++ % 3) != 0) continue;  // every case for the production shape, a sample for the others
                    const int idx = cases++;
                    const int H = hk[0], KVH = hk[1];
                    const int WIN = (idx % 11) == 7 ? 48 : ((idx % 4) == 2 ? 128 : 1024);
                    const int REXT = (idx % 13) == 4 ? 100 : ((idx % 6) == 3 ? 256 : 1024);
                    const int DREL = (idx % 10) == 9 ? 12 : 16;
                    const int NV = 1 + (idx % 3), visit = idx % NV;
                    const float rel_clip = (idx % 3) == 0 ? 8.0f : ((idx % 3) == 1 ? 1.0f : 0.3f);
                    const size_t proj_off = ((idx % 17) == 5) ? 1 : 0;       // 2 B: rel_proj not on a 16 B boundary
                    const size_t scratch_off = ((idx % 19) == 6) ? 4 : 0;    // 8 B: scratch not on a 16 B boundary
                    // 1 override off, 2 master, 3 prefill reference, 4 kernel off, 5 only the bit of the other visit kind
                    const int sw = (idx % 7) == 2 ? 1 + (idx / 7) % 5 : 0;
                    if (sw == 0) set_prefill_rel_inline_override((idx % 5) == 1 ? (is_global ? 2 : 1) : 3);   // own bit alone, or both
                    const bool host_split = is_global && (idx % 4) == 1;
                    const size_t tok = static_cast<size_t>(KVH) * (is_global ? 104 : 144);
                    // KV bytes: the slab (global, shuffled block table, two tiers) or the ring + the chunk (local)
                    const size_t blocks = (static_cast<size_t>(pos0) + rows + 15) / 16;
                    const size_t kv_tokens = is_global ? blocks * NV * 16 : static_cast<size_t>(NV) * WIN;
                    std::vector<uint8_t> kv(kv_tokens * tok), chunk(static_cast<size_t>(rows) * tok + 16);
                    for (auto& b : kv) b = static_cast<uint8_t>(rng.next_u32() >> 9);
                    for (auto& b : chunk) b = static_cast<uint8_t>(rng.next_u32() >> 9);
                    auto fix_scales = [&](std::vector<uint8_t>& v, size_t tokens) {
                        for (size_t t = 0; t < tokens; ++t) {
                            if (is_global) {
                                uint8_t* sc = &v[t * tok + static_cast<size_t>(KVH) * 96];
                                for (int i = 0; i < KVH * 8; ++i) sc[i] = static_cast<uint8_t>(((3 + (sc[i] >> 6)) << 3) | (sc[i] & 7));
                            } else {
                                for (size_t off : {static_cast<size_t>(KVH) * 64, static_cast<size_t>(KVH) * 136}) {
                                    uint8_t* sc = &v[t * tok + off];
                                    for (int i = 1; i < KVH * 8; i += 2) sc[i] &= 0x3f;   // finite fp16 scales, up to about 2
                                }
                            }
                        }
                    };
                    fix_scales(kv, kv_tokens);
                    if (!is_global) fix_scales(chunk, static_cast<size_t>(rows));
                    std::vector<int32_t> bt(blocks + 1);
                    for (size_t i = 0; i < blocks; ++i) bt[i] = static_cast<int32_t>(i);
                    for (size_t i = blocks; i > 1; --i) std::swap(bt[i - 1], bt[rng.next_u32() % i]);
                    const size_t blk_bytes = static_cast<size_t>(NV) * 16 * tok;
                    const size_t vram_blocks = host_split ? blocks / 2 : blocks;
                    const size_t vram_bytes = is_global ? vram_blocks * blk_bytes : kv.size();
                    std::vector<uint8_t> kv_vram(vram_bytes + 16), kv_host(kv.size() - vram_bytes + 16);
                    std::memcpy(kv_vram.data(), kv.data(), vram_bytes);
                    std::memcpy(kv_host.data(), kv.data() + vram_bytes, kv.size() - vram_bytes);
                    auto rand_bf = [&](size_t count, float lo, float hi) {
                        std::vector<__nv_bfloat16> v(count);
                        for (auto& x : v) x = h_f32_to_bf16(rng.next_f32(lo, hi));
                        return v;
                    };
                    const size_t Qw = static_cast<size_t>(H) * 128, on = static_cast<size_t>(rows) * Qw;
                    const size_t tab_n = static_cast<size_t>(rows) * H * REXT;
                    auto q = rand_bf(on, -1.5f, 1.5f);
                    auto qs = rand_bf(Qw, -0.6f, 0.6f);
                    auto rr = rand_bf(static_cast<size_t>(rows) * H * DREL, -1.0f, 1.0f);
                    auto rs = rand_bf(static_cast<size_t>(H) * DREL, -0.6f, 0.6f);
                    auto rp = rand_bf(proj_off + static_cast<size_t>(DREL) * REXT, -1.0f, 1.0f);
                    auto sink = rand_bf(static_cast<size_t>(rows) * H, -2.0f, 2.0f);
                    auto gate = rand_bf(on, -2.0f, 2.0f);
                    __nv_bfloat16 *d_q, *d_qs, *d_rr, *d_rs, *d_rp, *d_sink, *d_gate, *d_tab, *d_scr, *d_ref, *d_new, *d_ref2;
                    uint8_t *d_kv, *d_chunk, *d_host = nullptr;
                    int32_t* d_bt;
                    if (upload(&d_q, q) || upload(&d_qs, qs) || upload(&d_rr, rr) || upload(&d_rs, rs) || upload(&d_rp, rp) ||
                        upload(&d_sink, sink) || upload(&d_gate, gate) || upload(&d_kv, kv_vram) || upload(&d_chunk, chunk) ||
                        upload(&d_bt, bt)) return 1;
                    if (host_split && upload(&d_host, kv_host)) return 1;
                    CUDA_CHECK(cudaMalloc(&d_tab, (tab_n + 16) * sizeof(__nv_bfloat16)));
                    CUDA_CHECK(cudaMalloc(&d_scr, (tab_n + 16) * sizeof(__nv_bfloat16)));
                    CUDA_CHECK(cudaMemset(d_scr, 0x7f, (tab_n + 16) * sizeof(__nv_bfloat16)));   // stale bytes must not matter
                    CUDA_CHECK(cudaMalloc(&d_ref, on * sizeof(__nv_bfloat16)));
                    CUDA_CHECK(cudaMalloc(&d_new, on * sizeof(__nv_bfloat16)));
                    CUDA_CHECK(cudaMalloc(&d_ref2, on * sizeof(__nv_bfloat16)));
                    CUDA_CHECK(cudaMemset(d_ref, 0x5a, on * sizeof(__nv_bfloat16)));
                    CUDA_CHECK(cudaMemset(d_new, 0xa5, on * sizeof(__nv_bfloat16)));
                    CUDA_CHECK(cudaMemset(d_ref2, 0x3c, on * sizeof(__nv_bfloat16)));
                    const __nv_bfloat16* proj = d_rp + proj_off;
                    auto attn = [&](const __nv_bfloat16* tab, __nv_bfloat16* out, const RelInlineSrc* src) {
                        if (is_global) {
                            launch_attn_k8v4_prefill(d_q, d_qs, tab, d_sink, d_gate, d_kv, d_bt, nullptr, out, pos0, rows, 1, visit, NV,
                                                     WIN, H, KVH, REXT, 22.627417f, 8192.0f, 0.1f, stream, d_host,
                                                     static_cast<int32_t>(vram_blocks), CODE, nullptr, src);
                        } else {
                            launch_attn_k8v4_prefill(d_q, d_qs, tab, d_sink, d_gate, d_kv, nullptr, d_chunk, out, pos0, rows, 0, visit, 8,
                                                     WIN, H, KVH, REXT, 22.627417f, 8192.0f, 0.1f, stream, nullptr, 0, CODE, nullptr, src);
                        }
                    };
                    auto table_path = [&](__nv_bfloat16* out) {
                        launch_rel_table_prefill(d_rr, d_rs, proj, pos0, d_tab, rows, H, DREL, REXT, is_global, rel_clip, 8192.0f,
                                                 0.1f, stream, nullptr);
                        attn(d_tab, out, nullptr);
                    };
                    // the table path with the default kernels, and for a part of the cases with the reference kernels
                    const uint64_t c0 = prefill_rel_inline_launches();
                    table_path(d_ref);
                    const bool with_ref = (idx % 4) == 0;
                    if (with_ref) {
                        set_reference_kernels_override(1);
                        table_path(d_ref2);
                        set_reference_kernels_override(-1);
                        ++ref_cases;
                    }
                    CHECK(prefill_rel_inline_launches() == c0);
                    // the new path
                    if (sw == 1) set_prefill_rel_inline_override((idx / 35) % 2 ? 0 : -1);   // off by override, or by the environment value
                    if (sw == 5) set_prefill_rel_inline_override(is_global ? 1 : 2);
                    if (sw == 2) set_reference_kernels_override(1);
                    const bool prev_ref = (sw == 3) ? set_prefill_reference_kernels(true) : false;
                    const bool prev_il = (sw == 4 && is_global) ? set_prefill_attn_interleaved(false) : true;
                    if (sw == 4 && !is_global) set_local_prefill_staged_override(0);
                    const RelInlineSrc src{d_rr, d_rs, proj, d_scr + scratch_off, DREL, rel_clip};
                    const uint64_t k0 = is_global ? prefill_il_attn_launches() : prefill_staged_local_launches();
                    attn(nullptr, d_new, &src);
                    const uint64_t c1 = prefill_rel_inline_launches();
                    const uint64_t k1 = is_global ? prefill_il_attn_launches() : prefill_staged_local_launches();
                    if (sw == 1 || sw == 5) set_prefill_rel_inline_override(3);
                    if (sw == 2) set_reference_kernels_override(-1);
                    if (sw == 3) set_prefill_reference_kernels(prev_ref);
                    if (sw == 4 && is_global) set_prefill_attn_interleaved(prev_il);
                    if (sw == 4 && !is_global) set_local_prefill_staged_override(-1);
                    const bool want_inline =
                        sw == 0 && rows > 8 && KVH % 2 == 0 && DREL == 16 && REXT % 8 == 0 && proj_off == 0 && scratch_off == 0 &&
                        static_cast<size_t>(KVH) * 256 <= static_cast<size_t>(H) * REXT * 2 && (is_global || WIN >= 64);
                    if ((c1 - c0) != (want_inline ? 1u : 0u) || (want_inline && k1 - k0 != 1u)) {
                        std::fprintf(stderr, "rel inline routing error: global=%d H=%d KVH=%d rows=%d pos0=%d WIN=%d REXT=%d DREL=%d "
                                             "proj_off=%zu scratch_off=%zu sw=%d: inline launches %llu, expected %d\n",
                                     is_global, H, KVH, rows, pos0, WIN, REXT, DREL, proj_off, scratch_off, sw,
                                     static_cast<unsigned long long>(c1 - c0), want_inline ? 1 : 0);
                        return 1;
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<__nv_bfloat16> a(on), b(on), c(on);
                    if (download(a, d_ref) || download(b, d_new)) return 1;
                    if (with_ref && download(c, d_ref2)) return 1;
                    if (!bits_equal(a, b, on) || (with_ref && !bits_equal(c, b, on))) {
                        std::fprintf(stderr, "rel inline mismatch: global=%d H=%d KVH=%d rows=%d pos0=%d WIN=%d REXT=%d DREL=%d NV=%d "
                                             "visit=%d clip=%.1f sw=%d inline=%d\n",
                                     is_global, H, KVH, rows, pos0, WIN, REXT, DREL, NV, visit, rel_clip, sw, want_inline ? 1 : 0);
                        return 1;
                    }
                    inline_cases += want_inline ? 1 : 0;
                    cudaFree(d_q); cudaFree(d_qs); cudaFree(d_rr); cudaFree(d_rs); cudaFree(d_rp); cudaFree(d_sink); cudaFree(d_gate);
                    cudaFree(d_tab); cudaFree(d_scr); cudaFree(d_ref); cudaFree(d_new); cudaFree(d_ref2);
                    cudaFree(d_kv); cudaFree(d_chunk); cudaFree(d_bt);
                    if (d_host) cudaFree(d_host);
                }
            }
        }
    }
    set_prefill_rel_inline_override(-1);
    CHECK(inline_cases > 80 && cases - inline_cases > 60 && ref_cases > 40);
    std::printf("[PASS] relative bias in the prefill attention kernels bit-identical to the rel table path (%d in-kernel cases, %d table cases, %d also against the reference kernels)\n",
                inline_cases, cases - inline_cases, ref_cases);
    return 0;
}

// MoE prefill (sm_89 NVFP4 and NF3): the table-decode kernels against the reference decode
// (set_prefill_reference_kernels(true)), bit for bit, for W13 + SwiGLU and W2. N is not a multiple of 64 and K is
// not a multiple of 128, so partial CTAs and the short last k-stage are covered; the row counts give items with
// 1..64 rows and experts with more than one item. The scale bytes are all finite E4M3 codes (both signs, zero,
// subnormal, up to 2^8 * 1.75) and the NF3 outer scales have both signs; the NaN codes 0x7F / 0xFF are left out
// because the table decode is bit-identical only for finite scales.
// The default selection is the wide kernel (256 threads, two 64-column groups; N = 320 and N = 288 give a last block
// with one group only and with a partial group). It is compared with the reference, with the 128-thread table-decode
// kernel (set_moe_prefill_wide(0)) and with the transposed-tile kernel; the INK4060_MOE_PF_WIDE switch is checked.
// The wide kernel runs with the one-pair decode (mask bit 2 clear) and with the two-pair decode (bit 2 set, the
// default); bit 2 without the format bit of the launcher must not select the wide kernel.
static void set_env_moe_pf_wide(const char* v) {
#ifdef _WIN32
    _putenv_s("INK4060_MOE_PF_WIDE", v ? v : "");
#else
    if (v) setenv("INK4060_MOE_PF_WIDE", v, 1);
    else unsetenv("INK4060_MOE_PF_WIDE");
#endif
}

static int test_moe_prefill_lut_bit_identity(cudaStream_t stream) {
    // the wide kernel is used on compute capability 8.9 only
    int cc_major = 0, cc_minor = 0, cc_dev = 0;
    CUDA_CHECK(cudaGetDevice(&cc_dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cc_dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, cc_dev));
    const bool wide_arch = cc_major == 8 && cc_minor == 9;
    if (wide_arch) {
        // switch: environment value (bit 0 = NF3, bit 1 = NVFP4, bit 2 = two-pair decode), setter, default, master switch
        const int prev = set_moe_prefill_wide(-1);
        set_env_moe_pf_wide("2");
        CHECK(set_moe_prefill_wide(1) == 2);
        CHECK(set_moe_prefill_wide(-1) == 1);
        set_env_moe_pf_wide("13");                  // only bits 0..2 count
        CHECK(set_moe_prefill_wide(15) == 5);
        CHECK(set_moe_prefill_wide(-1) == 7);
        set_env_moe_pf_wide(nullptr);
        CHECK(set_moe_prefill_wide(-1) == 7);       // default
        set_reference_kernels_override(1);
        CHECK(set_moe_prefill_wide(-1) == 0);
        set_reference_kernels_override(-1);
        CHECK(set_moe_prefill_wide(prev) == 7);
    }
    Rng rng;
    // Shapes. A: K 288 / 160 (short last k stage, byte-wise stage loads), N 320 / 288. B and C: K 256 (the vector
    // stage loads that the production K 2304 / 1152 use), N 448 and 352 (last block with a second column group that
    // is on and not full), 20 experts, and the wide-kernel mask bits one at a time.
    struct Cfg { int E, KTOP, C, M; int rows[4]; bool one_bit; };
    const Cfg cfgs[] = {{12, 4, 288, 160, {9, 40, 130, 300}, false}, {20, 4, 256, 224, {9, 100, 125, 150}, true},
                        {20, 4, 352, 256, {9, 100, 125, 150}, true}};
    size_t tr_tiles = 0, tr_after_full = 0, wide_rem = 0, mt_class[4] = {0, 0, 0, 0};
    for (const Cfg& cfg : cfgs) {
    const int E = cfg.E, KTOP = cfg.KTOP, C = cfg.C, M = cfg.M;
    auto rand_bytes = [&](size_t n, uint8_t mask) {
        std::vector<uint8_t> v(n);
        for (auto& b : v) b = static_cast<uint8_t>(rng.next_u32() >> 11) & mask;
        return v;
    };
    auto finite_scales = [](std::vector<uint8_t>& v) {
        for (auto& b : v) {
            if ((b & 0x7f) == 0x7f) b ^= 1;
        }
    };
    auto rand_u32 = [&](size_t n) {
        std::vector<uint32_t> v(n);
        for (auto& w : v) w = rng.next_u32() ^ (rng.next_u32() << 13);
        return v;
    };
    // NVFP4: W13 [E][2M][C], W2 [E][C][M]; 4-bit codes, one E4M3 scale per 16 weights
    auto c13 = rand_bytes(static_cast<size_t>(E) * 2 * M * (C / 2), 0xff);
    auto s13 = rand_bytes(static_cast<size_t>(E) * 2 * M * (C / 16), 0xff);
    finite_scales(s13);
    auto c2 = rand_bytes(static_cast<size_t>(E) * C * (M / 2), 0xff);
    auto s2 = rand_bytes(static_cast<size_t>(E) * C * (M / 16), 0xff);
    finite_scales(s2);
    std::vector<float> amax(E), den(1, 37.0f), outer(E);
    for (int e = 0; e < E; ++e) {
        amax[e] = h_bf_round(rng.next_f32(0.05f, 0.4f));
        outer[e] = ((e & 1) ? -1.0f : 1.0f) * rng.next_f32(0.0001f, 0.002f);
    }
    // NF3: lo2 2 words, hi1 1 word and 1 scale byte per 32 weights
    auto l13 = rand_u32(static_cast<size_t>(E) * 2 * M * (C / 32) * 2);
    auto h13 = rand_u32(static_cast<size_t>(E) * 2 * M * (C / 32));
    auto n13 = rand_bytes(static_cast<size_t>(E) * 2 * M * (C / 32), 0xff);
    finite_scales(n13);
    auto l2 = rand_u32(static_cast<size_t>(E) * C * (M / 32) * 2);
    auto h2 = rand_u32(static_cast<size_t>(E) * C * (M / 32));
    auto n2 = rand_bytes(static_cast<size_t>(E) * C * (M / 32), 0xff);
    finite_scales(n2);
    uint8_t *d_c13, *d_s13, *d_c2, *d_s2, *d_n13, *d_n2;
    uint32_t *d_l13, *d_h13, *d_l2, *d_h2;
    float *d_amax, *d_den, *d_outer;
    if (upload(&d_c13, c13) || upload(&d_s13, s13) || upload(&d_c2, c2) || upload(&d_s2, s2) ||
        upload(&d_n13, n13) || upload(&d_n2, n2) || upload(&d_l13, l13) || upload(&d_h13, h13) ||
        upload(&d_l2, l2) || upload(&d_h2, h2) || upload(&d_amax, amax) || upload(&d_den, den) ||
        upload(&d_outer, outer)) return 1;
    // v: 0 = reference decode, 1 = wide kernel with the one-pair decode, 2 = table decode with the transposed
    // remainder tile, 3 = 128-thread table decode (wide kernel off), 4 = wide kernel with the two-pair decode (default)
    for (int rows : cfg.rows) {
        const int pairs = rows * KTOP;
        std::vector<int32_t> pick(pairs);
        for (int r = 0; r < rows; ++r) {
            // distinct ascending experts per row; rows >= 130 put most rows on experts 0..3 (items of 64 rows)
            std::vector<int> ids(E);
            for (int i = 0; i < E; ++i) ids[i] = i;
            if (rows < 130 || (r % 5) == 0) {
                for (int i = E; i > 1; --i) std::swap(ids[i - 1], ids[rng.next_u32() % i]);
            }
            std::sort(ids.begin(), ids.begin() + KTOP);
            for (int k = 0; k < KTOP; ++k) pick[static_cast<size_t>(r) * KTOP + k] = ids[k];
        }
        std::vector<__nv_bfloat16> x(static_cast<size_t>(rows) * C);
        for (auto& v : x) v = h_f32_to_bf16(rng.next_f32(-2.0f, 2.0f));
        const int max_items = std::min(pairs, (pairs + 63) / 64 + E);
        int32_t *d_pick, *d_items, *d_members, *d_cnt;
        __nv_bfloat16 *d_x, *d_act[5], *d_w2[5];
        if (upload(&d_pick, pick) || upload(&d_x, x)) return 1;
        CUDA_CHECK(cudaMalloc(&d_items, static_cast<size_t>(max_items) * 3 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_members, static_cast<size_t>(pairs) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int32_t)));
        const size_t act_n = static_cast<size_t>(pairs) * M, w2_n = static_cast<size_t>(pairs) * C;
        for (int v = 0; v < 5; ++v) {
            CUDA_CHECK(cudaMalloc(&d_act[v], act_n * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_w2[v], w2_n * sizeof(__nv_bfloat16)));
        }
        launch_moe_plan(d_pick, d_items, d_members, d_cnt, rows, KTOP, E, 64, stream);
        {
            // the plan must have items for each remainder class of the transposed tile
            CUDA_CHECK(cudaStreamSynchronize(stream));
            int32_t n_items = 0;
            CUDA_CHECK(cudaMemcpy(&n_items, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
            std::vector<int32_t> h_items(static_cast<size_t>(n_items) * 3);
            if (download(h_items, d_items)) return 1;
            for (int32_t i = 0; i < n_items; ++i) {
                const int cnt = h_items[static_cast<size_t>(i) * 3 + 2], rem = cnt & 15;
                if (rem >= 1 && rem <= 8) { ++tr_tiles; tr_after_full += (cnt >= 16) ? 1 : 0; }
                if (rem > 8) ++wide_rem;
                ++mt_class[(cnt - 1) / 16];
            }
        }
        for (int nf3 = 0; nf3 < 2; ++nf3) {
            {
                // master switch: no table-decode, no wide and no transposed kernel, also with the masks set
                const int tr_before = set_moe_prefill_transposed(3);
                const int wide_before = set_moe_prefill_wide(7);
                set_reference_kernels_override(1);
                const uint64_t lut0 = prefill_lut_moe_launches(), tr0 = prefill_tr_moe_launches();
                const uint64_t wd0 = prefill_wide_moe_launches(), d40 = prefill_dec4_moe_launches();
                if (nf3) {
                    launch_moe_nf3_w13_swiglu_prefill(d_x, d_items, d_cnt, d_members, d_l13, d_h13, d_n13, d_outer,
                                                      d_act[1], max_items, KTOP, M, C, 6.0f, 9.0f, stream);
                    launch_moe_nf3_w2_prefill(d_act[1], d_items, d_cnt, d_members, d_l2, d_h2, d_n2, d_outer,
                                              d_w2[1], max_items, C, M, stream);
                } else {
                    launch_moe_nvfp4_w13_swiglu_prefill(d_x, d_items, d_cnt, d_members, d_c13, d_s13, d_amax, d_den,
                                                        d_act[1], max_items, KTOP, M, C, 6.0f, 9.0f, stream);
                    launch_moe_nvfp4_w2_prefill(d_act[1], d_items, d_cnt, d_members, d_c2, d_s2, d_amax, d_den,
                                                d_w2[1], max_items, C, M, stream);
                }
                const uint64_t lut1 = prefill_lut_moe_launches(), tr1 = prefill_tr_moe_launches();
                const uint64_t wd1 = prefill_wide_moe_launches(), d41 = prefill_dec4_moe_launches();
                set_reference_kernels_override(-1);
                set_moe_prefill_transposed(tr_before);
                set_moe_prefill_wide(wide_before);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CHECK(lut1 == lut0 && tr1 == tr0 && wd1 == wd0 && d41 == d40);
            }
            for (int v = 0; v < 5; ++v) {
                CUDA_CHECK(cudaMemset(d_act[v], 0xa5 + 0x11 * v, act_n * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMemset(d_w2[v], 0xa5 + 0x11 * v, w2_n * sizeof(__nv_bfloat16)));
                const bool prev_sel = set_prefill_reference_kernels(v == 0);
                const int prev_tr = set_moe_prefill_transposed(v == 2 ? 3 : 0);
                // one_bit: v 1 and 4 set only the format bit of this launcher, v 3 sets the bit of the other format
                // and the decode bit; v 4 adds the decode bit (bit 2)
                const int own_bit = nf3 ? 1 : 2;
                int wide_mask = cfg.one_bit ? (v == 3 ? ((3 ^ own_bit) | 4) : own_bit) : (v == 3 ? 0 : 3);
                if (v == 4) wide_mask |= 4;
                const int prev_wide = set_moe_prefill_wide(wide_mask);
                const uint64_t lut0 = prefill_lut_moe_launches();
                const uint64_t tr0 = prefill_tr_moe_launches();
                const uint64_t wd0 = prefill_wide_moe_launches();
                const uint64_t d40 = prefill_dec4_moe_launches();
                if (nf3) {
                    launch_moe_nf3_w13_swiglu_prefill(d_x, d_items, d_cnt, d_members, d_l13, d_h13, d_n13, d_outer,
                                                      d_act[v], max_items, KTOP, M, C, 6.0f, 9.0f, stream);
                    launch_moe_nf3_w2_prefill(d_act[v], d_items, d_cnt, d_members, d_l2, d_h2, d_n2, d_outer,
                                              d_w2[v], max_items, C, M, stream);
                } else {
                    launch_moe_nvfp4_w13_swiglu_prefill(d_x, d_items, d_cnt, d_members, d_c13, d_s13, d_amax, d_den,
                                                        d_act[v], max_items, KTOP, M, C, 6.0f, 9.0f, stream);
                    launch_moe_nvfp4_w2_prefill(d_act[v], d_items, d_cnt, d_members, d_c2, d_s2, d_amax, d_den,
                                                d_w2[v], max_items, C, M, stream);
                }
                set_prefill_reference_kernels(prev_sel);
                set_moe_prefill_transposed(prev_tr);
                set_moe_prefill_wide(prev_wide);
                // routing: the wide kernel runs with the default selection only (not with the reference selection,
                // not with the transposed tile, not with its mask at 0); W13 and W2 use the table-decode kernels with the default selection only (the NVFP4
                // launchers have another path on compute capability 12.x, so that case is not checked there)
                const uint64_t lut_n = prefill_lut_moe_launches() - lut0;
                const uint64_t tr_n = prefill_tr_moe_launches() - tr0;
                const uint64_t wd_n = prefill_wide_moe_launches() - wd0;
                const uint64_t d4_n = prefill_dec4_moe_launches() - d40;
                if (nf3 || cc_major < 12) {
                    CHECK(lut_n == (v == 0 ? 0u : 2u));
                    CHECK(tr_n == (v == 2 ? 2u : 0u));
                    CHECK(wd_n == (((v == 1 || v == 4) && wide_arch) ? 2u : 0u));
                    CHECK(d4_n == ((v == 4 && wide_arch) ? 2u : 0u));
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> a0(act_n), a1(act_n), a2(act_n), a3(act_n), a4(act_n);
            std::vector<__nv_bfloat16> w0(w2_n), w1(w2_n), w2(w2_n), w3(w2_n), w4(w2_n);
            if (download(a0, d_act[0]) || download(a1, d_act[1]) || download(a2, d_act[2]) || download(a3, d_act[3]) ||
                download(a4, d_act[4]) || download(w0, d_w2[0]) || download(w1, d_w2[1]) || download(w2, d_w2[2]) ||
                download(w3, d_w2[3]) || download(w4, d_w2[4])) return 1;
            size_t live = 0;
            for (size_t i = 0; i < w2_n; ++i) live += (h_bf16_to_f32(w0[i]) != 0.0f) ? 1 : 0;
            CHECK(live > w2_n / 2);  // the outputs are real values, not a skipped launch
            if (!bits_equal(a0, a1, act_n) || !bits_equal(w0, w1, w2_n) || !bits_equal(a0, a2, act_n) ||
                !bits_equal(w0, w2, w2_n) || !bits_equal(a0, a3, act_n) || !bits_equal(w0, w3, w2_n) ||
                !bits_equal(a0, a4, act_n) || !bits_equal(w0, w4, w2_n)) {
                std::fprintf(stderr, "MoE prefill mismatch: nf3=%d rows=%d C=%d M=%d\n", nf3, rows, C, M);
                return 1;
            }
        }
        cudaFree(d_pick); cudaFree(d_x); cudaFree(d_items); cudaFree(d_members); cudaFree(d_cnt);
        for (int v = 0; v < 5; ++v) { cudaFree(d_act[v]); cudaFree(d_w2[v]); }
    }
    cudaFree(d_c13); cudaFree(d_s13); cudaFree(d_c2); cudaFree(d_s2); cudaFree(d_n13); cudaFree(d_n2);
    cudaFree(d_l13); cudaFree(d_h13); cudaFree(d_l2); cudaFree(d_h2); cudaFree(d_amax); cudaFree(d_den); cudaFree(d_outer);
    }
    CHECK(tr_tiles > 0 && tr_after_full > 0 && wide_rem > 0);
    CHECK(mt_class[0] > 0 && mt_class[1] > 0 && mt_class[2] > 0 && mt_class[3] > 0);   // items of 1..16, 17..32, 33..48, 49..64 rows
    std::printf("[PASS] MoE prefill wide kernel (one-pair and two-pair decode), table decode and transposed remainder tile (NVFP4 + NF3, W13 + W2) bit-identical to the reference decode\n");
    return 0;
}

// Wide-tile Q6 prefill GEMM (P4 / P5) vs the 64x64-tile kernel: same output bits (bf16 and fp32) for production
// shapes, tails, odd row counts and edge scales (negative, +-0, half subnormal, large: the reference-arithmetic
// fallback of the decode); grouped launch vs separate launches; the switches and the launch guards.
struct Q6Mat {
    int N, K;
    uint8_t *lo, *hi;
    __half* sc;
};
static int q6_make(Rng& rng, int N, int K, Q6Mat& m) {
    m = Q6Mat{N, K, nullptr, nullptr, nullptr};
    const size_t p = static_cast<size_t>(N) * K;
    std::vector<uint8_t> lo(p / 2), hi(p / 4);
    std::vector<__half> sc(p / 32);
    for (auto& b : lo) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& b : hi) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& v : sc) {
        const uint32_t r = rng.next_u32() & 63u;
        float f = rng.next_f32(0.001f, 0.02f);
        if (r == 0) f = -f;
        else if (r == 1) f = 0.0f;
        else if (r == 2) f = -0.0f;
        else if (r == 3) f = 3.0e-7f;
        else if (r == 4) f = 6.0e4f;
        else if (r == 5) f = -3.0e-7f;
        v = __float2half(f);
        if (r == 6) v = __ushort_as_half(0x7C00);   // +inf
        if (r == 7) v = __ushort_as_half(0x7E00);   // NaN
    }
    CUDA_CHECK(cudaMalloc(&m.lo, lo.size()));
    CUDA_CHECK(cudaMalloc(&m.hi, hi.size()));
    CUDA_CHECK(cudaMalloc(&m.sc, sc.size() * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(m.lo, lo.data(), lo.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(m.hi, hi.data(), hi.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(m.sc, sc.data(), sc.size() * sizeof(__half), cudaMemcpyHostToDevice));
    return 0;
}
static int q6_make_x(Rng& rng, int rows, int K, __nv_bfloat16*& d) {
    std::vector<__nv_bfloat16> x(static_cast<size_t>(rows) * K);
    for (auto& v : x) {
        const uint32_t r = rng.next_u32() % 97u;
        v = h_f32_to_bf16(r == 0 ? 0.0f : (r == 1 ? -0.0f : (r == 2 ? 3.0e38f : rng.next_f32(-2.0f, 2.0f))));
        if (rng.next_u32() % 20011u == 0) v = h_f32_to_bf16(std::numeric_limits<float>::quiet_NaN());
    }
    CUDA_CHECK(cudaMalloc(&d, x.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d, x.data(), x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    return 0;
}
// Runs fn into (ob, of) after filling both with 0x5a and returns the host copies of the first n elements.
template <typename Fn>
static int q6_run(Fn fn, __nv_bfloat16* ob, float* of, size_t n, std::vector<uint16_t>& hb, std::vector<uint32_t>& hf,
                   cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(ob, 0x5a, n * 2, stream));
    if (of) CUDA_CHECK(cudaMemsetAsync(of, 0x5a, n * 4, stream));
    fn();
    hb.resize(n);
    hf.assign(n, 0u);
    CUDA_CHECK(cudaMemcpyAsync(hb.data(), ob, n * 2, cudaMemcpyDeviceToHost, stream));
    if (of) CUDA_CHECK(cudaMemcpyAsync(hf.data(), of, n * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return 0;
}

static int test_dense_pf_wide_bit_identity(cudaStream_t stream) {
    Rng rng;
    const int RMAX = 1024;
    // ---- single launches (launch_gemm_q6_g32_prefill, 64 x 128 tiles)
    struct Sh { int N, K; };
    const Sh shapes[] = {{3072, 2304}, {384, 2304}, {2304, 3072}, {1000, 2304}, {200, 576}, {72, 64}};
    const int rowsl[] = {17, 31, 100, 129, 200, 513, 1024};
    for (const Sh& s : shapes) {
        Q6Mat m;
        __nv_bfloat16* x;
        CHECK(q6_make(rng, s.N, s.K, m) == 0);
        CHECK(q6_make_x(rng, RMAX, s.K, x) == 0);
        const size_t ne = static_cast<size_t>(RMAX) * s.N;
        __nv_bfloat16* ob;
        float* of;
        CUDA_CHECK(cudaMalloc(&ob, ne * 2));
        CUDA_CHECK(cudaMalloc(&of, ne * 4));
        std::vector<uint16_t> rb, nb;
        std::vector<uint32_t> rf, nf;
        for (int rows : rowsl) {
            const size_t n = ne;   // whole buffer: nothing may be written past rows x N
            set_dense_pf_wide_override(0);
            const uint64_t c0 = dense_pf_wide_launches();
            CHECK(q6_run([&] { launch_gemm_q6_g32_prefill(x, m.lo, m.hi, m.sc, ob, of, rows, s.N, s.K, stream); }, ob, of, n, rb, rf, stream) == 0);
            CHECK(dense_pf_wide_launches() == c0);
            set_dense_pf_wide_override(1);
            CHECK(q6_run([&] { launch_gemm_q6_g32_prefill(x, m.lo, m.hi, m.sc, ob, of, rows, s.N, s.K, stream); }, ob, of, n, nb, nf, stream) == 0);
            CHECK(dense_pf_wide_launches() == c0 + 1);
            CHECK(rb == nb);
            CHECK(rf == nf);
            CHECK(q6_run([&] { launch_gemm_q6_g32_prefill(x, m.lo, m.hi, m.sc, ob, nullptr, rows, s.N, s.K, stream); }, ob, nullptr, n, nb, nf, stream) == 0);
            CHECK(rb == nb);   // bf16 only
        }
        cudaFree(ob); cudaFree(of); cudaFree(x); cudaFree(m.lo); cudaFree(m.hi); cudaFree(m.sc);
    }
    // ---- fallbacks to the 64x64-tile kernel: K % 64 != 0, misaligned scales, master switch
    {
        const int N = 256, K = 2336, rows = 40;
        Q6Mat m;
        __nv_bfloat16* x;
        CHECK(q6_make(rng, N, K, m) == 0);
        CHECK(q6_make_x(rng, rows, K, x) == 0);
        __nv_bfloat16* ob;
        CUDA_CHECK(cudaMalloc(&ob, static_cast<size_t>(rows) * N * 2));
        set_dense_pf_wide_override(1);
        const uint64_t c0 = dense_pf_wide_launches();
        launch_gemm_q6_g32_prefill(x, m.lo, m.hi, m.sc, ob, nullptr, rows, N, K, stream);   // K % 64 != 0
        // scales + 2 B; K 2240 = 70 groups so the 64x64-tile kernel reads the scales one by one (no 8 B loads)
        launch_gemm_q6_g32_prefill(x, m.lo, m.hi, m.sc + 1, ob, nullptr, rows, N, 2240, stream);
        set_reference_kernels_override(1);
        launch_gemm_q6_g32_prefill(x, m.lo, m.hi, m.sc, ob, nullptr, rows, N, K - 32, stream);
        set_reference_kernels_override(-1);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(dense_pf_wide_launches() == c0);
        cudaFree(ob); cudaFree(x); cudaFree(m.lo); cudaFree(m.hi); cudaFree(m.sc);
        // rows <= 16 that skip the m16 path (N > 16384) keep the 64x64-tile kernel
        Q6Mat big;
        __nv_bfloat16 *xb, *obb;
        CHECK(q6_make(rng, 16448, 2304, big) == 0);
        CHECK(q6_make_x(rng, 16, 2304, xb) == 0);
        CUDA_CHECK(cudaMalloc(&obb, static_cast<size_t>(16) * 16448 * 2));
        launch_gemm_q6_g32_prefill(xb, big.lo, big.hi, big.sc, obb, nullptr, 16, 16448, 2304, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(dense_pf_wide_launches() == c0);
        cudaFree(obb); cudaFree(xb); cudaFree(big.lo); cudaFree(big.hi); cudaFree(big.sc);
    }
    // ---- few rows with many columns (drafter gate / up: N 9216, 17..32 rows) keep the 64x64-tile kernel; 33 rows
    // and N below the limit use the wide kernel; the bits are the same on both sides of each limit
    {
        struct Fr { int N, rows; bool wide; };
        const Fr cases[] = {{9216, 17, false}, {9216, 32, false}, {9216, 33, true}, {8192, 32, false}, {8128, 32, true}, {3072, 32, true},
                            {16384, 32, false}, {16448, 32, true}};
        const int K = 2304;
        __nv_bfloat16* x;
        CHECK(q6_make_x(rng, 33, K, x) == 0);
        for (const Fr& c : cases) {
            Q6Mat m;
            CHECK(q6_make(rng, c.N, K, m) == 0);
            const size_t n = static_cast<size_t>(33) * c.N;
            __nv_bfloat16* ob;
            float* of;
            CUDA_CHECK(cudaMalloc(&ob, n * 2));
            CUDA_CHECK(cudaMalloc(&of, n * 4));
            std::vector<uint16_t> rb, nb;
            std::vector<uint32_t> rf, nf;
            set_dense_pf_wide_override(0);
            CHECK(q6_run([&] { launch_gemm_q6_g32_prefill(x, m.lo, m.hi, m.sc, ob, of, c.rows, c.N, K, stream); }, ob, of, n, rb, rf, stream) == 0);
            set_dense_pf_wide_override(1);
            const uint64_t c0 = dense_pf_wide_launches();
            CHECK(q6_run([&] { launch_gemm_q6_g32_prefill(x, m.lo, m.hi, m.sc, ob, of, c.rows, c.N, K, stream); }, ob, of, n, nb, nf, stream) == 0);
            CHECK(dense_pf_wide_launches() == c0 + (c.wide ? 1 : 0));
            CHECK(rb == nb);
            CHECK(rf == nf);
            cudaFree(ob); cudaFree(of); cudaFree(m.lo); cudaFree(m.hi); cudaFree(m.sc);
        }
        cudaFree(x);
    }
    // ---- grouped launch (q / k / v / rel / gate shapes, separate x for k and v) vs separate reference launches
    {
        const int K = 2304, NM = 5;
        const int Ns[NM] = {3072, 1000, 1024, 200, 3072};   // 1000 / 200: partial 128-column tiles
        Q6Mat m[NM];
        __nv_bfloat16* xs[3];
        for (int i = 0; i < NM; ++i) CHECK(q6_make(rng, Ns[i], K, m[i]) == 0);
        for (auto& p : xs) CHECK(q6_make_x(rng, RMAX, K, p) == 0);
        const int xi[NM] = {0, 1, 2, 0, 0};
        __nv_bfloat16* ob[NM];
        float* of[NM];
        for (int i = 0; i < NM; ++i) {
            CUDA_CHECK(cudaMalloc(&ob[i], static_cast<size_t>(RMAX) * Ns[i] * 2));
            CUDA_CHECK(cudaMalloc(&of[i], static_cast<size_t>(RMAX) * Ns[i] * 4));
        }
        Q6LinearDesc d[NM];
        for (int i = 0; i < NM; ++i) d[i] = Q6LinearDesc{xs[xi[i]], m[i].lo, m[i].hi, m[i].sc, ob[i], of[i], Ns[i]};
        for (int rows : {17, 100, 777, 1024}) {
            std::vector<std::vector<uint16_t>> rb(NM), nb(NM);
            std::vector<std::vector<uint32_t>> rf(NM), nf(NM);
            set_dense_pf_wide_override(0);
            for (int i = 0; i < NM; ++i) {
                const size_t n = static_cast<size_t>(rows) * Ns[i];
                CHECK(q6_run([&] { launch_gemm_q6_g32_prefill(d[i].x, d[i].lo4, d[i].hi2, d[i].scales, ob[i], of[i], rows, Ns[i], K, stream); },
                       ob[i], of[i], n, rb[i], rf[i], stream) == 0);
            }
            CHECK(!launch_gemm_q6_g32_prefill_group(d, NM, rows, K, stream));   // switch off
            set_dense_pf_wide_override(1);
            for (int i = 0; i < NM; ++i) {
                CUDA_CHECK(cudaMemsetAsync(ob[i], 0x5a, static_cast<size_t>(rows) * Ns[i] * 2, stream));
                CUDA_CHECK(cudaMemsetAsync(of[i], 0x5a, static_cast<size_t>(rows) * Ns[i] * 4, stream));
            }
            const uint64_t c0 = dense_pf_wide_launches();
            CHECK(launch_gemm_q6_g32_prefill_group(d, NM, rows, K, stream));
            CHECK(dense_pf_wide_launches() == c0 + 1);
            for (int i = 0; i < NM; ++i) {
                const size_t n = static_cast<size_t>(rows) * Ns[i];
                nb[i].resize(n);
                nf[i].resize(n);
                CUDA_CHECK(cudaMemcpyAsync(nb[i].data(), ob[i], n * 2, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(nf[i].data(), of[i], n * 4, cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int i = 0; i < NM; ++i) {
                CHECK(rb[i] == nb[i]);
                CHECK(rf[i] == nf[i]);
            }
        }
        // guards: rows <= 16, n out of range, K % 64 != 0, misaligned pointer, master switch
        CHECK(!launch_gemm_q6_g32_prefill_group(d, NM, 16, K, stream));
        CHECK(!launch_gemm_q6_g32_prefill_group(d, 0, 100, K, stream));
        CHECK(!launch_gemm_q6_g32_prefill_group(d, kQ6GroupMax + 1, 100, K, stream));
        CHECK(!launch_gemm_q6_g32_prefill_group(d, NM, 100, K - 32, stream));
        Q6LinearDesc bad[NM];
        for (int i = 0; i < NM; ++i) bad[i] = d[i];
        bad[3].hi2 = d[3].hi2 + 8;
        CHECK(!launch_gemm_q6_g32_prefill_group(bad, NM, 100, K, stream));
        bad[3] = d[3];
        bad[3].N = 0;
        CHECK(!launch_gemm_q6_g32_prefill_group(bad, NM, 100, K, stream));
        set_reference_kernels_override(1);
        CHECK(!launch_gemm_q6_g32_prefill_group(d, NM, 100, K, stream));
        set_reference_kernels_override(-1);
        set_dense_pf_wide_override(-1);   // environment (default on)
        CHECK(launch_gemm_q6_g32_prefill_group(d, NM, 100, K, stream) == (std::getenv("INK4060_DENSE_PF") == nullptr ||
                                                                          std::getenv("INK4060_DENSE_PF")[0] != '0'));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int i = 0; i < NM; ++i) { cudaFree(ob[i]); cudaFree(of[i]); cudaFree(m[i].lo); cudaFree(m[i].hi); cudaFree(m[i].sc); }
        for (auto p : xs) cudaFree(p);
    }
    std::printf("dense_pf_wide bit identity: PASS\n");
    return 0;
}

int main() {
    cudaStream_t stream;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    double nv13 = 0, nv2 = 0, nf13 = 0, nf2 = 0, attn4k = 0, attn16k = 0, q6_wq = 0;
    if (test_and_bench_nvfp4_moe(stream, ev0, ev1, nv13, nv2) != 0) return 1;
    if (test_and_bench_nf3_moe(stream, ev0, ev1, nf13, nf2) != 0) return 1;
    if (test_and_bench_q6_q8_dense(stream, ev0, ev1, q6_wq) != 0) return 1;
    if (test_and_bench_paged_attn_k8v4(stream, ev0, ev1, attn4k, attn16k) != 0) return 1;
    if (test_sconv(stream) != 0) return 1;
    if (test_mxfp8_moe_and_q8_dequant(stream) != 0) return 1;
    if (test_k4v4_and_tc_prefill_tiered(stream) != 0) return 1;
    if (test_vision_kernels_vs_cpu(stream) != 0) return 1;
    if (test_dspark_markov_q8_top1(stream) != 0) return 1;
    if (test_small_m_bit_identity(stream) != 0) return 1;
    if (test_q6_m16_group(stream) != 0) return 1;
    if (test_multi_stream_fusion_bit_identity(stream) != 0) return 1;
    if (test_global_k3v3_staged_prefill_bit_identity(stream) != 0) return 1;
    if (test_global_k3v3_prefill_tail_split_bit_identity(stream) != 0) return 1;
    if (test_local_staged_prefill_bit_identity(stream) != 0) return 1;
    if (test_prefill_rel_inline_bit_identity(stream) != 0) return 1;
    if (test_moe_prefill_lut_bit_identity(stream) != 0) return 1;
    if (test_dense_pf_wide_bit_identity(stream) != 0) return 1;

    // Projected 48-visit plain decode latency (WITHOUT DSpark!) from real measured sm_89 kernels
    const double core_moe_ms = 36.0 * (nv13 + nv2) * 1e-3;
    const double outer_moe_ms = 12.0 * (nf13 + nf2) * 1e-3;
    // Dense attention per visit has 13824/3072 = 4.5x wq_du weight volume
    const double dense_attn_ms = 48.0 * (q6_wq * 4.5) * 1e-3;
    // Unembed (200058/3072 = 65.1x wq_du)
    const double unembed_ms = (q6_wq * 65.1) * 1e-3;
    const double attn_4k_ms = 8.0 * attn4k * 1e-3;
    const double total_plain_ms = core_moe_ms + outer_moe_ms + dense_attn_ms + unembed_ms + attn_4k_ms;

    std::printf("\n=== STEP 3 KERNEL BASELINE PROJECTION (RTX 4060 Ti sm_89, NO DSpark yet) ===\n");
    std::printf("36x Loop-Core NVFP4 MoE : %5.2f ms\n", core_moe_ms);
    std::printf("12x Outer NF3_G32 MoE   : %5.2f ms\n", outer_moe_ms);
    std::printf("48x Dense Q6 Attention  : %5.2f ms\n", dense_attn_ms);
    std::printf(" 1x Unembed Q6 LM-Head  : %5.2f ms\n", unembed_ms);
    std::printf(" 8x Global PagedAttn 4K : %5.2f ms\n", attn_4k_ms);
    std::printf("TOTAL Plain Decode Est  : %5.2f ms/tok => %.1f tok/s (BEFORE DSpark Block-8 2-3x boost!)\n",
                total_plain_ms, 1000.0 / total_plain_ms);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
    return 0;
}

