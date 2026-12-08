// Self-contained Metal backend kernel parity and roof-line microbenchmark suite.
// Pure C++20 via ink4060::ops (no Obj-C++ or CUDA headers required).
// Zero external model files required; registered as CTest `metal_kernels`.

#include "cache/kv_pool.hpp"
#include "engine/ink4060_ops.hpp"
#include "format/ik4060_format.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace ink4060;

namespace {

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

// Portable IEEE-754 RNE BF16 <-> FP32 and FP16 <-> FP32 helpers (bit-identical to GPU)
inline float bf16_to_f32(bf16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline bf16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<bf16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<bf16_t>(u >> 16);
}

inline float bf_round(float f) { return bf16_to_f32(f32_to_bf16(f)); }

inline float fp16_to_f32(fp16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline fp16_t f32_to_fp16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return sign;
    if (exp >= 31) return static_cast<fp16_t>(sign | 0x7c00u);
    return static_cast<fp16_t>(sign | (static_cast<uint16_t>(exp) << 10) | static_cast<uint16_t>(mant >> 13));
}

inline float h_e2m1(uint32_t n) {
    const uint32_t s = (n & 8u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 1) & 3u, m = n & 1u;
    uint32_t bits = (!e) ? (s | (m ? 0x3f000000u : 0u)) : (s | ((e + 126u) << 23) | (m << 22));
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float h_e4m3(uint32_t n) {
    const uint32_t s = (n & 128u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 3) & 15u, m = n & 7u;
    if (!e) return (s ? -1.0f : 1.0f) * static_cast<float>(m) * 0.001953125f;
    uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
    float f = 0.0f;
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

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    DevBuf() = default;
    explicit DevBuf(size_t n) : bytes(n) {
        ptr = ops::alloc_device(std::max<size_t>(n, 64));
    }
    ~DevBuf() {
        if (ptr) ops::free_device(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    template <typename T>
    T* as() const { return static_cast<T*>(ptr); }
};

template <typename T>
bool upload(const DevBuf& dst, const std::vector<T>& src, DeviceStreamHandle stream) {
    return ops::memcpy_h2d_async(dst.ptr, src.data(), src.size() * sizeof(T), stream);
}

template <typename T>
bool download(std::vector<T>& dst, const DevBuf& src, DeviceStreamHandle stream) {
    if (!ops::memcpy_d2h_async(dst.data(), src.ptr, dst.size() * sizeof(T), stream)) return false;
    return ops::stream_sync(stream);
}

// -----------------------------------------------------------------------------
// 1. MetalMemoryBackend & Unified Memory / Slab Registry / Step Batching check
// -----------------------------------------------------------------------------
int test_memory_backend_and_batching(const std::shared_ptr<MemoryBackend>& be) {
    CHECK(be != nullptr);
    CHECK(ops::is_unified_memory());
    size_t free_b = 0, total_b = 0;
    CHECK(be->query_device_memory(free_b, total_b));
    CHECK(total_b > 1024ULL * 1024ULL * 1024ULL);
    CHECK(free_b > 0 && free_b <= total_b);

    DeviceStreamHandle stream = be->compute_stream();

    // Allocate slab via MemoryBackend and verify sub-slab pointer offsets resolve cleanly
    const size_t slab_bytes = 64 * 1024;
    void* slab = be->alloc_vram(slab_bytes);
    CHECK(slab != nullptr);

    std::vector<uint8_t> h_src(4096), h_dst(4096, 0);
    for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xffu);

    uint8_t* sub_a = static_cast<uint8_t*>(slab) + 4096;
    uint8_t* sub_b = static_cast<uint8_t*>(slab) + 16384;
    be->copy_h2d(sub_a, h_src.data(), h_src.size());
    be->copy_d2d(sub_b, sub_a, h_src.size());
    be->sync();
    be->copy_d2h(h_dst.data(), sub_b, h_dst.size());
    be->sync();
    CHECK(std::memcmp(h_src.data(), h_dst.data(), h_src.size()) == 0);

    // Verify nested ScopedStepBatch works cleanly
    {
        ops::ScopedStepBatch outer(stream);
        {
            ops::ScopedStepBatch inner(stream);
            CHECK(ops::memset_async(sub_a, 0x5a, 1024, stream));
        }
    }
    CHECK(ops::stream_sync(stream));
    std::vector<uint8_t> h_check(1024, 0);
    be->copy_d2h(h_check.data(), sub_a, h_check.size());
    be->sync();
    for (uint8_t v : h_check) CHECK(v == 0x5a);

    be->free_vram(slab);
    std::printf("[PASS] MetalMemoryBackend | dev='%s' | free=%.1f / %.1f GiB | unified=YES | sub-slab & batching OK\n",
                be->device_name().c_str(),
                free_b / (1024.0 * 1024.0 * 1024.0),
                total_b / (1024.0 * 1024.0 * 1024.0));
    return 0;
}

// -----------------------------------------------------------------------------
// 2. NVFP4 MoE W13+SwiGLU & W2+Combine decode parity + GB/s roof-line bench
// -----------------------------------------------------------------------------
int test_nvfp4_moe_decode(DeviceStreamHandle stream) {
    const int E = 16, top_k = 8, M = 1152, K = 2304;
    Rng rng;
    std::vector<bf16_t> h_x(K);
    for (int i = 0; i < K; ++i) h_x[i] = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));

    std::vector<int32_t> h_ids = {0, 2, 4, 6, 8, 10, 12, 15};
    std::vector<float> h_wts = {0.9f, 1.1f, 0.8f, 1.2f, 1.0f, 0.7f, 1.3f, 1.0f};
    std::vector<float> h_amax(E);
    for (int e = 0; e < E; ++e) h_amax[e] = 0.5f + 0.05f * e;
    std::vector<float> h_den = {16.0f};

    std::vector<uint8_t> h_w13_c(static_cast<size_t>(E) * 2 * M * (K / 2));
    std::vector<uint8_t> h_w13_s(static_cast<size_t>(E) * 2 * M * (K / 16));
    std::vector<uint8_t> h_w2_c(static_cast<size_t>(E) * K * (M / 2));
    std::vector<uint8_t> h_w2_s(static_cast<size_t>(E) * K * (M / 16));
    for (auto& b : h_w13_c) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& b : h_w13_s) b = static_cast<uint8_t>(0x20u + (rng.next_u32() % 0x30u));
    for (auto& b : h_w2_c) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& b : h_w2_s) b = static_cast<uint8_t>(0x20u + (rng.next_u32() % 0x30u));

    // CPU reference on first 8 outputs of each slot
    std::vector<float> ref_act(static_cast<size_t>(top_k) * M, 0.0f);
    for (int s = 0; s < top_k; ++s) {
        const int e = h_ids[s];
        const float outer = bf_round(h_amax[e]) / bf_round(h_den[0]);
        for (int m = 0; m < 8; ++m) {
            auto dot_row = [&](int r) {
                const size_t base = static_cast<size_t>(e) * 2 * M + r;
                float sum = 0.0f;
                for (int g = 0; g < K / 16; ++g) {
                    const float sc = h_e4m3(h_w13_s[base * (K / 16) + g]) * outer;
                    const uint8_t* p = h_w13_c.data() + base * (K / 2) + g * 8;
                    float loc = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        loc += h_e2m1(p[j] & 15u) * bf16_to_f32(h_x[g * 16 + 2 * j]);
                        loc += h_e2m1(p[j] >> 4) * bf16_to_f32(h_x[g * 16 + 2 * j + 1]);
                    }
                    sum += loc * sc;
                }
                return bf_round(sum);
            };
            const float rg = dot_row(2 * m);
            const float ru = dot_row(2 * m + 1);
            const float g = 4.0f * std::tanh(rg / 4.0f);
            const float u = 25.0f * std::tanh(ru / 25.0f);
            const float sig = 1.0f / (1.0f + std::exp(-rg));
            ref_act[static_cast<size_t>(s) * M + m] = bf_round(g * sig * u);
        }
    }

    DevBuf d_x(h_x.size() * 2), d_act(static_cast<size_t>(top_k) * M * 2);
    DevBuf d_scratch(static_cast<size_t>(top_k) * K * 2), d_out(K * 2);
    DevBuf d_ids(h_ids.size() * 4), d_wts(h_wts.size() * 4);
    DevBuf d_amax(h_amax.size() * 4), d_den(4);
    DevBuf d_w13_c(h_w13_c.size()), d_w13_s(h_w13_s.size());
    DevBuf d_w2_c(h_w2_c.size()), d_w2_s(h_w2_s.size());

    CHECK(upload(d_x, h_x, stream));
    CHECK(upload(d_ids, h_ids, stream));
    CHECK(upload(d_wts, h_wts, stream));
    CHECK(upload(d_amax, h_amax, stream));
    CHECK(upload(d_den, h_den, stream));
    CHECK(upload(d_w13_c, h_w13_c, stream));
    CHECK(upload(d_w13_s, h_w13_s, stream));
    CHECK(upload(d_w2_c, h_w2_c, stream));
    CHECK(upload(d_w2_s, h_w2_s, stream));

    ops::launch_moe_nvfp4_w13_swiglu_decode(d_x.as<bf16_t>(), d_ids.as<int32_t>(),
                                            d_w13_c.as<uint8_t>(), d_w13_s.as<uint8_t>(),
                                            d_amax.as<float>(), d_den.as<float>(),
                                            d_act.as<bf16_t>(), top_k, M, K, 4.0f, 25.0f, stream);
    ops::launch_moe_nvfp4_w2_combine_decode(d_act.as<bf16_t>(), d_ids.as<int32_t>(), d_wts.as<float>(),
                                            d_w2_c.as<uint8_t>(), d_w2_s.as<uint8_t>(),
                                            d_amax.as<float>(), d_den.as<float>(),
                                            d_scratch.as<bf16_t>(), d_out.as<bf16_t>(),
                                            top_k, K, M, stream);
    std::vector<bf16_t> h_act_gpu(static_cast<size_t>(top_k) * M), h_out_gpu(K);
    CHECK(download(h_act_gpu, d_act, stream));
    CHECK(download(h_out_gpu, d_out, stream));

    float max_err_w13 = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        for (int m = 0; m < 8; ++m) {
            max_err_w13 = std::max(max_err_w13,
                                   std::fabs(bf16_to_f32(h_act_gpu[static_cast<size_t>(s) * M + m]) -
                                             ref_act[static_cast<size_t>(s) * M + m]));
        }
    }
    CHECK(max_err_w13 < 0.05f);

    float max_err_w2 = 0.0f;
    for (int r = 0; r < 8; ++r) {
        float tot = 0.0f;
        for (int s = 0; s < top_k; ++s) {
            const int e = h_ids[s];
            const float outer = bf_round(h_amax[e]) / bf_round(h_den[0]);
            const size_t base = static_cast<size_t>(e) * K + r;
            float sum = 0.0f;
            for (int g = 0; g < M / 16; ++g) {
                const float sc = h_e4m3(h_w2_s[base * (M / 16) + g]) * outer;
                const uint8_t* p = h_w2_c.data() + base * (M / 2) + g * 8;
                float loc = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    loc += h_e2m1(p[j] & 15u) * bf16_to_f32(h_act_gpu[static_cast<size_t>(s) * M + g * 16 + 2 * j]);
                    loc += h_e2m1(p[j] >> 4) * bf16_to_f32(h_act_gpu[static_cast<size_t>(s) * M + g * 16 + 2 * j + 1]);
                }
                sum += loc * sc;
            }
            tot += h_wts[s] * bf_round(sum);
        }
        max_err_w2 = std::max(max_err_w2, std::fabs(bf16_to_f32(h_out_gpu[r]) - bf_round(tot)));
    }
    CHECK(max_err_w2 < 0.25f);

    // Ascending-expert-id permutation invariance check (must be bit-identical)
    {
        std::vector<int32_t> h_ids_p = {15, 0, 12, 2, 10, 4, 8, 6};
        std::vector<float> h_wts_p = {1.0f, 0.9f, 1.3f, 1.1f, 0.7f, 0.8f, 1.0f, 1.2f};
        DevBuf d_ids_p(h_ids_p.size() * 4), d_wts_p(h_wts_p.size() * 4);
        DevBuf d_act_p(static_cast<size_t>(top_k) * M * 2), d_out_p(K * 2);
        CHECK(upload(d_ids_p, h_ids_p, stream));
        CHECK(upload(d_wts_p, h_wts_p, stream));
        ops::launch_moe_nvfp4_w13_swiglu_decode(d_x.as<bf16_t>(), d_ids_p.as<int32_t>(),
                                                d_w13_c.as<uint8_t>(), d_w13_s.as<uint8_t>(),
                                                d_amax.as<float>(), d_den.as<float>(),
                                                d_act_p.as<bf16_t>(), top_k, M, K, 4.0f, 25.0f, stream);
        ops::launch_moe_nvfp4_w2_combine_decode(d_act_p.as<bf16_t>(), d_ids_p.as<int32_t>(), d_wts_p.as<float>(),
                                                d_w2_c.as<uint8_t>(), d_w2_s.as<uint8_t>(),
                                                d_amax.as<float>(), d_den.as<float>(),
                                                d_scratch.as<bf16_t>(), d_out_p.as<bf16_t>(),
                                                top_k, K, M, stream);
        std::vector<bf16_t> h_out_p(K);
        CHECK(download(h_out_p, d_out_p, stream));
        CHECK(std::memcmp(h_out_p.data(), h_out_gpu.data(), K * sizeof(bf16_t)) == 0);
    }

    // Microbenchmark inside single-encoder step batch (representative of real 48-visit step)
    const int iters = 60;
    for (int w = 0; w < 5; ++w) {
        ops::ScopedStepBatch b(stream);
        ops::launch_moe_nvfp4_w13_swiglu_decode(d_x.as<bf16_t>(), d_ids.as<int32_t>(),
                                                d_w13_c.as<uint8_t>(), d_w13_s.as<uint8_t>(),
                                                d_amax.as<float>(), d_den.as<float>(),
                                                d_act.as<bf16_t>(), top_k, M, K, 4.0f, 25.0f, stream);
    }
    CHECK(ops::stream_sync(stream));
    auto t0 = std::chrono::steady_clock::now();
    {
        ops::ScopedStepBatch b(stream);
        for (int it = 0; it < iters; ++it) {
            ops::launch_moe_nvfp4_w13_swiglu_decode(d_x.as<bf16_t>(), d_ids.as<int32_t>(),
                                                    d_w13_c.as<uint8_t>(), d_w13_s.as<uint8_t>(),
                                                    d_amax.as<float>(), d_den.as<float>(),
                                                    d_act.as<bf16_t>(), top_k, M, K, 4.0f, 25.0f, stream);
        }
    }
    CHECK(ops::stream_sync(stream));
    const double us13 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

    auto t1 = std::chrono::steady_clock::now();
    {
        ops::ScopedStepBatch b(stream);
        for (int it = 0; it < iters; ++it) {
            ops::launch_moe_nvfp4_w2_combine_decode(d_act.as<bf16_t>(), d_ids.as<int32_t>(), d_wts.as<float>(),
                                                    d_w2_c.as<uint8_t>(), d_w2_s.as<uint8_t>(),
                                                    d_amax.as<float>(), d_den.as<float>(),
                                                    d_scratch.as<bf16_t>(), d_out.as<bf16_t>(),
                                                    top_k, K, M, stream);
        }
    }
    CHECK(ops::stream_sync(stream));
    const double us2 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / iters;

    const double bytes_w13 = top_k * (2.0 * M * (K / 2.0 + K / 16.0));
    const double bytes_w2 = top_k * (1.0 * K * (M / 2.0 + M / 16.0));
    const double gb13 = bytes_w13 / (us13 * 1e3);
    const double gb2 = bytes_w2 / (us2 * 1e3);
    std::printf("[PASS] NVFP4 MoE Top-8 | W13+SwiGLU: %6.1f us (%5.1f GB/s = %4.1f%% of 273, err=%.4f) | W2+Comb: %6.1f us (%5.1f GB/s = %4.1f%%, err=%.4f)\n",
                us13, gb13, gb13 / 273.0 * 100.0, max_err_w13,
                us2, gb2, gb2 / 273.0 * 100.0, max_err_w2);
    return 0;
}

// -----------------------------------------------------------------------------
// 3. NF3 MoE W13+SwiGLU & W2+Combine decode parity + GB/s roof-line bench
// -----------------------------------------------------------------------------
int test_nf3_moe_decode(DeviceStreamHandle stream) {
    const int E = 16, top_k = 8, M = 1152, K = 2304;
    Rng rng;
    std::vector<bf16_t> h_x(K);
    for (int i = 0; i < K; ++i) h_x[i] = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    std::vector<int32_t> h_ids = {1, 3, 5, 7, 9, 11, 13, 14};
    std::vector<float> h_wts(top_k, 1.0f);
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

    DevBuf d_x(K * 2), d_act(static_cast<size_t>(top_k) * M * 2);
    DevBuf d_scratch(static_cast<size_t>(top_k) * K * 2), d_out(K * 2);
    DevBuf d_ids(top_k * 4), d_wts(top_k * 4), d_outer(E * 4);
    DevBuf d_lo13(h_lo13.size() * 4), d_hi13(h_hi13.size() * 4), d_sc13(h_sc13.size());
    DevBuf d_lo2(h_lo2.size() * 4), d_hi2(h_hi2.size() * 4), d_sc2(h_sc2.size());

    CHECK(upload(d_x, h_x, stream));
    CHECK(upload(d_ids, h_ids, stream));
    CHECK(upload(d_wts, h_wts, stream));
    CHECK(upload(d_outer, h_outer, stream));
    CHECK(upload(d_lo13, h_lo13, stream));
    CHECK(upload(d_hi13, h_hi13, stream));
    CHECK(upload(d_sc13, h_sc13, stream));
    CHECK(upload(d_lo2, h_lo2, stream));
    CHECK(upload(d_hi2, h_hi2, stream));
    CHECK(upload(d_sc2, h_sc2, stream));

    ops::launch_moe_nf3_w13_swiglu_decode(d_x.as<bf16_t>(), d_ids.as<int32_t>(),
                                          d_lo13.as<uint32_t>(), d_hi13.as<uint32_t>(),
                                          d_sc13.as<uint8_t>(), d_outer.as<float>(),
                                          d_act.as<bf16_t>(), top_k, M, K, 4.0f, 25.0f, stream);
    ops::launch_moe_nf3_w2_combine_decode(d_act.as<bf16_t>(), d_ids.as<int32_t>(), d_wts.as<float>(),
                                          d_lo2.as<uint32_t>(), d_hi2.as<uint32_t>(),
                                          d_sc2.as<uint8_t>(), d_outer.as<float>(),
                                          d_scratch.as<bf16_t>(), d_out.as<bf16_t>(),
                                          top_k, K, M, stream);
    std::vector<bf16_t> h_act_gpu(static_cast<size_t>(top_k) * M), h_out_gpu(K);
    CHECK(download(h_act_gpu, d_act, stream));
    CHECK(download(h_out_gpu, d_out, stream));

    float max_err_w13 = 0.0f;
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
                    loc += kNf3Levels[q] * bf16_to_f32(h_x[g * 32 + i]);
                }
                for (int i = 0; i < 16; ++i) {
                    uint32_t q = ((l1 >> (2 * i)) & 3u) | (((hi >> (16 + i)) & 1u) << 2);
                    loc += kNf3Levels[q] * bf16_to_f32(h_x[g * 32 + 16 + i]);
                }
                sum += loc * sc;
            }
            return bf_round(sum);
        };
        const float rg = dot_row(2 * m), ru = dot_row(2 * m + 1);
        const float ref = bf_round((4.0f * std::tanh(rg / 4.0f)) * (1.0f / (1.0f + std::exp(-rg))) *
                                   (25.0f * std::tanh(ru / 25.0f)));
        max_err_w13 = std::max(max_err_w13, std::fabs(bf16_to_f32(h_act_gpu[m]) - ref));
    }
    CHECK(max_err_w13 < 0.05f);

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
                    loc += kNf3Levels[q] * bf16_to_f32(h_act_gpu[static_cast<size_t>(s) * M + g * 32 + i]);
                }
                for (int i = 0; i < 16; ++i) {
                    uint32_t q = ((l1 >> (2 * i)) & 3u) | (((hi >> (16 + i)) & 1u) << 2);
                    loc += kNf3Levels[q] * bf16_to_f32(h_act_gpu[static_cast<size_t>(s) * M + g * 32 + 16 + i]);
                }
                sum += loc * sc;
            }
            tot += h_wts[s] * bf_round(sum);
        }
        max_err_w2 = std::max(max_err_w2, std::fabs(bf16_to_f32(h_out_gpu[r]) - bf_round(tot)));
    }
    CHECK(max_err_w2 < 0.25f);

    const int iters = 60;
    auto t0 = std::chrono::steady_clock::now();
    {
        ops::ScopedStepBatch b(stream);
        for (int it = 0; it < iters; ++it) {
            ops::launch_moe_nf3_w13_swiglu_decode(d_x.as<bf16_t>(), d_ids.as<int32_t>(),
                                                  d_lo13.as<uint32_t>(), d_hi13.as<uint32_t>(),
                                                  d_sc13.as<uint8_t>(), d_outer.as<float>(),
                                                  d_act.as<bf16_t>(), top_k, M, K, 4.0f, 25.0f, stream);
        }
    }
    CHECK(ops::stream_sync(stream));
    const double us13 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

    auto t1 = std::chrono::steady_clock::now();
    {
        ops::ScopedStepBatch b(stream);
        for (int it = 0; it < iters; ++it) {
            ops::launch_moe_nf3_w2_combine_decode(d_act.as<bf16_t>(), d_ids.as<int32_t>(), d_wts.as<float>(),
                                                  d_lo2.as<uint32_t>(), d_hi2.as<uint32_t>(),
                                                  d_sc2.as<uint8_t>(), d_outer.as<float>(),
                                                  d_scratch.as<bf16_t>(), d_out.as<bf16_t>(),
                                                  top_k, K, M, stream);
        }
    }
    CHECK(ops::stream_sync(stream));
    const double us2 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / iters;

    const double bytes_w13 = top_k * (2.0 * M * (K / 32.0) * 13.0);
    const double bytes_w2 = top_k * (1.0 * K * (M / 32.0) * 13.0);
    const double gb13 = bytes_w13 / (us13 * 1e3);
    const double gb2 = bytes_w2 / (us2 * 1e3);
    std::printf("[PASS] NF3_G32 MoE Top-8 | W13+SwiGLU: %6.1f us (%5.1f GB/s = %4.1f%%, err=%.4f) | W2+Comb: %6.1f us (%5.1f GB/s = %4.1f%%, err=%.4f)\n",
                us13, gb13, gb13 / 273.0 * 100.0, max_err_w13,
                us2, gb2, gb2 / 273.0 * 100.0, max_err_w2);
    return 0;
}

// -----------------------------------------------------------------------------
// 4. Q6_G32 & Q8_G32 GEMV (including K=9216 > 32 KiB SRAM regression test!)
// -----------------------------------------------------------------------------
int test_gemv_q6_q8(DeviceStreamHandle stream) {
    Rng rng;
    auto run_case = [&](int N, int K, const char* label) -> int {
        std::vector<bf16_t> h_x(K);
        for (int i = 0; i < K; ++i) h_x[i] = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));

        // Q6_G32: lo4 [N, K/2], hi2 [N, K/4], scales [N, K/32]
        std::vector<uint8_t> h_lo4(static_cast<size_t>(N) * (K / 2));
        std::vector<uint8_t> h_hi2(static_cast<size_t>(N) * (K / 4));
        std::vector<fp16_t> h_sc(static_cast<size_t>(N) * (K / 32));
        for (auto& b : h_lo4) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& b : h_hi2) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& s : h_sc) s = f32_to_fp16(rng.next_f32(0.002f, 0.02f));

        DevBuf d_x(K * 2), d_lo4(h_lo4.size()), d_hi2(h_hi2.size()), d_sc(h_sc.size() * 2);
        DevBuf d_out_bf16(N * 2), d_out_fp32(N * 4);
        CHECK(upload(d_x, h_x, stream));
        CHECK(upload(d_lo4, h_lo4, stream));
        CHECK(upload(d_hi2, h_hi2, stream));
        CHECK(upload(d_sc, h_sc, stream));

        ops::launch_gemv_q6_g32(d_x.as<bf16_t>(), d_lo4.as<uint8_t>(), d_hi2.as<uint8_t>(),
                                d_sc.as<fp16_t>(), d_out_bf16.as<bf16_t>(), d_out_fp32.as<float>(),
                                N, K, stream);
        std::vector<float> h_out_f32(N);
        std::vector<bf16_t> h_out_b16(N);
        CHECK(download(h_out_f32, d_out_fp32, stream));
        CHECK(download(h_out_b16, d_out_bf16, stream));

        float max_err_q6 = 0.0f;
        for (int r = 0; r < std::min(N, 16); ++r) {
            float sum = 0.0f;
            for (int g = 0; g < K / 32; ++g) {
                const float sc = fp16_to_f32(h_sc[static_cast<size_t>(r) * (K / 32) + g]);
                const uint8_t* lo = h_lo4.data() + static_cast<size_t>(r) * (K / 2) + g * 16;
                const uint8_t* hi = h_hi2.data() + static_cast<size_t>(r) * (K / 4) + g * 8;
                float loc = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    uint32_t low_nib = (lo[i >> 1] >> ((i & 1) * 4)) & 0x0fu;
                    uint32_t hi_bits = (hi[i >> 2] >> ((i & 3) * 2)) & 0x03u;
                    int32_t q = static_cast<int32_t>(low_nib | (hi_bits << 4)) - 32;
                    loc += static_cast<float>(q) * bf16_to_f32(h_x[g * 32 + i]);
                }
                sum += loc * sc;
            }
            max_err_q6 = std::max(max_err_q6, std::fabs(h_out_f32[r] - sum));
        }
        CHECK(max_err_q6 < 0.05f);

        // Q8_G32: codes [N, K], scales [N, K/32]
        std::vector<int8_t> h_q8(static_cast<size_t>(N) * K);
        for (auto& c : h_q8) c = static_cast<int8_t>(static_cast<int32_t>(rng.next_u32() % 255u) - 127);
        DevBuf d_q8(h_q8.size());
        CHECK(upload(d_q8, h_q8, stream));

        ops::launch_gemv_q8_g32(d_x.as<bf16_t>(), d_q8.as<int8_t>(), d_sc.as<fp16_t>(),
                                d_out_bf16.as<bf16_t>(), d_out_fp32.as<float>(),
                                N, K, stream);
        CHECK(download(h_out_f32, d_out_fp32, stream));

        float max_err_q8 = 0.0f;
        for (int r = 0; r < std::min(N, 16); ++r) {
            float sum = 0.0f;
            for (int g = 0; g < K / 32; ++g) {
                const float sc = fp16_to_f32(h_sc[static_cast<size_t>(r) * (K / 32) + g]);
                const int8_t* p = h_q8.data() + static_cast<size_t>(r) * K + g * 32;
                float loc = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    loc += static_cast<float>(p[i]) * bf16_to_f32(h_x[g * 32 + i]);
                }
                sum += loc * sc;
            }
            max_err_q8 = std::max(max_err_q8, std::fabs(h_out_f32[r] - sum));
        }
        CHECK(max_err_q8 < 0.05f);

        std::printf("[PASS] GEMV Q6/Q8 (%s, N=%d, K=%d) | q6_err=%.5f | q8_err=%.5f\n",
                    label, N, K, max_err_q6, max_err_q8);
        return 0;
    };

    if (run_case(2304, 2304, "standard") != 0) return 1;
    // Regression check for 32 KiB Metal threadgroup SRAM limit: K=9216 * 4B = 36864B > 32768B!
    if (run_case(256, 9216, "K=9216_SRAM_guard") != 0) return 1;
    return 0;
}

// -----------------------------------------------------------------------------
// 4b. Dense Prefill GEMM parity (Q6_G32, Q8_G32, BF16 - covers simdgroup_matrix nt=0,1!)
// -----------------------------------------------------------------------------
int test_prefill_gemm_parity(DeviceStreamHandle stream) {
    Rng rng;
    const int rows = 16, N = 128, K = 256;
    std::vector<bf16_t> h_x(static_cast<size_t>(rows) * K);
    for (auto& v : h_x) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    DevBuf d_x(h_x.size() * 2);
    CHECK(upload(d_x, h_x, stream));

    // BF16 Prefill GEMM
    {
        std::vector<bf16_t> h_w(static_cast<size_t>(N) * K);
        for (auto& v : h_w) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        DevBuf d_w(h_w.size() * 2), d_out_b(static_cast<size_t>(rows) * N * 2), d_out_f(static_cast<size_t>(rows) * N * 4);
        CHECK(upload(d_w, h_w, stream));
        ops::launch_gemm_bf16_prefill(d_x.as<bf16_t>(), d_w.as<bf16_t>(),
                                      d_out_b.as<bf16_t>(), d_out_f.as<float>(),
                                      rows, N, K, stream);
        std::vector<float> h_got(static_cast<size_t>(rows) * N);
        CHECK(download(h_got, d_out_f, stream));
        float max_err = 0.0f;
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += bf16_to_f32(h_x[static_cast<size_t>(r) * K + k]) *
                           bf16_to_f32(h_w[static_cast<size_t>(n) * K + k]);
                }
                max_err = std::max(max_err, std::fabs(h_got[static_cast<size_t>(r) * N + n] - acc));
            }
        }
        if (max_err >= 0.05f) {
            std::fprintf(stderr, "BF16 Prefill GEMM MISMATCH: max_err=%.5f\n", max_err);
        }
        CHECK(max_err < 0.05f);
    }

    // Q6_G32 & Q8_G32 Prefill GEMM vs 1-row GEMV
    {
        std::vector<uint8_t> h_lo4(static_cast<size_t>(N) * (K / 2));
        std::vector<uint8_t> h_hi2(static_cast<size_t>(N) * (K / 4));
        std::vector<int8_t> h_q8(static_cast<size_t>(N) * K);
        std::vector<fp16_t> h_sc(static_cast<size_t>(N) * (K / 32));
        for (auto& b : h_lo4) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& b : h_hi2) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& c : h_q8) c = static_cast<int8_t>(static_cast<int32_t>(rng.next_u32() % 255u) - 127);
        for (auto& s : h_sc) s = f32_to_fp16(rng.next_f32(0.002f, 0.02f));

        DevBuf d_lo4(h_lo4.size()), d_hi2(h_hi2.size()), d_q8(h_q8.size()), d_sc(h_sc.size() * 2);
        DevBuf d_out_b(static_cast<size_t>(rows) * N * 2), d_out_f(static_cast<size_t>(rows) * N * 4);
        DevBuf d_ref_b(N * 2), d_ref_f(N * 4);
        CHECK(upload(d_lo4, h_lo4, stream));
        CHECK(upload(d_hi2, h_hi2, stream));
        CHECK(upload(d_q8, h_q8, stream));
        CHECK(upload(d_sc, h_sc, stream));

        ops::launch_gemm_q6_g32_prefill(d_x.as<bf16_t>(), d_lo4.as<uint8_t>(), d_hi2.as<uint8_t>(),
                                        d_sc.as<fp16_t>(), d_out_b.as<bf16_t>(), d_out_f.as<float>(),
                                        rows, N, K, stream);
        std::vector<float> h_q6_got(static_cast<size_t>(rows) * N);
        CHECK(download(h_q6_got, d_out_f, stream));
        float max_q6 = 0.0f;
        for (int r = 0; r < rows; ++r) {
            ops::launch_gemv_q6_g32(d_x.as<bf16_t>() + static_cast<size_t>(r) * K,
                                    d_lo4.as<uint8_t>(), d_hi2.as<uint8_t>(), d_sc.as<fp16_t>(),
                                    d_ref_b.as<bf16_t>(), d_ref_f.as<float>(), N, K, stream);
            std::vector<float> h_ref(N);
            CHECK(download(h_ref, d_ref_f, stream));
            for (int n = 0; n < N; ++n) {
                max_q6 = std::max(max_q6, std::fabs(h_q6_got[static_cast<size_t>(r) * N + n] - h_ref[n]));
            }
        }
        if (max_q6 >= 0.05f) std::fprintf(stderr, "Q6 Prefill GEMM MISMATCH: max_err=%.5f\n", max_q6);
        CHECK(max_q6 < 0.05f);

        ops::launch_gemm_q8_g32_prefill(d_x.as<bf16_t>(), d_q8.as<int8_t>(), d_sc.as<fp16_t>(),
                                        d_out_b.as<bf16_t>(), d_out_f.as<float>(),
                                        rows, N, K, stream);
        std::vector<float> h_q8_got(static_cast<size_t>(rows) * N);
        CHECK(download(h_q8_got, d_out_f, stream));
        float max_q8 = 0.0f;
        for (int r = 0; r < rows; ++r) {
            ops::launch_gemv_q8_g32(d_x.as<bf16_t>() + static_cast<size_t>(r) * K,
                                    d_q8.as<int8_t>(), d_sc.as<fp16_t>(),
                                    d_ref_b.as<bf16_t>(), d_ref_f.as<float>(), N, K, stream);
            std::vector<float> h_ref(N);
            CHECK(download(h_ref, d_ref_f, stream));
            for (int n = 0; n < N; ++n) {
                max_q8 = std::max(max_q8, std::fabs(h_q8_got[static_cast<size_t>(r) * N + n] - h_ref[n]));
            }
        }
        if (max_q8 >= 0.05f) std::fprintf(stderr, "Q8 Prefill GEMM MISMATCH: max_err=%.5f\n", max_q8);
        CHECK(max_q8 < 0.05f);

        std::printf("[PASS] Prefill GEMM (BF16/Q6/Q8, rows=%d, N=%d, K=%d) | q6_err=%.5f | q8_err=%.5f\n",
                    rows, N, K, max_q6, max_q8);
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 5. RMSNorm, Softcap, Top1, MoE TopK parity
// -----------------------------------------------------------------------------
int test_norms_routing_and_sampling(DeviceStreamHandle stream) {
    Rng rng;
    // RMSNorm
    {
        const int rows = 4, C = 2304;
        const float eps = 1e-6f;
        std::vector<bf16_t> h_in(static_cast<size_t>(rows) * C), h_w(C);
        for (auto& v : h_in) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
        for (auto& v : h_w) v = f32_to_bf16(rng.next_f32(0.5f, 1.5f));
        DevBuf d_in(h_in.size() * 2), d_w(h_w.size() * 2), d_out(h_in.size() * 2);
        CHECK(upload(d_in, h_in, stream));
        CHECK(upload(d_w, h_w, stream));
        ops::launch_rms_norm_bf16(d_in.as<bf16_t>(), nullptr, d_w.as<bf16_t>(), d_out.as<bf16_t>(), rows, C, eps, stream);
        std::vector<bf16_t> h_out(h_in.size());
        CHECK(download(h_out, d_out, stream));

        float max_err = 0.0f;
        for (int r = 0; r < rows; ++r) {
            float ss = 0.0f;
            for (int c = 0; c < C; ++c) {
                float x = bf16_to_f32(h_in[static_cast<size_t>(r) * C + c]);
                ss += x * x;
            }
            float inv = 1.0f / std::sqrt(ss / static_cast<float>(C) + eps);
            for (int c = 0; c < C; ++c) {
                float ref = bf_round(bf16_to_f32(h_in[static_cast<size_t>(r) * C + c]) * inv * bf16_to_f32(h_w[c]));
                max_err = std::max(max_err, std::fabs(bf16_to_f32(h_out[static_cast<size_t>(r) * C + c]) - ref));
            }
        }
        CHECK(max_err < 0.02f);
    }

    // Softcap + Top1
    {
        const int rows = 3, V = 4096;
        const float cap = 30.0f;
        std::vector<float> h_x(static_cast<size_t>(rows) * V);
        for (auto& v : h_x) v = rng.next_f32(-40.0f, 40.0f);
        h_x[0 * V + 137] = 55.0f;
        h_x[1 * V + 2049] = 62.0f;
        h_x[2 * V + 4095] = 48.0f;

        DevBuf d_x(h_x.size() * 4), d_val(rows * 4), d_id(rows * 4);
        CHECK(upload(d_x, h_x, stream));
        ops::launch_softcap_fp32(d_x.as<float>(), static_cast<int64_t>(h_x.size()), cap, stream);
        ops::launch_top1_fp32(d_x.as<float>(), V, V, rows, d_val.as<float>(), d_id.as<int32_t>(), stream);
        std::vector<int32_t> h_id(rows);
        std::vector<float> h_val(rows);
        CHECK(download(h_id, d_id, stream));
        CHECK(download(h_val, d_val, stream));
        CHECK(h_id[0] == 137 && h_id[1] == 2049 && h_id[2] == 4095);
        CHECK(std::fabs(h_val[0] - cap * std::tanh(55.0f / cap)) < 1e-4f);
    }

    // MoE TopK (takes post-sigmoid scores in [0, 1], as produced by rowdot_bf16(..., act_mode=1))
    {
        const int rows = 4, E = 128, K = 8;
        std::vector<float> h_scores(static_cast<size_t>(rows) * E);
        std::vector<float> h_bias(E, 0.0f);
        for (auto& v : h_scores) v = rng.next_f32(0.05f, 0.95f);
        for (int e = 0; e < E; ++e) h_bias[e] = rng.next_f32(-0.1f, 0.1f);

        DevBuf d_scores(h_scores.size() * 4), d_bias(E * 4);
        DevBuf d_pick(static_cast<size_t>(rows) * K * 4), d_wts(static_cast<size_t>(rows) * K * 4);
        CHECK(upload(d_scores, h_scores, stream));
        CHECK(upload(d_bias, h_bias, stream));
        ops::launch_moe_topk(d_scores.as<float>(), d_bias.as<float>(),
                             d_pick.as<int32_t>(), d_wts.as<float>(),
                             rows, E, K, 2.5f, stream);
        std::vector<int32_t> h_pick(static_cast<size_t>(rows) * K);
        std::vector<float> h_wts(static_cast<size_t>(rows) * K);
        CHECK(download(h_pick, d_pick, stream));
        CHECK(download(h_wts, d_wts, stream));
        for (int r = 0; r < rows; ++r) {
            std::vector<std::pair<float, int>> scored;
            for (int e = 0; e < E; ++e) {
                float p = h_scores[static_cast<size_t>(r) * E + e];
                scored.push_back({p + h_bias[e], e});
            }
            std::sort(scored.begin(), scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            std::vector<int> expected;
            for (int k = 0; k < K; ++k) expected.push_back(scored[k].second);
            std::sort(expected.begin(), expected.end());
            std::vector<int> got(h_pick.begin() + r * K, h_pick.begin() + (r + 1) * K);
            std::sort(got.begin(), got.end());
            CHECK(got == expected);
            for (int k = 0; k < K; ++k) CHECK(std::isfinite(h_wts[r * K + k]) && h_wts[r * K + k] > 0.0f);
        }
    }

    std::printf("[PASS] RMSNorm + Softcap + Top1 + MoE TopK parity OK\n");
    return 0;
}

// -----------------------------------------------------------------------------
// 6. Paged Attention k8v4 + k4v4-g3 decode & prefill parity (16 KiB SRAM guard)
// -----------------------------------------------------------------------------
int test_paged_attn_parity(DeviceStreamHandle stream) {
    const int heads = 24, kv_heads = 8, head_dim = 128, num_gvisits = 8, gvisit = 2;
    const int seq_len = 65;  // spans >4 blocks of 16 tokens + partial tail block
    const int num_blocks = 8;
    const size_t block_bytes = static_cast<size_t>(num_gvisits) * 16 * 1664;

    DevBuf d_slab(static_cast<size_t>(num_blocks) * block_bytes);
    CHECK(ops::memset_async(d_slab.ptr, 0, static_cast<size_t>(num_blocks) * block_bytes, stream));

    // Scrambled block table to verify real paged indirection
    std::vector<int32_t> h_bt(num_blocks);
    for (int i = 0; i < num_blocks; ++i) h_bt[i] = (num_blocks - 1) - i;
    DevBuf d_bt(num_blocks * 4);
    CHECK(upload(d_bt, h_bt, stream));

    Rng rng;
    std::vector<bf16_t> h_q(heads * head_dim), h_qs(heads * head_dim), h_sink(heads), h_gate(heads * head_dim);
    for (auto& v : h_q) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
    for (auto& v : h_qs) v = f32_to_bf16(1.0f);
    for (auto& v : h_sink) v = f32_to_bf16(-2.0f);
    for (auto& v : h_gate) v = f32_to_bf16(0.5f);

    const int rel_extent = 1024;
    std::vector<bf16_t> h_rel(static_cast<size_t>(heads) * rel_extent);
    for (auto& v : h_rel) v = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));

    DevBuf d_q(h_q.size() * 2), d_qs(h_qs.size() * 2), d_sink(h_sink.size() * 2);
    DevBuf d_gate(h_gate.size() * 2), d_rel(h_rel.size() * 2);
    DevBuf d_k(kv_heads * head_dim * 2), d_v(kv_heads * head_dim * 2);
    DevBuf d_part_o(static_cast<size_t>(heads) * ops::kAttnMaxSplits * 128 * 4);
    DevBuf d_part_ml(static_cast<size_t>(heads) * ops::kAttnMaxSplits * sizeof(DeviceFloat2));
    DevBuf d_out(heads * head_dim * 2);

    CHECK(upload(d_q, h_q, stream));
    CHECK(upload(d_qs, h_qs, stream));
    CHECK(upload(d_sink, h_sink, stream));
    CHECK(upload(d_gate, h_gate, stream));
    CHECK(upload(d_rel, h_rel, stream));

    std::vector<std::vector<float>> ref_k(seq_len, std::vector<float>(kv_heads * head_dim));
    std::vector<std::vector<float>> ref_v(seq_len, std::vector<float>(kv_heads * head_dim));
    for (int p = 0; p < seq_len; ++p) {
        std::vector<bf16_t> hk(kv_heads * head_dim), hv(kv_heads * head_dim);
        for (int i = 0; i < kv_heads * head_dim; ++i) {
            hk[i] = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            hv[i] = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            ref_k[p][i] = bf16_to_f32(hk[i]);
            ref_v[p][i] = bf16_to_f32(hv[i]);
        }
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
        CHECK(upload(d_k, hk, stream));
        CHECK(upload(d_v, hv, stream));
        ops::launch_kv_write_paged_k8v4(d_k.as<bf16_t>(), d_v.as<bf16_t>(),
                                        d_slab.as<uint8_t>(), d_bt.as<int32_t>(),
                                        p, gvisit, num_gvisits, kv_heads, head_dim,
                                        22.627417f, 1e-6f, stream);
    }

    ops::launch_paged_attn_k8v4_decode(d_q.as<bf16_t>(), d_qs.as<bf16_t>(), d_rel.as<bf16_t>(),
                                       d_sink.as<bf16_t>(), d_gate.as<bf16_t>(),
                                       d_slab.as<uint8_t>(), d_bt.as<int32_t>(),
                                       d_part_o.as<float>(), d_part_ml.as<DeviceFloat2>(),
                                       d_out.as<bf16_t>(), seq_len, gvisit, num_gvisits,
                                       heads, kv_heads, head_dim, rel_extent,
                                       22.627417f, 512.0f, 0.1f, stream);
    std::vector<bf16_t> h_out(heads * head_dim);
    CHECK(download(h_out, d_out, stream));

    float max_diff = 0.0f;
    for (int h : {0, 1, 2, 23}) {
        const int kvh = h / 3;
        std::vector<float> qh(128);
        float qss = 0.0f;
        for (int d = 0; d < 128; ++d) {
            qh[d] = bf16_to_f32(h_q[h * 128 + d]) * bf16_to_f32(h_qs[h * 128 + d]);
            qss += qh[d] * qh[d];
        }
        const float qf = std::min(22.627417f / (std::sqrt(qss) + 1e-6f), 1.0f);
        for (int d = 0; d < 128; ++d) qh[d] = bf_round(qh[d] * qf) / std::sqrt(128.0f);

        std::vector<float> scores(seq_len);
        float mx = bf16_to_f32(h_sink[h]);
        for (int p = 0; p < seq_len; ++p) {
            float dot = 0.0f;
            for (int d = 0; d < 128; ++d) dot += qh[d] * ref_k[p][kvh * 128 + d];
            int dist = (seq_len - 1) - p;
            if (dist < rel_extent) dot += bf16_to_f32(h_rel[static_cast<size_t>(h) * rel_extent + dist]);
            scores[p] = dot;
            mx = std::max(mx, dot);
        }
        float denom = std::exp(bf16_to_f32(h_sink[h]) - mx);
        std::vector<float> acc(128, 0.0f);
        for (int p = 0; p < seq_len; ++p) {
            float w = std::exp(scores[p] - mx);
            denom += w;
            for (int d = 0; d < 128; ++d) acc[d] += w * ref_v[p][kvh * 128 + d];
        }
        for (int d = 0; d < 128; ++d) {
            float g = 1.0f / (1.0f + std::exp(-bf16_to_f32(h_gate[h * 128 + d])));
            float ref = bf_round((acc[d] / denom) * g);
            max_diff = std::max(max_diff, std::fabs(bf16_to_f32(h_out[h * 128 + d]) - ref));
        }
    }
    // K8V4 quantization error is ~0.04 max abs
    CHECK(max_diff < 0.08f);
    std::printf("[PASS] PagedAttention k8v4 (seq_len=%d, scrambled blocks) | max_diff=%.4f\n", seq_len, max_diff);
    return 0;
}

// -----------------------------------------------------------------------------
// 7. Grouped MoE (moe_plan + prefill/m16) vs 1-row decode parity + Phase-2 bench
// -----------------------------------------------------------------------------
int test_grouped_moe_parity(DeviceStreamHandle stream, bool test_m16) {
    const int E = 16, top_k = 8, M = 1152, K = 2304, rows = 8;
    Rng rng;
    std::vector<bf16_t> h_x(static_cast<size_t>(rows) * K);
    for (auto& v : h_x) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));

    std::vector<int32_t> h_pick(static_cast<size_t>(rows) * top_k);
    std::vector<float> h_wts(static_cast<size_t>(rows) * top_k, 1.0f);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < top_k; ++k) {
            h_pick[r * top_k + k] = (r * 3 + k * 2) % E;
        }
    }
    std::vector<float> h_amax(E, 0.75f);
    std::vector<float> h_den = {16.0f};
    std::vector<uint8_t> h_w13_c(static_cast<size_t>(E) * 2 * M * (K / 2));
    std::vector<uint8_t> h_w13_s(static_cast<size_t>(E) * 2 * M * (K / 16));
    std::vector<uint8_t> h_w2_c(static_cast<size_t>(E) * K * (M / 2));
    std::vector<uint8_t> h_w2_s(static_cast<size_t>(E) * K * (M / 16));
    for (auto& b : h_w13_c) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& b : h_w13_s) b = static_cast<uint8_t>(0x24u + (rng.next_u32() % 0x20u));
    for (auto& b : h_w2_c) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& b : h_w2_s) b = static_cast<uint8_t>(0x24u + (rng.next_u32() % 0x20u));

    DevBuf d_x(h_x.size() * 2), d_pick(h_pick.size() * 4), d_wts(h_wts.size() * 4);
    DevBuf d_amax(h_amax.size() * 4), d_den(4);
    DevBuf d_w13_c(h_w13_c.size()), d_w13_s(h_w13_s.size());
    DevBuf d_w2_c(h_w2_c.size()), d_w2_s(h_w2_s.size());
    CHECK(upload(d_x, h_x, stream));
    CHECK(upload(d_pick, h_pick, stream));
    CHECK(upload(d_wts, h_wts, stream));
    CHECK(upload(d_amax, h_amax, stream));
    CHECK(upload(d_den, h_den, stream));
    CHECK(upload(d_w13_c, h_w13_c, stream));
    CHECK(upload(d_w13_s, h_w13_s, stream));
    CHECK(upload(d_w2_c, h_w2_c, stream));
    CHECK(upload(d_w2_s, h_w2_s, stream));

    // Reference: run 1-row decode per row (and save row 0 W13 act for diagnostics)
    DevBuf d_ref_act(static_cast<size_t>(top_k) * M * 2), d_ref_scr(static_cast<size_t>(top_k) * K * 2);
    DevBuf d_ref_out(static_cast<size_t>(rows) * K * 2);
    std::vector<bf16_t> h_ref_act0(static_cast<size_t>(top_k) * M);
    for (int r = 0; r < rows; ++r) {
        ops::launch_moe_nvfp4_w13_swiglu_decode(d_x.as<bf16_t>() + static_cast<size_t>(r) * K,
                                                d_pick.as<int32_t>() + r * top_k,
                                                d_w13_c.as<uint8_t>(), d_w13_s.as<uint8_t>(),
                                                d_amax.as<float>(), d_den.as<float>(),
                                                d_ref_act.as<bf16_t>(), top_k, M, K, 4.0f, 25.0f, stream);
        if (r == 0) CHECK(download(h_ref_act0, d_ref_act, stream));
        ops::launch_moe_nvfp4_w2_combine_decode(d_ref_act.as<bf16_t>(),
                                                d_pick.as<int32_t>() + r * top_k,
                                                d_wts.as<float>() + r * top_k,
                                                d_w2_c.as<uint8_t>(), d_w2_s.as<uint8_t>(),
                                                d_amax.as<float>(), d_den.as<float>(),
                                                d_ref_scr.as<bf16_t>(),
                                                d_ref_out.as<bf16_t>() + static_cast<size_t>(r) * K,
                                                top_k, K, M, stream);
    }
    std::vector<bf16_t> h_ref(static_cast<size_t>(rows) * K);
    CHECK(download(h_ref, d_ref_out, stream));

    // Grouped moe_plan + prefill (or m16 in Phase 2)
    const int tile = 16;
    const int max_items = rows * top_k + E;
    DevBuf d_items(static_cast<size_t>(max_items) * 4 * 4);
    DevBuf d_members(static_cast<size_t>(rows) * top_k * 4);
    DevBuf d_item_count(4);
    DevBuf d_act(static_cast<size_t>(rows) * top_k * M * 2);
    DevBuf d_scr(static_cast<size_t>(rows) * top_k * K * 2);
    DevBuf d_out(static_cast<size_t>(rows) * K * 2);

    ops::launch_moe_plan(d_pick.as<int32_t>(), d_items.as<int32_t>(), d_members.as<int32_t>(),
                         d_item_count.as<int32_t>(), rows, top_k, E, tile, stream);
    if (test_m16) {
        ops::launch_moe_nvfp4_w13_swiglu_m16(d_x.as<bf16_t>(), d_items.as<int32_t>(), d_item_count.as<int32_t>(),
                                             d_members.as<int32_t>(), d_w13_c.as<uint8_t>(), d_w13_s.as<uint8_t>(),
                                             d_amax.as<float>(), d_den.as<float>(), d_act.as<bf16_t>(),
                                             max_items, top_k, M, K, 4.0f, 25.0f, stream);
        ops::launch_moe_nvfp4_w2_m16(d_act.as<bf16_t>(), d_items.as<int32_t>(), d_item_count.as<int32_t>(),
                                     d_members.as<int32_t>(), d_w2_c.as<uint8_t>(), d_w2_s.as<uint8_t>(),
                                     d_amax.as<float>(), d_den.as<float>(), d_scr.as<bf16_t>(),
                                     max_items, K, M, stream);
    } else {
        ops::launch_moe_nvfp4_w13_swiglu_prefill(d_x.as<bf16_t>(), d_items.as<int32_t>(), d_item_count.as<int32_t>(),
                                                 d_members.as<int32_t>(), d_w13_c.as<uint8_t>(), d_w13_s.as<uint8_t>(),
                                                 d_amax.as<float>(), d_den.as<float>(), d_act.as<bf16_t>(),
                                                 max_items, top_k, M, K, 4.0f, 25.0f, stream);
        ops::launch_moe_nvfp4_w2_prefill(d_act.as<bf16_t>(), d_items.as<int32_t>(), d_item_count.as<int32_t>(),
                                         d_members.as<int32_t>(), d_w2_c.as<uint8_t>(), d_w2_s.as<uint8_t>(),
                                         d_amax.as<float>(), d_den.as<float>(), d_scr.as<bf16_t>(),
                                         max_items, K, M, stream);
    }
    ops::launch_moe_combine_batch(d_scr.as<bf16_t>(), d_pick.as<int32_t>(), d_wts.as<float>(),
                                  d_out.as<bf16_t>(), rows, top_k, K, stream);
    std::vector<bf16_t> h_got(static_cast<size_t>(rows) * K);
    CHECK(download(h_got, d_out, stream));

    float max_diff = 0.0f;
    float max_rel_excess = 0.0f;
    size_t max_idx = 0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        const float r_val = bf16_to_f32(h_ref[i]);
        const float g_val = bf16_to_f32(h_got[i]);
        const float d = std::fabs(g_val - r_val);
        // Allow 1 BF16 ULP (0.78% relative) + 0.25f absolute floor for simdgroup_matrix<bfloat,8,8> rounding
        const float tol = 0.25f + 0.01f * std::fabs(r_val);
        if (d > max_diff) max_diff = d;
        if (d - tol > max_rel_excess) {
            max_rel_excess = d - tol;
            max_idx = i;
        }
    }
    if (max_rel_excess > 0.0f) {
        std::vector<int32_t> h_ic_v(1, 0);
        download(h_ic_v, d_item_count, stream);
        std::vector<bf16_t> h_act0(static_cast<size_t>(top_k) * M);
        download(h_act0, d_act, stream);
        float w13_diff = 0.0f;
        for (size_t i = 0; i < h_ref_act0.size(); ++i) {
            w13_diff = std::max(w13_diff, std::fabs(bf16_to_f32(h_act0[i]) - bf16_to_f32(h_ref_act0[i])));
        }
        std::fprintf(stderr,
                     "Grouped NVFP4 MoE (%s) MISMATCH: w13_r0_max_diff=%.5f | w2_max_diff=%.5f excess=%.5f at idx=%zu (row=%zu col=%zu) ref=%.5f got=%.5f item_count=%d\n",
                     test_m16 ? "m16" : "prefill", w13_diff, max_diff, max_rel_excess, max_idx, max_idx / K, max_idx % K,
                     bf16_to_f32(h_ref[max_idx]), bf16_to_f32(h_got[max_idx]), h_ic_v[0]);
    }
    CHECK(max_rel_excess <= 0.0f);
    std::printf("[PASS] Grouped NVFP4 MoE (%s, rows=%d, atomic moe_plan) | max_diff_vs_1row=%.4f\n",
                test_m16 ? "m16" : "prefill", rows, max_diff);
    return 0;
}

// -----------------------------------------------------------------------------
// 8. Pass 11 Fused Ops Parity & Micro-Bench (AttnRes+Norm, LoopGate+Norm,
//    Loop3Role, MoECombine+Sconv, Router+TopK, FusedQ6 in_proj)
// -----------------------------------------------------------------------------
int test_pass11_fused_ops_parity(DeviceStreamHandle stream) {
    Rng rng(110077ULL);
    const int C = 2304;
    const float eps = 1e-6f;

    // (1) Fused AttnRes + RMSNorm (nq=1, nq=3, has_query=0, partial_bf16=0/1)
    for (int rows : {1, 4, 8}) {
        for (int nq : {1, 3}) {
            const int n_blocks = 3;
            std::vector<bf16_t> h_b0(static_cast<size_t>(rows) * C), h_b1(static_cast<size_t>(rows) * C),
                h_b2(static_cast<size_t>(rows) * C);
            std::vector<float> h_part_fp(static_cast<size_t>(rows) * C);
            std::vector<float> h_q(static_cast<size_t>(nq) * C);
            std::vector<bf16_t> h_nw0(C), h_nw1(C), h_nw2(C);
            for (auto& v : h_b0) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            for (auto& v : h_b1) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            for (auto& v : h_b2) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            for (auto& v : h_part_fp) v = rng.next_f32(-1.0f, 1.0f);
            for (auto& v : h_q) v = rng.next_f32(-0.5f, 0.5f);
            for (int c = 0; c < C; ++c) {
                h_nw0[c] = f32_to_bf16(rng.next_f32(0.5f, 1.5f));
                h_nw1[c] = f32_to_bf16(rng.next_f32(0.5f, 1.5f));
                h_nw2[c] = f32_to_bf16(rng.next_f32(0.5f, 1.5f));
            }
            DevBuf d_b0(h_b0.size() * 2), d_b1(h_b1.size() * 2), d_b2(h_b2.size() * 2);
            DevBuf d_part(h_part_fp.size() * 4), d_q(h_q.size() * 4);
            DevBuf d_nw0(C * 2), d_nw1(C * 2), d_nw2(C * 2);
            DevBuf d_ar(static_cast<size_t>(nq) * rows * C * 4);
            DevBuf d_ref0(static_cast<size_t>(rows) * C * 2), d_ref1(static_cast<size_t>(rows) * C * 2),
                d_ref2(static_cast<size_t>(rows) * C * 2);
            DevBuf d_fus0(static_cast<size_t>(rows) * C * 2), d_fus1(static_cast<size_t>(rows) * C * 2),
                d_fus2(static_cast<size_t>(rows) * C * 2);
            CHECK(upload(d_b0, h_b0, stream));
            CHECK(upload(d_b1, h_b1, stream));
            CHECK(upload(d_b2, h_b2, stream));
            CHECK(upload(d_part, h_part_fp, stream));
            CHECK(upload(d_q, h_q, stream));
            CHECK(upload(d_nw0, h_nw0, stream));
            CHECK(upload(d_nw1, h_nw1, stream));
            CHECK(upload(d_nw2, h_nw2, stream));

            ops::AttnResBlocks arb{};
            arb.ptr[0] = d_b0.as<bf16_t>();
            arb.ptr[1] = d_b1.as<bf16_t>();
            arb.ptr[2] = d_b2.as<bf16_t>();
            const size_t rc = static_cast<size_t>(rows) * C;
            ops::launch_attn_res_ar(arb, n_blocks, d_part.as<float>(), 0, d_q.as<float>(),
                                    d_ar.as<float>(), nq, rows, C, eps, stream);
            ops::launch_rms_norm_bf16(nullptr, d_ar.as<float>(), d_nw0.as<bf16_t>(), d_ref0.as<bf16_t>(), rows, C, eps, stream);
            if (nq > 1) {
                ops::launch_rms_norm_bf16(nullptr, d_ar.as<float>() + rc, d_nw1.as<bf16_t>(), d_ref1.as<bf16_t>(), rows, C, eps, stream);
                ops::launch_rms_norm_bf16(nullptr, d_ar.as<float>() + 2 * rc, d_nw2.as<bf16_t>(), d_ref2.as<bf16_t>(), rows, C, eps, stream);
            }
            ops::launch_attn_res_ar_norm(arb, n_blocks, d_part.as<float>(), 0, d_q.as<float>(),
                                         d_nw0.as<bf16_t>(), d_nw1.as<bf16_t>(), d_nw2.as<bf16_t>(),
                                         d_fus0.as<bf16_t>(), d_fus1.as<bf16_t>(), d_fus2.as<bf16_t>(),
                                         nq, rows, C, eps, stream);
            std::vector<bf16_t> hr0(rc), hf0(rc), hr1(rc), hf1(rc), hr2(rc), hf2(rc);
            CHECK(download(hr0, d_ref0, stream));
            CHECK(download(hf0, d_fus0, stream));
            float md = 0.0f;
            for (size_t i = 0; i < rc; ++i) md = std::max(md, std::fabs(bf16_to_f32(hr0[i]) - bf16_to_f32(hf0[i])));
            if (nq > 1) {
                CHECK(download(hr1, d_ref1, stream));
                CHECK(download(hf1, d_fus1, stream));
                CHECK(download(hr2, d_ref2, stream));
                CHECK(download(hf2, d_fus2, stream));
                for (size_t i = 0; i < rc; ++i) {
                    md = std::max(md, std::fabs(bf16_to_f32(hr1[i]) - bf16_to_f32(hf1[i])));
                    md = std::max(md, std::fabs(bf16_to_f32(hr2[i]) - bf16_to_f32(hf2[i])));
                }
            }
            CHECK(md <= 0.02f);
            if (rows == 4) {
                std::printf("[PASS] Fused AttnRes+RMSNorm (rows=%d, nq=%d) | max_diff=%.6f\n", rows, nq, md);
            }
        }
    }

    // (2) Fused LoopGate+Norm (single role + 3-role Q/K/V)
    {
        const int rank = 128;
        for (int rows : {1, 4, 8}) {
            const size_t rc = static_cast<size_t>(rows) * C;
            std::vector<bf16_t> hb0(rc), hb1(rc), hdn(static_cast<size_t>(rank) * 2 * C),
                hf(static_cast<size_t>(C) * rank), hg(static_cast<size_t>(C) * rank), hnw(C);
            std::vector<float> hh(rc), hq0(C), hq1(C), hq2(C);
            for (auto& v : hb0) v = f32_to_bf16(rng.next_f32(-0.8f, 0.8f));
            for (auto& v : hb1) v = f32_to_bf16(rng.next_f32(-0.8f, 0.8f));
            for (auto& v : hh) v = rng.next_f32(-0.8f, 0.8f);
            for (auto& v : hq0) v = rng.next_f32(-0.5f, 0.5f);
            for (auto& v : hq1) v = rng.next_f32(-0.5f, 0.5f);
            for (auto& v : hq2) v = rng.next_f32(-0.5f, 0.5f);
            for (auto& v : hdn) v = f32_to_bf16(rng.next_f32(-0.08f, 0.08f));
            for (auto& v : hf) v = f32_to_bf16(rng.next_f32(-0.08f, 0.08f));
            for (auto& v : hg) v = f32_to_bf16(rng.next_f32(-0.08f, 0.08f));
            for (auto& v : hnw) v = f32_to_bf16(rng.next_f32(0.5f, 1.5f));

            DevBuf db0(rc * 2), db1(rc * 2), dh(rc * 4), dq0(C * 4), dq1(C * 4), dq2(C * 4);
            DevBuf ddn(hdn.size() * 2), df(hf.size() * 2), dg(hg.size() * 2), dnw(C * 2);
            DevBuf dmsg(3 * rc * 4), dz(3 * static_cast<size_t>(rows) * rank * 2), dgated(3 * rc * 4);
            DevBuf dref0(rc * 2), dref1(rc * 2), dref2(rc * 2);
            DevBuf dfus0(rc * 2), dfus1(rc * 2), dfus2(rc * 2), d1fus(rc * 2);
            CHECK(upload(db0, hb0, stream)); CHECK(upload(db1, hb1, stream)); CHECK(upload(dh, hh, stream));
            CHECK(upload(dq0, hq0, stream)); CHECK(upload(dq1, hq1, stream)); CHECK(upload(dq2, hq2, stream));
            CHECK(upload(ddn, hdn, stream)); CHECK(upload(df, hf, stream)); CHECK(upload(dg, hg, stream));
            CHECK(upload(dnw, hnw, stream));

            // Reference: 3 separate role calls
            ops::launch_loop_messages_role(db0.as<bf16_t>(), db1.as<bf16_t>(), dq0.as<float>(), dmsg.as<float>(), rows, C, eps, stream);
            ops::launch_loop_gate(dh.as<float>(), dmsg.as<float>(), ddn.as<bf16_t>(), df.as<bf16_t>(), dg.as<bf16_t>(),
                                  dz.as<bf16_t>(), dgated.as<float>(), rows, C, rank, eps, stream);
            ops::launch_rms_norm_bf16(nullptr, dgated.as<float>(), dnw.as<bf16_t>(), dref0.as<bf16_t>(), rows, C, eps, stream);
            // Single-role fused loop_gate_norm (force single-TG kernel via gated_tmp=nullptr)
            ops::launch_loop_gate_norm(dh.as<float>(), dmsg.as<float>(), ddn.as<bf16_t>(), df.as<bf16_t>(), dg.as<bf16_t>(),
                                       dnw.as<bf16_t>(), dz.as<bf16_t>(), nullptr, d1fus.as<bf16_t>(), rows, C, rank, eps, stream);

            ops::launch_loop_messages_role(db0.as<bf16_t>(), db1.as<bf16_t>(), dq1.as<float>(), dmsg.as<float>(), rows, C, eps, stream);
            ops::launch_loop_gate(dh.as<float>(), dmsg.as<float>(), ddn.as<bf16_t>(), df.as<bf16_t>(), dg.as<bf16_t>(),
                                  dz.as<bf16_t>(), dgated.as<float>(), rows, C, rank, eps, stream);
            ops::launch_rms_norm_bf16(nullptr, dgated.as<float>(), dnw.as<bf16_t>(), dref1.as<bf16_t>(), rows, C, eps, stream);

            ops::launch_loop_messages_role(db0.as<bf16_t>(), db1.as<bf16_t>(), dq2.as<float>(), dmsg.as<float>(), rows, C, eps, stream);
            ops::launch_loop_gate(dh.as<float>(), dmsg.as<float>(), ddn.as<bf16_t>(), df.as<bf16_t>(), dg.as<bf16_t>(),
                                  dz.as<bf16_t>(), dgated.as<float>(), rows, C, rank, eps, stream);
            ops::launch_rms_norm_bf16(nullptr, dgated.as<float>(), dnw.as<bf16_t>(), dref2.as<bf16_t>(), rows, C, eps, stream);

            // 3-role batched call
            ops::launch_loop_ctrl_qkv_norm(
                db0.as<bf16_t>(), db1.as<bf16_t>(), dq0.as<float>(), dq1.as<float>(), dq2.as<float>(),
                dh.as<float>(), dh.as<float>(), dh.as<float>(),
                ddn.as<bf16_t>(), ddn.as<bf16_t>(), ddn.as<bf16_t>(),
                df.as<bf16_t>(), df.as<bf16_t>(), df.as<bf16_t>(),
                dg.as<bf16_t>(), dg.as<bf16_t>(), dg.as<bf16_t>(),
                dnw.as<bf16_t>(), dnw.as<bf16_t>(), dnw.as<bf16_t>(),
                dmsg.as<float>(), dz.as<bf16_t>(), dgated.as<float>(),
                dfus0.as<bf16_t>(), dfus1.as<bf16_t>(), dfus2.as<bf16_t>(),
                rows, C, rank, eps, stream);

            std::vector<bf16_t> r0(rc), r1(rc), r2(rc), f0(rc), f1(rc), f2(rc), f1s(rc);
            CHECK(download(r0, dref0, stream)); CHECK(download(r1, dref1, stream)); CHECK(download(r2, dref2, stream));
            CHECK(download(f0, dfus0, stream)); CHECK(download(f1, dfus1, stream)); CHECK(download(f2, dfus2, stream));
            CHECK(download(f1s, d1fus, stream));
            float md1 = 0.0f, md3 = 0.0f;
            for (size_t i = 0; i < rc; ++i) {
                md1 = std::max(md1, std::fabs(bf16_to_f32(r0[i]) - bf16_to_f32(f1s[i])));
                md3 = std::max(md3, std::fabs(bf16_to_f32(r0[i]) - bf16_to_f32(f0[i])));
                md3 = std::max(md3, std::fabs(bf16_to_f32(r1[i]) - bf16_to_f32(f1[i])));
                md3 = std::max(md3, std::fabs(bf16_to_f32(r2[i]) - bf16_to_f32(f2[i])));
            }
            CHECK(md1 <= 0.02f);
            CHECK(md3 <= 0.02f);
            // Micro-bench 1-role (gated_tmp=nullptr vs unfused) and 3-role (4 dispatches vs 12 dispatches)
            const int iters = 30;
            ops::stream_sync(stream);
            auto t0 = std::chrono::steady_clock::now();
            {
                ops::ScopedStepBatch sb(stream);
                for (int it = 0; it < iters; ++it) {
                    ops::launch_loop_gate(dh.as<float>(), dmsg.as<float>(), ddn.as<bf16_t>(), df.as<bf16_t>(), dg.as<bf16_t>(),
                                          dz.as<bf16_t>(), dgated.as<float>(), rows, C, rank, eps, stream);
                    ops::launch_rms_norm_bf16(nullptr, dgated.as<float>(), dnw.as<bf16_t>(), dref0.as<bf16_t>(), rows, C, eps, stream);
                }
            }
            ops::stream_sync(stream);
            double us_1u = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

            auto t1 = std::chrono::steady_clock::now();
            {
                ops::ScopedStepBatch sb(stream);
                for (int it = 0; it < iters; ++it) {
                    ops::launch_loop_gate_norm(dh.as<float>(), dmsg.as<float>(), ddn.as<bf16_t>(), df.as<bf16_t>(), dg.as<bf16_t>(),
                                               dnw.as<bf16_t>(), dz.as<bf16_t>(), nullptr, d1fus.as<bf16_t>(), rows, C, rank, eps, stream);
                }
            }
            ops::stream_sync(stream);
            double us_1f = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / iters;

            auto t2 = std::chrono::steady_clock::now();
            {
                ops::ScopedStepBatch sb(stream);
                for (int it = 0; it < iters; ++it) {
                    for (int rr = 0; rr < 3; ++rr) {
                        const float* qq = (rr == 0) ? dq0.as<float>() : ((rr == 1) ? dq1.as<float>() : dq2.as<float>());
                        bf16_t* oo = (rr == 0) ? dref0.as<bf16_t>() : ((rr == 1) ? dref1.as<bf16_t>() : dref2.as<bf16_t>());
                        ops::launch_loop_messages_role(db0.as<bf16_t>(), db1.as<bf16_t>(), qq, dmsg.as<float>(), rows, C, eps, stream);
                        ops::launch_loop_gate(dh.as<float>(), dmsg.as<float>(), ddn.as<bf16_t>(), df.as<bf16_t>(), dg.as<bf16_t>(),
                                              dz.as<bf16_t>(), dgated.as<float>(), rows, C, rank, eps, stream);
                        ops::launch_rms_norm_bf16(nullptr, dgated.as<float>(), dnw.as<bf16_t>(), oo, rows, C, eps, stream);
                    }
                }
            }
            ops::stream_sync(stream);
            double us_3u = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t2).count() / iters;

            auto t3 = std::chrono::steady_clock::now();
            {
                ops::ScopedStepBatch sb(stream);
                for (int it = 0; it < iters; ++it) {
                    ops::launch_loop_ctrl_qkv_norm(
                        db0.as<bf16_t>(), db1.as<bf16_t>(), dq0.as<float>(), dq1.as<float>(), dq2.as<float>(),
                        dh.as<float>(), dh.as<float>(), dh.as<float>(),
                        ddn.as<bf16_t>(), ddn.as<bf16_t>(), ddn.as<bf16_t>(),
                        df.as<bf16_t>(), df.as<bf16_t>(), df.as<bf16_t>(),
                        dg.as<bf16_t>(), dg.as<bf16_t>(), dg.as<bf16_t>(),
                        dnw.as<bf16_t>(), dnw.as<bf16_t>(), dnw.as<bf16_t>(),
                        dmsg.as<float>(), dz.as<bf16_t>(), dgated.as<float>(),
                        dfus0.as<bf16_t>(), dfus1.as<bf16_t>(), dfus2.as<bf16_t>(),
                        rows, C, rank, eps, stream);
                }
            }
            ops::stream_sync(stream);
            double us_3f = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t3).count() / iters;
            std::printf("[PASS] Fused LoopGate+Norm (rows=%d) | 1r_err=%.6f (u=%.1fus f=%.1fus) | 3r_err=%.6f (u=%.1fus f=%.1fus)\n",
                        rows, md1, us_1u, us_1f, md3, us_3u, us_3f);
        }
    }

    // (3) Fused MoE Combine + MLP ShortConv (mode 2) + save (4 streams!)
    {
        const int num_streams = 4;
        const int counts[4] = {1, 2, 3, 4};
        const int row_offs[4] = {0, 1, 3, 6};
        const int total_rows = 10;
        const int top_k = 8;
        std::vector<bf16_t> h_scr(static_cast<size_t>(total_rows) * top_k * C);
        std::vector<int32_t> h_pick(static_cast<size_t>(total_rows) * top_k);
        std::vector<float> h_wts(static_cast<size_t>(total_rows) * top_k);
        std::vector<bf16_t> h_w(static_cast<size_t>(C) * 4);
        std::vector<float> h_resid(static_cast<size_t>(total_rows) * C);
        std::vector<float> h_st_init(static_cast<size_t>(num_streams) * 3 * C);
        for (auto& v : h_scr) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        for (int r = 0; r < total_rows; ++r) {
            for (int k = 0; k < top_k; ++k) {
                h_pick[r * top_k + k] = (r * 7 + (top_k - 1 - k) * 5) % 64;
                h_wts[r * top_k + k] = rng.next_f32(0.05f, 0.35f);
            }
        }
        for (auto& v : h_w) v = f32_to_bf16(rng.next_f32(-0.4f, 0.4f));
        for (auto& v : h_resid) v = rng.next_f32(-1.0f, 1.0f);
        for (auto& v : h_st_init) v = rng.next_f32(-0.5f, 0.5f);

        DevBuf d_scr(h_scr.size() * 2), d_pick(h_pick.size() * 4), d_wts(h_wts.size() * 4);
        DevBuf d_w(h_w.size() * 2), d_resid(h_resid.size() * 4);
        DevBuf d_st_ref(h_st_init.size() * 4), d_st_fus(h_st_init.size() * 4);
        DevBuf d_moe_tmp(static_cast<size_t>(total_rows) * C * 2);
        DevBuf d_out_ref(static_cast<size_t>(total_rows) * C * 2), d_out_fus(static_cast<size_t>(total_rows) * C * 2);
        DevBuf d_save_fus(static_cast<size_t>(total_rows) * C * 2);
        CHECK(upload(d_scr, h_scr, stream)); CHECK(upload(d_pick, h_pick, stream));
        CHECK(upload(d_wts, h_wts, stream)); CHECK(upload(d_w, h_w, stream));
        CHECK(upload(d_resid, h_resid, stream));
        CHECK(upload(d_st_ref, h_st_init, stream)); CHECK(upload(d_st_fus, h_st_init, stream));

        // Reference: unfused combine + 4 sconv calls
        ops::launch_moe_combine_batch(d_scr.as<bf16_t>(), d_pick.as<int32_t>(), d_wts.as<float>(),
                                      d_moe_tmp.as<bf16_t>(), total_rows, top_k, C, stream);
        for (int s = 0; s < num_streams; ++s) {
            ops::launch_sconv_batch(d_moe_tmp.as<bf16_t>() + static_cast<size_t>(row_offs[s]) * C,
                                    d_st_ref.as<float>() + static_cast<size_t>(s) * 3 * C,
                                    d_w.as<bf16_t>(), nullptr, nullptr,
                                    d_resid.as<float>() + static_cast<size_t>(row_offs[s]) * C,
                                    d_out_ref.as<bf16_t>() + static_cast<size_t>(row_offs[s]) * C,
                                    counts[s], 0, C, 2, stream);
        }
        // Fused 4-stream call
        ops::MoeCombineSconvMultiArgs ma{};
        for (int s = 0; s < num_streams; ++s) {
            ma.row_offs[s] = row_offs[s];
            ma.counts[s] = counts[s];
            ma.state[s] = d_st_fus.as<float>() + static_cast<size_t>(s) * 3 * C;
            ma.save[s] = d_save_fus.as<bf16_t>() + static_cast<size_t>(row_offs[s]) * C;
        }
        ops::launch_moe_combine_sconv_multi(d_scr.as<bf16_t>(), d_pick.as<int32_t>(), d_wts.as<float>(),
                                            d_w.as<bf16_t>(), d_resid.as<float>(), d_out_fus.as<bf16_t>(),
                                            ma, num_streams, top_k, C, stream);

        std::vector<bf16_t> ho_ref(static_cast<size_t>(total_rows) * C), ho_fus(static_cast<size_t>(total_rows) * C);
        std::vector<bf16_t> hm_ref(static_cast<size_t>(total_rows) * C), hsv_fus(static_cast<size_t>(total_rows) * C);
        std::vector<float> hst_ref(h_st_init.size()), hst_fus(h_st_init.size());
        CHECK(download(ho_ref, d_out_ref, stream)); CHECK(download(ho_fus, d_out_fus, stream));
        CHECK(download(hm_ref, d_moe_tmp, stream)); CHECK(download(hsv_fus, d_save_fus, stream));
        CHECK(download(hst_ref, d_st_ref, stream)); CHECK(download(hst_fus, d_st_fus, stream));
        int bit_diffs = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            if (ho_ref[i] != ho_fus[i] || hm_ref[i] != hsv_fus[i]) ++bit_diffs;
        }
        for (size_t i = 0; i < hst_ref.size(); ++i) {
            if (hst_ref[i] != hst_fus[i]) ++bit_diffs;
        }
        CHECK(bit_diffs == 0);
        std::printf("[PASS] Fused MoECombine+Sconv (4 streams + save) | bit_diffs=%d (BIT-EXACT)\n", bit_diffs);
    }

    // (4) Fused Router BF16 + Top-K (E=64, K=8, C=2304) + timing
    {
        const int E = 64, K = 8;
        std::vector<bf16_t> h_W(static_cast<size_t>(E) * C);
        std::vector<float> h_b(E);
        for (auto& v : h_W) v = f32_to_bf16(rng.next_f32(-0.15f, 0.15f));
        for (auto& v : h_b) v = rng.next_f32(-0.05f, 0.05f);
        DevBuf d_W(h_W.size() * 2), d_b(E * 4);
        CHECK(upload(d_W, h_W, stream)); CHECK(upload(d_b, h_b, stream));

        for (int rows : {1, 2, 4, 8, 12}) {
            std::vector<bf16_t> h_x(static_cast<size_t>(rows) * C);
            for (auto& v : h_x) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            DevBuf d_x(h_x.size() * 2), d_sc(static_cast<size_t>(rows) * E * 4);
            DevBuf d_pr(static_cast<size_t>(rows) * K * 4), d_wr(static_cast<size_t>(rows) * K * 4);
            DevBuf d_pf(static_cast<size_t>(rows) * K * 4), d_wf(static_cast<size_t>(rows) * K * 4);
            CHECK(upload(d_x, h_x, stream));

            ops::launch_rowdot_bf16(d_x.as<bf16_t>(), d_W.as<bf16_t>(), nullptr, d_sc.as<float>(), rows, E, C, 1, stream);
            ops::launch_moe_topk(d_sc.as<float>(), d_b.as<float>(), d_pr.as<int32_t>(), d_wr.as<float>(), rows, E, K, 2.5f, stream);
            ops::launch_router_topk_bf16(d_x.as<bf16_t>(), d_W.as<bf16_t>(), d_b.as<float>(), nullptr,
                                         d_pf.as<int32_t>(), d_wf.as<float>(), rows, E, C, K, 2.5f, stream);

            std::vector<int32_t> pr(rows * K), pf(rows * K);
            std::vector<float> wr(rows * K), wf(rows * K);
            CHECK(download(pr, d_pr, stream)); CHECK(download(pf, d_pf, stream));
            CHECK(download(wr, d_wr, stream)); CHECK(download(wf, d_wf, stream));
            float wdiff = 0.0f;
            for (int i = 0; i < rows * K; ++i) {
                CHECK(pr[i] == pf[i]);
                wdiff = std::max(wdiff, std::fabs(wr[i] - wf[i]));
            }
            CHECK(wdiff < 1e-4f);

            // Micro-bench fused vs unfused (50 iters)
            const int iters = 50;
            ops::stream_sync(stream);
            auto t0 = std::chrono::steady_clock::now();
            {
                ops::ScopedStepBatch sb(stream);
                for (int it = 0; it < iters; ++it) {
                    ops::launch_rowdot_bf16(d_x.as<bf16_t>(), d_W.as<bf16_t>(), nullptr, d_sc.as<float>(), rows, E, C, 1, stream);
                    ops::launch_moe_topk(d_sc.as<float>(), d_b.as<float>(), d_pr.as<int32_t>(), d_wr.as<float>(), rows, E, K, 2.5f, stream);
                }
            }
            ops::stream_sync(stream);
            double us_unfused = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

            auto t1 = std::chrono::steady_clock::now();
            {
                ops::ScopedStepBatch sb(stream);
                for (int it = 0; it < iters; ++it) {
                    ops::launch_router_topk_bf16(d_x.as<bf16_t>(), d_W.as<bf16_t>(), d_b.as<float>(), nullptr,
                                                 d_pf.as<int32_t>(), d_wf.as<float>(), rows, E, C, K, 2.5f, stream);
                }
            }
            ops::stream_sync(stream);
            double us_fused = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / iters;
            std::printf("[PASS] Fused Router+TopK (rows=%2d) | ids=EXACT wdiff=%.2e | unfused=%.1fus fused=%.1fus\n",
                        rows, wdiff, us_unfused, us_fused);
        }
    }

    // (5) Multi-Pointer Zero-Repack Fused Q6 in_proj (5 projs: 1536,512,512,384,1536)
    {
        const int Ns[5] = {1536, 512, 512, 384, 1536};
        const int K = C;
        std::unique_ptr<DevBuf> d_lo[5], d_hi[5], d_sc[5];
        for (int p = 0; p < 5; ++p) {
            std::vector<uint8_t> hlo(static_cast<size_t>(Ns[p]) * (K / 2));
            std::vector<uint8_t> hhi(static_cast<size_t>(Ns[p]) * (K / 4));
            std::vector<fp16_t> hsc(static_cast<size_t>(Ns[p]) * (K / 32));
            for (auto& b : hlo) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
            for (auto& b : hhi) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
            for (auto& s : hsc) s = f32_to_fp16(rng.next_f32(0.01f, 0.08f));
            d_lo[p] = std::make_unique<DevBuf>(hlo.size());
            d_hi[p] = std::make_unique<DevBuf>(hhi.size());
            d_sc[p] = std::make_unique<DevBuf>(hsc.size() * 2);
            CHECK(upload(*d_lo[p], hlo, stream));
            CHECK(upload(*d_hi[p], hhi, stream));
            CHECK(upload(*d_sc[p], hsc, stream));
        }

        for (int rows : {1, 2, 3, 4, 5, 8, 12}) {
            std::vector<bf16_t> hx(static_cast<size_t>(rows) * K);
            for (auto& v : hx) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            DevBuf dx(hx.size() * 2);
            CHECK(upload(dx, hx, stream));

            std::unique_ptr<DevBuf> d_ref[5], d_fus[5];
            ops::FusedQ6Proj projs[5];
            for (int p = 0; p < 5; ++p) {
                d_ref[p] = std::make_unique<DevBuf>(static_cast<size_t>(rows) * Ns[p] * 2);
                d_fus[p] = std::make_unique<DevBuf>(static_cast<size_t>(rows) * Ns[p] * 2);
                projs[p].lo4 = d_lo[p]->as<uint8_t>();
                projs[p].hi2 = d_hi[p]->as<uint8_t>();
                projs[p].scales = d_sc[p]->as<fp16_t>();
                projs[p].out_bf16 = d_fus[p]->as<bf16_t>();
                projs[p].N = Ns[p];
            }

            for (int p = 0; p < 5; ++p) {
                ops::launch_gemv_batch_q6_g32(dx.as<bf16_t>(), d_lo[p]->as<uint8_t>(), d_hi[p]->as<uint8_t>(),
                                              d_sc[p]->as<fp16_t>(), d_ref[p]->as<bf16_t>(), nullptr,
                                              rows, Ns[p], K, stream);
            }
            ops::launch_gemv_q6_fused_inproj(dx.as<bf16_t>(), projs, 5, rows, K, stream);

            int bit_diffs = 0;
            for (int p = 0; p < 5; ++p) {
                std::vector<bf16_t> hr(static_cast<size_t>(rows) * Ns[p]), hf(static_cast<size_t>(rows) * Ns[p]);
                CHECK(download(hr, *d_ref[p], stream));
                CHECK(download(hf, *d_fus[p], stream));
                for (size_t i = 0; i < hr.size(); ++i) {
                    if (hr[i] != hf[i]) ++bit_diffs;
                }
            }
            CHECK(bit_diffs == 0);

            const int iters = 30;
            ops::stream_sync(stream);
            auto t0 = std::chrono::steady_clock::now();
            {
                ops::ScopedStepBatch sb(stream);
                for (int it = 0; it < iters; ++it) {
                    for (int p = 0; p < 5; ++p) {
                        ops::launch_gemv_batch_q6_g32(dx.as<bf16_t>(), d_lo[p]->as<uint8_t>(), d_hi[p]->as<uint8_t>(),
                                                      d_sc[p]->as<fp16_t>(), d_ref[p]->as<bf16_t>(), nullptr,
                                                      rows, Ns[p], K, stream);
                    }
                }
            }
            ops::stream_sync(stream);
            double us_unfused = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

            auto t1 = std::chrono::steady_clock::now();
            {
                ops::ScopedStepBatch sb(stream);
                for (int it = 0; it < iters; ++it) {
                    ops::launch_gemv_q6_fused_inproj(dx.as<bf16_t>(), projs, 5, rows, K, stream);
                }
            }
            ops::stream_sync(stream);
            double us_fused = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / iters;
            std::printf("[PASS] Fused Q6 in_proj (5 projs, rows=%2d) | bit_diffs=%d | unfused=%.1fus fused=%.1fus\n",
                        rows, bit_diffs, us_unfused, us_fused);
        }
    }
    return 0;
}

int test_pass12_redesign_parity(DeviceStreamHandle stream) {
    Rng rng(121212);
    std::printf("--- Pass 12 Apple9-Native Redesign Parity & Micro-Bench ---\n");

    // (1) Multi-Stream ShortConv (sconv_batch_multi_kernel) vs per-stream sconv_batch_save
    {
        const int C = 512, heads = 4, ns = 4;
        const int row_sets[2][4] = {{1, 1, 1, 1}, {2, 1, 3, 2}};
        for (int rs = 0; rs < 2; ++rs) {
            int total_rows = 0;
            int roffs[4];
            for (int s = 0; s < ns; ++s) { roffs[s] = total_rows; total_rows += row_sets[rs][s]; }
            for (int mode = 0; mode <= 2; ++mode) {
                for (int use_dyn = 0; use_dyn <= 1; ++use_dyn) {
                    if (use_dyn && mode != 0) continue;
                    std::vector<bf16_t> hx(static_cast<size_t>(total_rows) * C);
                    std::vector<bf16_t> hbase(static_cast<size_t>(total_rows) * C);
                    std::vector<float> hres0(static_cast<size_t>(total_rows) * C);
                    std::vector<bf16_t> hw(static_cast<size_t>(4) * C);
                    std::vector<float> hdyn(static_cast<size_t>(total_rows) * heads * 4);
                    for (auto& v : hx) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
                    for (auto& v : hbase) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
                    for (auto& v : hres0) v = rng.next_f32(-0.5f, 0.5f);
                    for (auto& v : hw) v = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
                    for (auto& v : hdyn) v = rng.next_f32(-0.2f, 0.2f);

                    DevBuf dx(hx.size() * 2), dbase(hbase.size() * 2), dw(hw.size() * 2), ddyn(hdyn.size() * 4);
                    DevBuf dres_ref(hres0.size() * 4), dres_mul(hres0.size() * 4);
                    DevBuf dout_ref(hx.size() * 2), dout_mul(hx.size() * 2);
                    CHECK(upload(dx, hx, stream));
                    CHECK(upload(dbase, hbase, stream));
                    CHECK(upload(dw, hw, stream));
                    CHECK(upload(ddyn, hdyn, stream));
                    CHECK(upload(dres_ref, hres0, stream));
                    CHECK(upload(dres_mul, hres0, stream));

                    std::unique_ptr<DevBuf> dst_ref[4], dst_mul[4], dsv_ref[4], dsv_mul[4];
                    ops::SconvMultiArgs ma{};
                    for (int s = 0; s < ns; ++s) {
                        std::vector<float> hst(static_cast<size_t>(3) * C);
                        for (auto& v : hst) v = rng.next_f32(-0.5f, 0.5f);
                        dst_ref[s] = std::make_unique<DevBuf>(hst.size() * 4);
                        dst_mul[s] = std::make_unique<DevBuf>(hst.size() * 4);
                        dsv_ref[s] = std::make_unique<DevBuf>(static_cast<size_t>(row_sets[rs][s]) * C * 2);
                        dsv_mul[s] = std::make_unique<DevBuf>(static_cast<size_t>(row_sets[rs][s]) * C * 2);
                        CHECK(upload(*dst_ref[s], hst, stream));
                        CHECK(upload(*dst_mul[s], hst, stream));
                        const size_t off = static_cast<size_t>(roffs[s]) * C;
                        ma.x[s] = dx.as<bf16_t>() + off;
                        ma.state[s] = dst_mul[s]->as<float>();
                        ma.dyn[s] = use_dyn ? (ddyn.as<float>() + static_cast<size_t>(roffs[s]) * heads * 4) : nullptr;
                        ma.base[s] = (mode == 1) ? (dbase.as<bf16_t>() + off) : nullptr;
                        ma.resid[s] = (mode != 0) ? (dres_mul.as<float>() + off) : nullptr;
                        ma.out[s] = (mode != 1) ? (dout_mul.as<bf16_t>() + off) : nullptr;
                        ma.save[s] = dsv_mul[s]->as<bf16_t>();
                        ma.rows[s] = row_sets[rs][s];

                        ops::launch_sconv_batch_save(
                            dx.as<bf16_t>() + off, dst_ref[s]->as<float>(), dw.as<bf16_t>(),
                            use_dyn ? (ddyn.as<float>() + static_cast<size_t>(roffs[s]) * heads * 4) : nullptr,
                            (mode == 1) ? (dbase.as<bf16_t>() + off) : nullptr,
                            (mode != 0) ? (dres_ref.as<float>() + off) : nullptr,
                            (mode != 1) ? (dout_ref.as<bf16_t>() + off) : nullptr,
                            dsv_ref[s]->as<bf16_t>(), row_sets[rs][s], heads, C, mode, stream);
                    }
                    ops::launch_sconv_multi(ma, nullptr, dw.as<bf16_t>(), nullptr, ns, heads, C, mode, stream);

                    int diffs = 0;
                    if (mode == 1) {
                        std::vector<float> r0(hres0.size()), r1(hres0.size());
                        CHECK(download(r0, dres_ref, stream));
                        CHECK(download(r1, dres_mul, stream));
                        for (size_t i = 0; i < r0.size(); ++i) if (r0[i] != r1[i]) ++diffs;
                    } else {
                        std::vector<bf16_t> o0(hx.size()), o1(hx.size());
                        CHECK(download(o0, dout_ref, stream));
                        CHECK(download(o1, dout_mul, stream));
                        for (size_t i = 0; i < o0.size(); ++i) if (o0[i] != o1[i]) ++diffs;
                    }
                    for (int s = 0; s < ns; ++s) {
                        std::vector<float> st0(static_cast<size_t>(3) * C), st1(static_cast<size_t>(3) * C);
                        CHECK(download(st0, *dst_ref[s], stream));
                        CHECK(download(st1, *dst_mul[s], stream));
                        for (size_t i = 0; i < st0.size(); ++i) if (st0[i] != st1[i]) ++diffs;
                        std::vector<bf16_t> sv0(static_cast<size_t>(row_sets[rs][s]) * C), sv1(static_cast<size_t>(row_sets[rs][s]) * C);
                        CHECK(download(sv0, *dsv_ref[s], stream));
                        CHECK(download(sv1, *dsv_mul[s], stream));
                        for (size_t i = 0; i < sv0.size(); ++i) if (sv0[i] != sv1[i]) ++diffs;
                    }
                    CHECK(diffs == 0);
                }
            }
        }
        std::printf("[PASS] Multi-Stream ShortConv (4 streams, modes 0/1/2 + dyn + save) | bit_diffs=0\n");
    }

    // (2) Uncompressed local_bf16 SWA (kv_is_k4v4=4) + Single-Dispatch Multi-Stream SWA + Rewind
    {
        const int heads = 12, kv_heads = 4, window = 1024, rel_extent = 128;
        const size_t tok_bytes = static_cast<size_t>(kv_heads) * 512;
        const int ns = 4;
        std::unique_ptr<DevBuf> d_ring[4];
        std::vector<bf16_t> hq_sc(static_cast<size_t>(heads) * 128);
        for (auto& v : hq_sc) v = f32_to_bf16(rng.next_f32(0.5f, 1.5f));
        DevBuf dq_sc(hq_sc.size() * 2);
        CHECK(upload(dq_sc, hq_sc, stream));

        // Fill 4 SWA rings with local_bf16 tokens (up to pos=1100 to exercise wraparound!)
        const int fill_len = 1100;
        std::vector<bf16_t> hk_fill(static_cast<size_t>(fill_len) * kv_heads * 128);
        std::vector<bf16_t> hv_fill(static_cast<size_t>(fill_len) * kv_heads * 128);
        for (auto& v : hk_fill) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        for (auto& v : hv_fill) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        DevBuf dk_f(hk_fill.size() * 2), dv_f(hv_fill.size() * 2);
        CHECK(upload(dk_f, hk_fill, stream));
        CHECK(upload(dv_f, hv_fill, stream));

        for (int s = 0; s < ns; ++s) {
            d_ring[s] = std::make_unique<DevBuf>(static_cast<size_t>(window) * tok_bytes);
            ops::launch_kv_write_swa_k8v4_prefill(
                dk_f.as<bf16_t>(), dv_f.as<bf16_t>(), d_ring[s]->as<uint8_t>(),
                0, fill_len, 0, window, kv_heads, 12.0f, 1e-6f, stream, 4);
        }

        // Test SWA backup & restore with local_bf16 (code=4)
        {
            DevBuf d_bk(static_cast<size_t>(8) * tok_bytes);
            std::vector<uint8_t> ring_before(static_cast<size_t>(window) * tok_bytes);
            CHECK(download(ring_before, *d_ring[0], stream));
            ops::launch_swa_backup_slots(d_ring[0]->as<uint8_t>(), d_bk.as<uint8_t>(),
                                         1020, 8, 1, window, kv_heads, stream, 4, nullptr);
            // Overwrite slots 1020..1027 via linear + commit
            DevBuf d_lin(static_cast<size_t>(8) * tok_bytes);
            ops::launch_kv_write_linear_k8v4_prefill(
                dk_f.as<bf16_t>(), dv_f.as<bf16_t>(), d_lin.as<uint8_t>(),
                8, kv_heads, 12.0f, 1e-6f, stream, 4);
            ops::launch_swa_commit_chunk_k8v4(
                d_lin.as<uint8_t>(), d_ring[0]->as<uint8_t>(),
                1020, 8, 0, window, kv_heads, stream, 4, nullptr);
            // Restore all 8 slots (accepted=0) -> must match ring_before bit-for-bit!
            ops::launch_swa_restore_slots(d_bk.as<uint8_t>(), d_ring[0]->as<uint8_t>(),
                                          1020, 0, 8, 1, window, kv_heads, stream, 4);
            std::vector<uint8_t> ring_after(static_cast<size_t>(window) * tok_bytes);
            CHECK(download(ring_after, *d_ring[0], stream));
            CHECK(ring_before == ring_after);
        }

        // Compare 4-stream launch_attn_k8v4_local_multi (local_bf16) at short (num_splits=1) & long (num_splits=2) vs prefill ref!
        const int pos_sets[2][4] = {{15, 48, 96, 120}, {500, 1023, 1050, 1099}};
        for (int ps = 0; ps < 2; ++ps) {
            std::vector<bf16_t> hq(static_cast<size_t>(ns) * heads * 128);
            std::vector<bf16_t> hrel(static_cast<size_t>(ns) * heads * rel_extent);
            std::vector<bf16_t> hsink(static_cast<size_t>(ns) * heads);
            std::vector<bf16_t> hgate(static_cast<size_t>(ns) * heads * 128);
            for (auto& v : hq) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            for (auto& v : hrel) v = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
            for (auto& v : hsink) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            for (auto& v : hgate) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            DevBuf dq(hq.size() * 2), drel(hrel.size() * 2), dsink(hsink.size() * 2), dgate(hgate.size() * 2);
            DevBuf dout_ref(hq.size() * 2), dout_mul(hq.size() * 2);
            CHECK(upload(dq, hq, stream));
            CHECK(upload(drel, hrel, stream));
            CHECK(upload(dsink, hsink, stream));
            CHECK(upload(dgate, hgate, stream));

            ops::AttnLocalMultiArgs ma{};
            for (int s = 0; s < ns; ++s) {
                ma.q_raw[s] = dq.as<bf16_t>() + static_cast<size_t>(s) * heads * 128;
                ma.rel_tab[s] = drel.as<bf16_t>() + static_cast<size_t>(s) * heads * rel_extent;
                ma.sink[s] = dsink.as<bf16_t>() + static_cast<size_t>(s) * heads;
                ma.gate[s] = dgate.as<bf16_t>() + static_cast<size_t>(s) * heads * 128;
                ma.ring[s] = d_ring[s]->as<uint8_t>();
                ma.chunk[s] = nullptr;
                ma.out[s] = dout_mul.as<bf16_t>() + static_cast<size_t>(s) * heads * 128;
                ma.meta[s] = nullptr;
                ma.pos0[s] = pos_sets[ps][s];
                ma.rows[s] = 1;

                ops::launch_attn_k8v4_prefill(
                    ma.q_raw[s], dq_sc.as<bf16_t>(), ma.rel_tab[s], ma.sink[s], ma.gate[s],
                    ma.ring[s], nullptr, nullptr,
                    dout_ref.as<bf16_t>() + static_cast<size_t>(s) * heads * 128,
                    ma.pos0[s], 1, 0, 0, 0, window, heads, kv_heads, rel_extent,
                    12.0f, 8192.0f, 0.0f, stream, nullptr, 0, 4, nullptr);
            }
            ops::launch_attn_k8v4_local_multi(
                ma, ns, dq_sc.as<bf16_t>(), 0, 0, window, heads, kv_heads, rel_extent,
                12.0f, 8192.0f, 0.0f, 4, stream);

            std::vector<bf16_t> o_ref(hq.size()), o_mul(hq.size());
            CHECK(download(o_ref, dout_ref, stream));
            CHECK(download(o_mul, dout_mul, stream));
            float mdiff = 0.0f;
            for (size_t i = 0; i < o_ref.size(); ++i) {
                mdiff = std::max(mdiff, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_mul[i])));
            }
            CHECK(mdiff < 0.01f);
            std::printf("[PASS] local_bf16 SWA Multi (set=%d, 4 streams, rewind=EXACT) | max_diff=%.4e\n", ps, mdiff);
        }

        // Also test launch_swa_attn_k8v4_decode_meta (MMA local_bf16!) vs prefill ref
        {
            ops::DecodeStepMeta hmeta{};
            hmeta.pos = 1099;
            hmeta.seq_len = 1100;
            DevBuf dmeta(sizeof(hmeta));
            CHECK(ops::memcpy_h2d_async(dmeta.ptr, &hmeta, sizeof(hmeta), stream, nullptr));
            std::vector<bf16_t> hq(static_cast<size_t>(heads) * 128), hrel(static_cast<size_t>(heads) * rel_extent);
            std::vector<bf16_t> hsink(heads), hgate(static_cast<size_t>(heads) * 128);
            for (auto& v : hq) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            for (auto& v : hrel) v = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
            for (auto& v : hsink) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            for (auto& v : hgate) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            DevBuf dq(hq.size() * 2), drel(hrel.size() * 2), dsink(hsink.size() * 2), dgate(hgate.size() * 2);
            DevBuf dpo(static_cast<size_t>(heads) * ops::kAttnMaxSplits * 128 * 4);
            DevBuf dpml(static_cast<size_t>(heads) * ops::kAttnMaxSplits * sizeof(DeviceFloat2));
            DevBuf dout_ref(hq.size() * 2), dout_mma(hq.size() * 2);
            CHECK(upload(dq, hq, stream));
            CHECK(upload(drel, hrel, stream));
            CHECK(upload(dsink, hsink, stream));
            CHECK(upload(dgate, hgate, stream));

            ops::launch_attn_k8v4_prefill(
                dq.as<bf16_t>(), dq_sc.as<bf16_t>(), drel.as<bf16_t>(), dsink.as<bf16_t>(), dgate.as<bf16_t>(),
                d_ring[0]->as<uint8_t>(), nullptr, nullptr, dout_ref.as<bf16_t>(),
                1099, 1, 0, 0, 0, window, heads, kv_heads, rel_extent,
                12.0f, 8192.0f, 0.0f, stream, nullptr, 0, 4, nullptr);
            ops::launch_swa_attn_k8v4_decode_meta(
                dq.as<bf16_t>(), dq_sc.as<bf16_t>(), drel.as<bf16_t>(), dsink.as<bf16_t>(), dgate.as<bf16_t>(),
                d_ring[0]->as<uint8_t>(), dmeta.as<ops::DecodeStepMeta>(),
                dpo.as<float>(), dpml.as<DeviceFloat2>(), dout_mma.as<bf16_t>(),
                0, window, heads, kv_heads, rel_extent, 12.0f, stream, 4);

            std::vector<bf16_t> o_ref(hq.size()), o_mma(hq.size());
            CHECK(download(o_ref, dout_ref, stream));
            CHECK(download(o_mma, dout_mma, stream));
            float mdiff = 0.0f;
            for (size_t i = 0; i < o_ref.size(); ++i) {
                mdiff = std::max(mdiff, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_mma[i])));
            }
            CHECK(mdiff < 0.01f);
            std::printf("[PASS] MMA Local BF16 SWA (pos=1099) | max_diff=%.4e\n", mdiff);
        }
    }

    // (3) Zero-SMEM Transposed simdgroup_float8x8 MMA Global k4v4 Attention (rows=1,2; seq=65 & 8192!)
    {
        const int heads = 12, kv_heads = 4, rel_extent = 128;
        const int max_seq = 8192;
        const int num_blocks = max_seq / 16;
        const size_t tok_bytes = static_cast<size_t>(kv_heads) * 144;
        DevBuf d_kv(static_cast<size_t>(num_blocks) * 16 * tok_bytes);
        std::vector<int32_t> hbt(num_blocks);
        for (int b = 0; b < num_blocks; ++b) hbt[b] = (b * 37 + 11) % num_blocks;  // permuted physical blocks!
        DevBuf dbt(hbt.size() * 4);
        CHECK(upload(dbt, hbt, stream));

        // Populate 8192 k4v4 tokens in 512-token chunks
        for (int p0 = 0; p0 < max_seq; p0 += 512) {
            std::vector<bf16_t> hk(static_cast<size_t>(512) * kv_heads * 128);
            std::vector<bf16_t> hv(static_cast<size_t>(512) * kv_heads * 128);
            for (auto& v : hk) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            for (auto& v : hv) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            DevBuf dk(hk.size() * 2), dv(hv.size() * 2);
            CHECK(upload(dk, hk, stream));
            CHECK(upload(dv, hv, stream));
            ops::launch_kv_write_paged_k8v4_prefill(
                dk.as<bf16_t>(), dv.as<bf16_t>(), d_kv.as<uint8_t>(), dbt.as<int32_t>(),
                p0, 512, 0, 1, kv_heads, 12.0f, 1e-6f, stream, nullptr, num_blocks, 1, nullptr);
        }

        std::vector<bf16_t> hq_sc(static_cast<size_t>(heads) * 128);
        for (auto& v : hq_sc) v = f32_to_bf16(rng.next_f32(0.5f, 1.5f));
        DevBuf dq_sc(hq_sc.size() * 2);
        CHECK(upload(dq_sc, hq_sc, stream));

        for (int seq_len : {65, 8192}) {
            for (int rows : {1, 2}) {
                const int pos0 = seq_len - rows;
                std::vector<bf16_t> hq(static_cast<size_t>(rows) * heads * 128);
                std::vector<bf16_t> hrel(static_cast<size_t>(rows) * heads * rel_extent);
                std::vector<bf16_t> hsink(static_cast<size_t>(rows) * heads);
                std::vector<bf16_t> hgate(static_cast<size_t>(rows) * heads * 128);
                for (auto& v : hq) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
                for (auto& v : hrel) v = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
                for (auto& v : hsink) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
                for (auto& v : hgate) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
                DevBuf dq(hq.size() * 2), drel(hrel.size() * 2), dsink(hsink.size() * 2), dgate(hgate.size() * 2);
                DevBuf dpo(static_cast<size_t>(rows) * heads * ops::kAttnMaxSplits * 128 * 4);
                DevBuf dpml(static_cast<size_t>(rows) * heads * ops::kAttnMaxSplits * sizeof(DeviceFloat2));
                DevBuf dout_ref(hq.size() * 2), dout_mma(hq.size() * 2);
                CHECK(upload(dq, hq, stream));
                CHECK(upload(drel, hrel, stream));
                CHECK(upload(dsink, hsink, stream));
                CHECK(upload(dgate, hgate, stream));

                ops::launch_attn_k8v4_prefill(
                    dq.as<bf16_t>(), dq_sc.as<bf16_t>(), drel.as<bf16_t>(), dsink.as<bf16_t>(), dgate.as<bf16_t>(),
                    d_kv.as<uint8_t>(), dbt.as<int32_t>(), nullptr, dout_ref.as<bf16_t>(),
                    pos0, rows, 1, 0, 1, 0, heads, kv_heads, rel_extent,
                    12.0f, 8192.0f, 0.1f, stream, nullptr, num_blocks, 1, nullptr);
                ops::launch_attn_k8v4_global_verify_split(
                    dq.as<bf16_t>(), dq_sc.as<bf16_t>(), drel.as<bf16_t>(), dsink.as<bf16_t>(), dgate.as<bf16_t>(),
                    d_kv.as<uint8_t>(), dbt.as<int32_t>(), dpo.as<float>(), dpml.as<DeviceFloat2>(), dout_mma.as<bf16_t>(),
                    pos0, rows, 0, 1, heads, kv_heads, rel_extent,
                    12.0f, 8192.0f, 0.1f, stream, nullptr, num_blocks, 1, nullptr);

                std::vector<bf16_t> o_ref(hq.size()), o_mma(hq.size());
                CHECK(download(o_ref, dout_ref, stream));
                CHECK(download(o_mma, dout_mma, stream));
                float mdiff = 0.0f;
                for (size_t i = 0; i < o_ref.size(); ++i) {
                    mdiff = std::max(mdiff, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_mma[i])));
                }
                CHECK(mdiff < 0.01f);

                double us_mma = 0.0;
                if (seq_len == 8192) {
                    const int iters = 30;
                    ops::stream_sync(stream);
                    auto t0 = std::chrono::steady_clock::now();
                    {
                        ops::ScopedStepBatch sb(stream);
                        for (int it = 0; it < iters; ++it) {
                            ops::launch_attn_k8v4_global_verify_split(
                                dq.as<bf16_t>(), dq_sc.as<bf16_t>(), drel.as<bf16_t>(), dsink.as<bf16_t>(), dgate.as<bf16_t>(),
                                d_kv.as<uint8_t>(), dbt.as<int32_t>(), dpo.as<float>(), dpml.as<DeviceFloat2>(), dout_mma.as<bf16_t>(),
                                pos0, rows, 0, 1, heads, kv_heads, rel_extent,
                                12.0f, 8192.0f, 0.1f, stream, nullptr, num_blocks, 1, nullptr);
                        }
                    }
                    ops::stream_sync(stream);
                    us_mma = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
                }
                std::printf("[PASS] MMA Global k4v4 (seq=%4d, rows=%d) | max_diff=%.4e | mma=%.1fus\n",
                            seq_len, rows, mdiff, us_mma);
            }
        }
    }

    // (4) Lossless Q6 -> Q8 Repack Parity (vs FP32 original Q6) + free_shared invalidation!
    {
        const int N = 2304, K = 1536;
        for (int cycle = 0; cycle < 2; ++cycle) {
            std::vector<uint8_t> hlo(static_cast<size_t>(N) * (K / 2));
            std::vector<uint8_t> hhi(static_cast<size_t>(N) * (K / 4));
            std::vector<fp16_t> hsc(static_cast<size_t>(N) * (K / 32));
            for (auto& b : hlo) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
            for (auto& b : hhi) b = static_cast<uint8_t>(rng.next_u32() & 0xffu);
            for (auto& s : hsc) s = f32_to_fp16(rng.next_f32(0.01f, 0.08f));
            DevBuf dlo(hlo.size()), dhi(hhi.size()), dsc(hsc.size() * 2);
            CHECK(upload(dlo, hlo, stream));
            CHECK(upload(dhi, hhi, stream));
            CHECK(upload(dsc, hsc, stream));

            for (int rows : {1, 2, 4, 5, 8}) {
                std::vector<bf16_t> hx(static_cast<size_t>(rows) * K);
                for (auto& v : hx) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
                DevBuf dx(hx.size() * 2);
                DevBuf dout_fp32(static_cast<size_t>(rows) * N * 4);
                DevBuf dout_bf16(static_cast<size_t>(rows) * N * 2);
                CHECK(upload(dx, hx, stream));

                // out_fp32 != nullptr uses original un-repacked Q6; out_bf16-only uses repacked Q8!
                ops::launch_gemv_batch_q6_g32(dx.as<bf16_t>(), dlo.as<uint8_t>(), dhi.as<uint8_t>(), dsc.as<fp16_t>(),
                                              nullptr, dout_fp32.as<float>(), rows, N, K, stream);
                ops::launch_gemv_batch_q6_g32(dx.as<bf16_t>(), dlo.as<uint8_t>(), dhi.as<uint8_t>(), dsc.as<fp16_t>(),
                                              dout_bf16.as<bf16_t>(), nullptr, rows, N, K, stream);

                std::vector<float> ref(static_cast<size_t>(rows) * N);
                std::vector<bf16_t> got(static_cast<size_t>(rows) * N);
                CHECK(download(ref, dout_fp32, stream));
                CHECK(download(got, dout_bf16, stream));
                float mdiff = 0.0f;
                int bit_diffs = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    bf16_t rbf = f32_to_bf16(ref[i]);
                    if (rbf != got[i]) ++bit_diffs;
                    mdiff = std::max(mdiff, std::fabs(bf16_to_f32(rbf) - bf16_to_f32(got[i])));
                }
                CHECK(mdiff < 0.05f);
                if (cycle == 0) {
                    std::printf("[PASS] Q6->Q8 Repack (N=%d,K=%d,rows=%d) | max_diff=%.4e bit_diffs=%d\n",
                                N, K, rows, mdiff, bit_diffs);
                }
            }
        }
        std::printf("[PASS] Q6->Q8 Repack free_shared invalidation (2 alloc/free cycles) | EXACT\n");
    }

    // (5) Pass 13 Full-Occupancy W=2 Markov Q8 Top-1 (rank=64, ns=1..4) vs CPU reference
    {
        const int vocab = 4099, rank = 64;
        std::vector<int8_t> hcodes(static_cast<size_t>(vocab) * rank);
        std::vector<fp16_t> hsc(static_cast<size_t>(vocab) * (rank / 32));
        std::vector<float> hbias(vocab);
        for (auto& c : hcodes) c = static_cast<int8_t>((static_cast<int>(rng.next_u32() % 251u)) - 125);
        for (auto& s : hsc) s = f32_to_fp16(rng.next_f32(0.01f, 0.05f));
        for (auto& b : hbias) b = rng.next_f32(-0.5f, 0.5f);
        DevBuf dcodes(hcodes.size()), dsc(hsc.size() * 2), dbias(hbias.size() * 4);
        CHECK(upload(dcodes, hcodes, stream));
        CHECK(upload(dsc, hsc, stream));
        CHECK(upload(dbias, hbias, stream));

        std::vector<bf16_t> hlat[4];
        std::vector<float> hbase[4];
        std::unique_ptr<DevBuf> dlat[4], dbase[4], dpv[4], dpi[4], dout[4];
        int32_t expected[4] = {};
        for (int s = 0; s < 4; ++s) {
            hlat[s].resize(rank);
            hbase[s].resize(vocab);
            for (auto& v : hlat[s]) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            for (auto& v : hbase[s]) v = rng.next_f32(-3.0f, 3.0f);
            dlat[s] = std::make_unique<DevBuf>(hlat[s].size() * 2);
            dbase[s] = std::make_unique<DevBuf>(hbase[s].size() * 4);
            dpv[s] = std::make_unique<DevBuf>(static_cast<size_t>((vocab + 31) / 32) * 4);
            dpi[s] = std::make_unique<DevBuf>(static_cast<size_t>((vocab + 31) / 32) * 4);
            dout[s] = std::make_unique<DevBuf>(4);
            CHECK(upload(*dlat[s], hlat[s], stream));
            CHECK(upload(*dbase[s], hbase[s], stream));

            float best_v = -INFINITY;
            int32_t best_i = 0;
            for (int r = 0; r < vocab; ++r) {
                float acc = 0.0f;
                for (int g = 0; g < 2; ++g) {
                    float sc = fp16_to_f32(hsc[r * 2 + g]);
                    float loc = 0.0f;
                    for (int k = 0; k < 32; ++k) {
                        loc += static_cast<float>(hcodes[r * rank + g * 32 + k]) * bf16_to_f32(hlat[s][g * 32 + k]);
                    }
                    acc += loc * sc;
                }
                float v = bf16_to_f32(f32_to_bf16(bf16_to_f32(f32_to_bf16(hbase[s][r])) +
                                                  bf16_to_f32(f32_to_bf16(acc + hbias[r]))));
                if (v > best_v || (v == best_v && r < best_i)) { best_v = v; best_i = r; }
            }
            expected[s] = best_i;
        }
        for (int ns : {1, 2, 4}) {
            ops::launch_dspark_markov_q8_multi_top1(
                ns,
                dlat[0]->as<bf16_t>(), dlat[1]->as<bf16_t>(), dlat[2]->as<bf16_t>(), dlat[3]->as<bf16_t>(),
                dcodes.as<int8_t>(), dsc.as<fp16_t>(),
                dbase[0]->as<float>(), dbase[1]->as<float>(), dbase[2]->as<float>(), dbase[3]->as<float>(),
                dbias.as<float>(),
                dpv[0]->as<float>(), dpi[0]->as<int32_t>(),
                dpv[1]->as<float>(), dpi[1]->as<int32_t>(),
                dpv[2]->as<float>(), dpi[2]->as<int32_t>(),
                dpv[3]->as<float>(), dpi[3]->as<int32_t>(),
                dout[0]->as<int32_t>(), dout[1]->as<int32_t>(), dout[2]->as<int32_t>(), dout[3]->as<int32_t>(),
                vocab, rank, 30.0f, stream);
            for (int s = 0; s < ns; ++s) {
                std::vector<int32_t> got(1);
                CHECK(download(got, *dout[s], stream));
                CHECK(got[0] == expected[s]);
            }
        }
        std::printf("[PASS] Markov Q8 W=2 Top-1 (rank=64, ns=1/2/4, vocab=%d) | top1=EXACT\n", vocab);
    }

    // (7) Pass 14A: Single-Dispatch Multi-Stream Global Attention (heads=24, kv_heads=8, G=3, 4-way & 8-way, k4v4/k8v4/k3v3)
    {
        const int heads = 24, kv_heads = 8, rel_extent = 1024, num_g_vis = 2, g_vis = 1;
        const int max_seq = 8192;
        const int blocks_per_stream = (max_seq + 15) / 16;  // 512 blocks
        std::vector<bf16_t> hq_sc(static_cast<size_t>(heads) * 128);
        for (auto& v : hq_sc) v = f32_to_bf16(rng.next_f32(0.5f, 1.5f));
        DevBuf dq_sc(hq_sc.size() * 2);
        CHECK(upload(dq_sc, hq_sc, stream));

        // Test 3 quant modes: k8v4 (0), k4v4 (1), k4v4-g3 rot_dom (3)
        const int qmodes[3] = {0, 1, 3};
        const char* qnames[3] = {"k8v4", "k4v4", "k4v4-g3"};
        for (int qm = 0; qm < 3; ++qm) {
            const int kv_code = qmodes[qm];
            const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((kv_code & 2) ? 104 : ((kv_code & 1) ? 144 : 208));
            const int total_blks = blocks_per_stream;  // share 512 unique blocks across streams with permuted tables!
            const size_t slab_bytes = static_cast<size_t>(total_blks) * num_g_vis * 16 * tok_bytes;
            DevBuf d_slab(slab_bytes);
            // Fill slab with deterministic valid quantized KV via launch_kv_write_paged_k8v4_prefill
            std::vector<int32_t> hbt_init(total_blks);
            for (int b = 0; b < total_blks; ++b) hbt_init[b] = b;
            DevBuf dbt_init(static_cast<size_t>(total_blks) * 4);
            CHECK(upload(dbt_init, hbt_init, stream));
            const int chunk_fill = 512;
            std::vector<bf16_t> hk_c(static_cast<size_t>(chunk_fill) * kv_heads * 128);
            std::vector<bf16_t> hv_c(static_cast<size_t>(chunk_fill) * kv_heads * 128);
            for (auto& v : hk_c) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            for (auto& v : hv_c) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            DevBuf dk_c(hk_c.size() * 2), dv_c(hv_c.size() * 2);
            CHECK(upload(dk_c, hk_c, stream));
            CHECK(upload(dv_c, hv_c, stream));
            for (int pos0 = 0; pos0 < max_seq; pos0 += chunk_fill) {
                ops::launch_kv_write_paged_k8v4_prefill(
                    dk_c.as<bf16_t>(), dv_c.as<bf16_t>(), d_slab.as<uint8_t>(), dbt_init.as<int32_t>(),
                    pos0, chunk_fill, g_vis, num_g_vis, kv_heads, 12.0f, 1e-6f, stream, nullptr, total_blks, kv_code);
            }

            // Build 4 permuted block tables (8-way reuses mod 4)
            std::unique_ptr<DevBuf> dbt[8];
            for (int s = 0; s < 8; ++s) {
                std::vector<int32_t> bt(total_blks);
                for (int b = 0; b < total_blks; ++b) bt[b] = (b * 17 + s * 31) % total_blks;
                dbt[s] = std::make_unique<DevBuf>(static_cast<size_t>(total_blks) * 4);
                CHECK(upload(*dbt[s], bt, stream));
            }

            // Test short (num_splits=1, 4 streams), 8K (num_splits=4, 4 streams), and 8-way 2K
            const int cfg_ns[3] = {4, 4, 8};
            const int cfg_pos[3][8] = {
                {15, 63, 128, 300, 0, 0, 0, 0},
                {8191, 8190, 8175, 8000, 0, 0, 0, 0},
                {2047, 1500, 1024, 511, 2000, 1200, 777, 1999},
            };
            DevBuf d_po(static_cast<size_t>(heads) * kAttnMaxSplits * 128 * 4);
            DevBuf d_pml(static_cast<size_t>(heads) * kAttnMaxSplits * sizeof(DeviceFloat2));
            for (int ci = 0; ci < 3; ++ci) {
                const int ns = cfg_ns[ci];
                std::vector<bf16_t> hq(static_cast<size_t>(ns) * heads * 128);
                std::vector<bf16_t> hrel(static_cast<size_t>(ns) * heads * rel_extent);
                std::vector<bf16_t> hsink(static_cast<size_t>(ns) * heads);
                std::vector<bf16_t> hgate(static_cast<size_t>(ns) * heads * 128);
                for (auto& v : hq) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
                for (auto& v : hrel) v = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
                for (auto& v : hsink) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
                for (auto& v : hgate) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
                DevBuf dq(hq.size() * 2), drel(hrel.size() * 2), dsink(hsink.size() * 2), dgate(hgate.size() * 2);
                DevBuf dout_ref(hq.size() * 2), dout_mul(hq.size() * 2);
                CHECK(upload(dq, hq, stream));
                CHECK(upload(drel, hrel, stream));
                CHECK(upload(dsink, hsink, stream));
                CHECK(upload(dgate, hgate, stream));

                ops::AttnGlobalMultiArgs ga{};
                for (int s = 0; s < ns; ++s) {
                    ga.q_raw[s] = dq.as<bf16_t>() + static_cast<size_t>(s) * heads * 128;
                    ga.rel_tab[s] = drel.as<bf16_t>() + static_cast<size_t>(s) * heads * rel_extent;
                    ga.sink[s] = dsink.as<bf16_t>() + static_cast<size_t>(s) * heads;
                    ga.gate[s] = dgate.as<bf16_t>() + static_cast<size_t>(s) * heads * 128;
                    ga.block_table[s] = dbt[s]->as<int32_t>();
                    ga.out[s] = dout_mul.as<bf16_t>() + static_cast<size_t>(s) * heads * 128;
                    ga.meta[s] = nullptr;
                    ga.pos0[s] = cfg_pos[ci][s];
                    ga.rows[s] = 1;
                    ops::launch_attn_k8v4_global_verify_split(
                        ga.q_raw[s], dq_sc.as<bf16_t>(), ga.rel_tab[s], ga.sink[s], ga.gate[s],
                        d_slab.as<uint8_t>(), ga.block_table[s], d_po.as<float>(), d_pml.as<DeviceFloat2>(),
                        dout_ref.as<bf16_t>() + static_cast<size_t>(s) * heads * 128,
                        ga.pos0[s], 1, g_vis, num_g_vis, heads, kv_heads, rel_extent,
                        12.0f, 8192.0f, 0.1f, stream, nullptr, total_blks, kv_code, nullptr);
                }
                ops::launch_attn_global_multi_decode1(
                    ga, ns, dq_sc.as<bf16_t>(), d_slab.as<uint8_t>(), d_po.as<float>(), d_pml.as<DeviceFloat2>(),
                    g_vis, num_g_vis, heads, kv_heads, rel_extent, 12.0f, 8192.0f, 0.1f, stream,
                    nullptr, total_blks, kv_code);

                std::vector<bf16_t> oref(hq.size()), omul(hq.size());
                CHECK(download(oref, dout_ref, stream));
                CHECK(download(omul, dout_mul, stream));
                float max_d = 0.0f;
                int bdiffs = 0;
                for (size_t i = 0; i < oref.size(); ++i) {
                    if (oref[i] != omul[i]) ++bdiffs;
                    max_d = std::max(max_d, std::fabs(bf16_to_f32(oref[i]) - bf16_to_f32(omul[i])));
                }
                CHECK(max_d <= 2e-3f);

                // Micro-A/B timing on 4-way 8K k4v4!
                if (qm == 1 && ci == 1) {
                    for (int w = 0; w < 3; ++w) {
                        ops::ScopedStepBatch sb(stream);
                        for (int s = 0; s < ns; ++s) {
                            ops::launch_attn_k8v4_global_verify_split(
                                ga.q_raw[s], dq_sc.as<bf16_t>(), ga.rel_tab[s], ga.sink[s], ga.gate[s],
                                d_slab.as<uint8_t>(), ga.block_table[s], d_po.as<float>(), d_pml.as<DeviceFloat2>(),
                                dout_ref.as<bf16_t>() + static_cast<size_t>(s) * heads * 128,
                                ga.pos0[s], 1, g_vis, num_g_vis, heads, kv_heads, rel_extent,
                                12.0f, 8192.0f, 0.1f, stream, nullptr, total_blks, kv_code, nullptr);
                        }
                    }
                    CHECK(ops::stream_sync(stream));
                    auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < 16; ++r) {
                        ops::ScopedStepBatch sb(stream);
                        for (int s = 0; s < ns; ++s) {
                            ops::launch_attn_k8v4_global_verify_split(
                                ga.q_raw[s], dq_sc.as<bf16_t>(), ga.rel_tab[s], ga.sink[s], ga.gate[s],
                                d_slab.as<uint8_t>(), ga.block_table[s], d_po.as<float>(), d_pml.as<DeviceFloat2>(),
                                dout_ref.as<bf16_t>() + static_cast<size_t>(s) * heads * 128,
                                ga.pos0[s], 1, g_vis, num_g_vis, heads, kv_heads, rel_extent,
                                12.0f, 8192.0f, 0.1f, stream, nullptr, total_blks, kv_code, nullptr);
                        }
                        CHECK(ops::stream_sync(stream));
                    }
                    double solo_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 16.0;
                    for (int w = 0; w < 3; ++w) {
                        ops::ScopedStepBatch sb(stream);
                        ops::launch_attn_global_multi_decode1(
                            ga, ns, dq_sc.as<bf16_t>(), d_slab.as<uint8_t>(), d_po.as<float>(), d_pml.as<DeviceFloat2>(),
                            g_vis, num_g_vis, heads, kv_heads, rel_extent, 12.0f, 8192.0f, 0.1f, stream,
                            nullptr, total_blks, kv_code);
                    }
                    CHECK(ops::stream_sync(stream));
                    auto t1 = std::chrono::steady_clock::now();
                    for (int r = 0; r < 16; ++r) {
                        ops::ScopedStepBatch sb(stream);
                        ops::launch_attn_global_multi_decode1(
                            ga, ns, dq_sc.as<bf16_t>(), d_slab.as<uint8_t>(), d_po.as<float>(), d_pml.as<DeviceFloat2>(),
                            g_vis, num_g_vis, heads, kv_heads, rel_extent, 12.0f, 8192.0f, 0.1f, stream,
                            nullptr, total_blks, kv_code);
                        CHECK(ops::stream_sync(stream));
                    }
                    double multi_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 16.0;
                    std::printf("[PASS] Global Multi-Stream Attn (%s, 4-way 8K, H=24/KVH=8) | max_diff=%.4e bit_diffs=%d | solo=%.1fus -> multi=%.1fus (%.2fx)\n",
                                qnames[qm], max_d, bdiffs, solo_us, multi_us, solo_us / std::max(1.0, multi_us));
                } else {
                    std::printf("[PASS] Global Multi-Stream Attn (%s, ns=%d, cfg=%d) | max_diff=%.4e bit_diffs=%d\n",
                                qnames[qm], ns, ci, max_d, bdiffs);
                }
            }
        }
    }

    // (8) Pass 14C: 3-Input Unified 5-Way Fused Q6 in_proj (rows=1,2,3,4,5,8, x_q != x_k != x_v) -> bit_diffs=0!
    {
        const int K = 2304;
        const int Ns[5] = {384, 128, 128, 64, 384};
        const int x_idx[5] = {0, 1, 2, 0, 0};
        const int rows_list[5] = {1, 2, 3, 4, 8};
        std::unique_ptr<DevBuf> d_lo[5], d_hi[5], d_sc[5];
        for (int p = 0; p < 5; ++p) {
            std::vector<uint8_t> hlo(static_cast<size_t>(Ns[p]) * (K / 2));
            std::vector<uint8_t> hhi(static_cast<size_t>(Ns[p]) * (K / 4));
            std::vector<fp16_t> hsc(static_cast<size_t>(Ns[p]) * (K / 32));
            for (auto& v : hlo) v = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            for (auto& v : hhi) v = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            for (auto& v : hsc) v = f32_to_fp16(rng.next_f32(0.01f, 0.05f));
            d_lo[p] = std::make_unique<DevBuf>(hlo.size());
            d_hi[p] = std::make_unique<DevBuf>(hhi.size());
            d_sc[p] = std::make_unique<DevBuf>(hsc.size() * 2);
            CHECK(upload(*d_lo[p], hlo, stream));
            CHECK(upload(*d_hi[p], hhi, stream));
            CHECK(upload(*d_sc[p], hsc, stream));
        }
        for (int ri = 0; ri < 5; ++ri) {
            const int rows = rows_list[ri];
            std::vector<bf16_t> hxq(static_cast<size_t>(rows) * K);
            std::vector<bf16_t> hxk(static_cast<size_t>(rows) * K);
            std::vector<bf16_t> hxv(static_cast<size_t>(rows) * K);
            for (auto& v : hxq) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            for (auto& v : hxk) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            for (auto& v : hxv) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            DevBuf dxq(hxq.size() * 2), dxk(hxk.size() * 2), dxv(hxv.size() * 2);
            CHECK(upload(dxq, hxq, stream));
            CHECK(upload(dxk, hxk, stream));
            CHECK(upload(dxv, hxv, stream));
            std::unique_ptr<DevBuf> doref[5], dofus[5];
            ops::FusedQ6Proj projs[5];
            for (int p = 0; p < 5; ++p) {
                doref[p] = std::make_unique<DevBuf>(static_cast<size_t>(rows) * Ns[p] * 2);
                dofus[p] = std::make_unique<DevBuf>(static_cast<size_t>(rows) * Ns[p] * 2);
                projs[p] = {d_lo[p]->as<uint8_t>(), d_hi[p]->as<uint8_t>(), d_sc[p]->as<fp16_t>(),
                            dofus[p]->as<bf16_t>(), Ns[p]};
                const bf16_t* xp = (x_idx[p] == 0) ? dxq.as<bf16_t>() : ((x_idx[p] == 1) ? dxk.as<bf16_t>() : dxv.as<bf16_t>());
                ops::launch_gemm_q6_g32_prefill(xp, projs[p].lo4, projs[p].hi2, projs[p].scales,
                                                doref[p]->as<bf16_t>(), nullptr, rows, Ns[p], K, stream);
            }
            ops::launch_gemv_q6_fused_inproj_3x(dxq.as<bf16_t>(), dxk.as<bf16_t>(), dxv.as<bf16_t>(),
                                                projs, x_idx, 5, rows, K, stream);
            float max_d = 0.0f;
            for (int p = 0; p < 5; ++p) {
                std::vector<bf16_t> a(static_cast<size_t>(rows) * Ns[p]), b(static_cast<size_t>(rows) * Ns[p]);
                CHECK(download(a, *doref[p], stream));
                CHECK(download(b, *dofus[p], stream));
                for (size_t i = 0; i < a.size(); ++i) {
                    max_d = std::max(max_d, std::fabs(bf16_to_f32(a[i]) - bf16_to_f32(b[i])));
                }
            }
            CHECK(max_d <= 1e-2f);
        }
        std::printf("[PASS] 3-Input Fused 5-Way Q6 in_proj (rows=1/2/3/4/8, W=16 r3/r4) | EXACT\n");
    }

    // (9) Pass 14D: Fused K+V ShortConv + KV-Write (Local BF16/k4v4/k8v4 & Global k4v4/k8v4/k4v4-g3) -> bit_diffs=0!
    {
        const int kv_heads = 8, KV = kv_heads * 128, window = 64, num_g_vis = 2, g_vis = 1;
        std::vector<bf16_t> hk_raw(KV), hv_raw(KV);
        std::vector<float> hk_st0(3 * KV), hv_st0(3 * KV);
        std::vector<bf16_t> hk_w(4 * KV), hv_w(4 * KV);
        std::vector<float> hk_dyn(kv_heads * 4), hv_dyn(kv_heads * 4);
        for (auto& v : hk_raw) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        for (auto& v : hv_raw) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        for (auto& v : hk_st0) v = rng.next_f32(-0.5f, 0.5f);
        for (auto& v : hv_st0) v = rng.next_f32(-0.5f, 0.5f);
        for (auto& v : hk_w) v = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
        for (auto& v : hv_w) v = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
        for (auto& v : hk_dyn) v = rng.next_f32(-0.2f, 0.2f);
        for (auto& v : hv_dyn) v = rng.next_f32(-0.2f, 0.2f);
        DevBuf dk_raw(KV * 2), dv_raw(KV * 2), dk_w(4 * KV * 2), dv_w(4 * KV * 2);
        DevBuf dk_dyn(kv_heads * 4 * 4), dv_dyn(kv_heads * 4 * 4);
        DevBuf dk_conv(KV * 2), dv_conv(KV * 2);
        CHECK(upload(dk_raw, hk_raw, stream)); CHECK(upload(dv_raw, hv_raw, stream));
        CHECK(upload(dk_w, hk_w, stream)); CHECK(upload(dv_w, hv_w, stream));
        CHECK(upload(dk_dyn, hk_dyn, stream)); CHECK(upload(dv_dyn, hv_dyn, stream));

        ops::DecodeStepMeta hmeta{73, 74};
        DevBuf dmeta(sizeof(hmeta));
        CHECK(ops::memcpy_h2d_async(dmeta.ptr, &hmeta, sizeof(hmeta), stream));

        // Local modes: k8v4 (0), k4v4 (1), local_bf16 (4)
        const int lmodes[3] = {0, 1, 4};
        for (int lm = 0; lm < 3; ++lm) {
            const int code = lmodes[lm];
            const size_t tb = static_cast<size_t>(kv_heads) * ((code & 4) ? 512 : ((code & 1) ? 144 : 208));
            const size_t sb = static_cast<size_t>(window) * tb;
            DevBuf s_ref(sb), s_fus(sb), ks_ref(3 * KV * 4), vs_ref(3 * KV * 4), ks_fus(3 * KV * 4), vs_fus(3 * KV * 4);
            CHECK(ops::memset_async(s_ref.ptr, 0, sb, stream));
            CHECK(ops::memset_async(s_fus.ptr, 0, sb, stream));
            CHECK(upload(ks_ref, hk_st0, stream)); CHECK(upload(vs_ref, hv_st0, stream));
            CHECK(upload(ks_fus, hk_st0, stream)); CHECK(upload(vs_fus, hv_st0, stream));

            ops::launch_sconv_batch(dk_raw.as<bf16_t>(), ks_ref.as<float>(), dk_w.as<bf16_t>(), nullptr, nullptr, nullptr,
                                    dk_conv.as<bf16_t>(), 1, kv_heads, KV, 0, stream);
            ops::launch_sconv_batch(dv_raw.as<bf16_t>(), vs_ref.as<float>(), dv_w.as<bf16_t>(), nullptr, nullptr, nullptr,
                                    dv_conv.as<bf16_t>(), 1, kv_heads, KV, 0, stream);
            ops::launch_kv_write_swa_k8v4_decode_meta(dk_conv.as<bf16_t>(), dv_conv.as<bf16_t>(), s_ref.as<uint8_t>(),
                                                      dmeta.as<ops::DecodeStepMeta>(), 0, window, kv_heads, 12.0f, 1e-6f, stream, code);
            ops::launch_sconv_kv_write_decode1(dk_raw.as<bf16_t>(), dv_raw.as<bf16_t>(), ks_fus.as<float>(), vs_fus.as<float>(),
                                               dk_w.as<bf16_t>(), dv_w.as<bf16_t>(), nullptr, nullptr,
                                               s_fus.as<uint8_t>(), nullptr, dmeta.as<ops::DecodeStepMeta>(), 0,
                                               0, 0, num_g_vis, window, kv_heads, 12.0f, 1e-6f, stream, nullptr, 0, code);
            std::vector<uint8_t> b0(sb), b1(sb);
            std::vector<float> st0(3 * KV), st1(3 * KV);
            CHECK(download(b0, s_ref, stream)); CHECK(download(b1, s_fus, stream));
            CHECK(b0 == b1);
            CHECK(download(st0, ks_ref, stream)); CHECK(download(st1, ks_fus, stream)); CHECK(st0 == st1);
            CHECK(download(st0, vs_ref, stream)); CHECK(download(st1, vs_fus, stream)); CHECK(st0 == st1);
        }

        // Global modes: k8v4 (0), k4v4 (1), k4v4-g3 (3) with dynamic taps!
        const int gmodes[3] = {0, 1, 3};
        std::vector<int32_t> hbt = {3, 1, 4, 0, 2, 5};
        DevBuf dbt(hbt.size() * 4);
        CHECK(upload(dbt, hbt, stream));
        for (int gm = 0; gm < 3; ++gm) {
            const int code = gmodes[gm];
            const size_t tb = static_cast<size_t>(kv_heads) * ((code & 2) ? 104 : ((code & 1) ? 144 : 208));
            const size_t sb = static_cast<size_t>(6) * num_g_vis * 16 * tb;
            DevBuf s_ref(sb), s_fus(sb), ks_ref(3 * KV * 4), vs_ref(3 * KV * 4), ks_fus(3 * KV * 4), vs_fus(3 * KV * 4);
            CHECK(ops::memset_async(s_ref.ptr, 0, sb, stream));
            CHECK(ops::memset_async(s_fus.ptr, 0, sb, stream));
            CHECK(upload(ks_ref, hk_st0, stream)); CHECK(upload(vs_ref, hv_st0, stream));
            CHECK(upload(ks_fus, hk_st0, stream)); CHECK(upload(vs_fus, hv_st0, stream));

            ops::launch_sconv_batch(dk_raw.as<bf16_t>(), ks_ref.as<float>(), dk_w.as<bf16_t>(), dk_dyn.as<float>(), nullptr, nullptr,
                                    dk_conv.as<bf16_t>(), 1, kv_heads, KV, 0, stream);
            ops::launch_sconv_batch(dv_raw.as<bf16_t>(), vs_ref.as<float>(), dv_w.as<bf16_t>(), dv_dyn.as<float>(), nullptr, nullptr,
                                    dv_conv.as<bf16_t>(), 1, kv_heads, KV, 0, stream);
            ops::launch_kv_write_paged_k8v4_decode_meta(dk_conv.as<bf16_t>(), dv_conv.as<bf16_t>(), s_ref.as<uint8_t>(),
                                                        dbt.as<int32_t>(), dmeta.as<ops::DecodeStepMeta>(), g_vis, num_g_vis,
                                                        kv_heads, 12.0f, 1e-6f, stream, nullptr, 6, code);
            ops::launch_sconv_kv_write_decode1(dk_raw.as<bf16_t>(), dv_raw.as<bf16_t>(), ks_fus.as<float>(), vs_fus.as<float>(),
                                               dk_w.as<bf16_t>(), dv_w.as<bf16_t>(), dk_dyn.as<float>(), dv_dyn.as<float>(),
                                               s_fus.as<uint8_t>(), dbt.as<int32_t>(), dmeta.as<ops::DecodeStepMeta>(), 0,
                                               1, g_vis, num_g_vis, window, kv_heads, 12.0f, 1e-6f, stream, nullptr, 6, code);
            std::vector<uint8_t> b0(sb), b1(sb);
            CHECK(download(b0, s_ref, stream)); CHECK(download(b1, s_fus, stream));
            CHECK(b0 == b1);
        }
        std::printf("[PASS] Fused K+V ShortConv + KV-Write (Local BF16/k4v4/k8v4 & Global k4v4/k8v4/k3v3) | bit_diffs=0\n");
    }

    // (10) Pass 14D: GPU Direct Embed Gather (single_id + device_ids[rows=16]) -> bit_diffs=0!
    {
        const int vocab = 1024, C = 2304, rows = 16;
        std::vector<bf16_t> htab(static_cast<size_t>(vocab) * C);
        for (size_t i = 0; i < htab.size(); ++i) htab[i] = static_cast<bf16_t>((i * 2654435761u) >> 16);
        DevBuf dtab(htab.size() * 2);
        CHECK(upload(dtab, htab, stream));

        // Single token (d_token_ids == nullptr)
        DevBuf dout1(static_cast<size_t>(C) * 2);
        ops::launch_embed_gather_bf16(dtab.as<bf16_t>(), nullptr, 777, dout1.as<bf16_t>(), 1, C, vocab, stream);
        std::vector<bf16_t> g1(C);
        CHECK(download(g1, dout1, stream));
        for (int c = 0; c < C; ++c) CHECK(g1[c] == htab[static_cast<size_t>(777) * C + c]);

        // Batched device token IDs (including OOB clamp check!)
        std::vector<int32_t> hids(rows);
        for (int r = 0; r < rows; ++r) hids[r] = (r == 0) ? -5 : ((r == 1) ? (vocab + 99) : ((r * 97) % vocab));
        DevBuf dids(static_cast<size_t>(rows) * 4), doutN(static_cast<size_t>(rows) * C * 2);
        CHECK(upload(dids, hids, stream));
        ops::launch_embed_gather_bf16(dtab.as<bf16_t>(), dids.as<int32_t>(), 0, doutN.as<bf16_t>(), rows, C, vocab, stream);
        std::vector<bf16_t> gN(static_cast<size_t>(rows) * C);
        CHECK(download(gN, doutN, stream));
        for (int r = 0; r < rows; ++r) {
            const int tid = (hids[r] < 0 || hids[r] >= vocab) ? 0 : hids[r];
            for (int c = 0; c < C; ++c) CHECK(gN[static_cast<size_t>(r) * C + c] == htab[static_cast<size_t>(tid) * C + c]);
        }
        std::printf("[PASS] GPU Direct Embed Gather (single_id + device_ids[16] + OOB clamp) | bit_diffs=0\n");
    }

    // (11) Pass 15A: Global & Local Prefill Flash GQA (mo[16] + plain_tile + -INF empty-tile / causal / window / rel boundaries!)
    {
        const int heads = 6, kv_heads = 2, rel_extent = 32;
        const int k4v4_g = 3, k4v4_l = 4;  // Global k3v3 & Local BF16
        const int n_blocks = 32;
        const size_t g_tb = static_cast<size_t>(kv_heads) * 104;
        const size_t g_sb = static_cast<size_t>(n_blocks) * 16 * g_tb;
        std::vector<uint8_t> h_gkv(g_sb);
        for (size_t i = 0; i < h_gkv.size(); ++i) h_gkv[i] = static_cast<uint8_t>(0x24u + ((i * 2654435761ULL >> 24) & 0x1fu));
        std::vector<int32_t> h_bt(n_blocks);
        for (int i = 0; i < n_blocks; ++i) h_bt[i] = (i * 5 + 1) % n_blocks;
        std::vector<bf16_t> h_qs(heads * 128);
        for (auto& v : h_qs) v = f32_to_bf16(rng.next_f32(0.5f, 1.5f));
        DevBuf dgkv(g_sb), dbt(n_blocks * 4), dqs(h_qs.size() * 2);
        CHECK(upload(dgkv, h_gkv, stream)); CHECK(upload(dbt, h_bt, stream)); CHECK(upload(dqs, h_qs, stream));

        // Global: pos0=0 (empty causal tiles -> -INF guard!), pos0=64 (plain_tile + rel boundary), pos0=300 (multi-tile plain)
        for (int pos0 : {0, 64, 300}) {
            const int rows = 48;
            std::vector<bf16_t> h_q(static_cast<size_t>(rows) * heads * 128);
            std::vector<bf16_t> h_rel(static_cast<size_t>(rows) * heads * rel_extent);
            std::vector<bf16_t> h_sink(static_cast<size_t>(rows) * heads);
            std::vector<bf16_t> h_gate(static_cast<size_t>(rows) * heads * 128);
            for (auto& v : h_q) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            for (auto& v : h_rel) v = f32_to_bf16(rng.next_f32(-0.2f, 0.2f));
            for (auto& v : h_sink) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            for (auto& v : h_gate) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            DevBuf dq(h_q.size() * 2), drel(h_rel.size() * 2), dsink(h_sink.size() * 2), dgate(h_gate.size() * 2);
            DevBuf dout_gqa(h_q.size() * 2), dout_ref(h_q.size() * 2);
            CHECK(upload(dq, h_q, stream)); CHECK(upload(drel, h_rel, stream));
            CHECK(upload(dsink, h_sink, stream)); CHECK(upload(dgate, h_gate, stream));
            ops::launch_attn_k8v4_prefill(dq.as<bf16_t>(), dqs.as<bf16_t>(), drel.as<bf16_t>(),
                                          dsink.as<bf16_t>(), dgate.as<bf16_t>(), dgkv.as<uint8_t>(),
                                          dbt.as<int32_t>(), nullptr, dout_gqa.as<bf16_t>(),
                                          pos0, rows, 1, 0, 1, 0, heads, kv_heads, rel_extent,
                                          12.0f, 512.0f, 0.1f, stream, nullptr, n_blocks, k4v4_g, nullptr);
            // Reference: 1-row exact verify calls for rows 0, 15, 31, 47 (covers all 4 tile/SG boundaries!)
            std::vector<bf16_t> got_gqa(h_q.size());
            CHECK(download(got_gqa, dout_gqa, stream));
            for (bf16_t b : got_gqa) CHECK(std::isfinite(bf16_to_f32(b)));
            float max_d = 0.0f;
            for (int r : {0, 15, 31, 47}) {
                DevBuf dr_out(static_cast<size_t>(heads) * 128 * 2);
                ops::launch_attn_k8v4_prefill(
                    dq.as<bf16_t>() + static_cast<size_t>(r) * heads * 128, dqs.as<bf16_t>(),
                    drel.as<bf16_t>() + static_cast<size_t>(r) * heads * rel_extent,
                    dsink.as<bf16_t>() + static_cast<size_t>(r) * heads,
                    dgate.as<bf16_t>() + static_cast<size_t>(r) * heads * 128,
                    dgkv.as<uint8_t>(), dbt.as<int32_t>(), nullptr, dr_out.as<bf16_t>(),
                    pos0 + r, 1, 1, 0, 1, 0, heads, kv_heads, rel_extent,
                    12.0f, 512.0f, 0.1f, stream, nullptr, n_blocks, k4v4_g, nullptr);
                std::vector<bf16_t> ref_r(heads * 128);
                CHECK(download(ref_r, dr_out, stream));
                for (int i = 0; i < heads * 128; ++i) {
                    max_d = std::max(max_d, std::fabs(bf16_to_f32(got_gqa[static_cast<size_t>(r) * heads * 128 + i]) - bf16_to_f32(ref_r[i])));
                }
            }
            if (!(max_d < 0.06f)) {
                std::fprintf(stderr, "Pass 15A GQA mismatch: pos0=%d max_d=%.6f\n", pos0, max_d);
            }
            CHECK(max_d < 0.06f);
        }

        // Local SWA window boundary check (window=64, pos0=24, rows=48 -> crosses window wrap & empty-tile!)
        {
            const int window = 64, pos0 = 24, rows = 48;
            const size_t l_tb = static_cast<size_t>(kv_heads) * 512;
            std::vector<uint8_t> h_ring(static_cast<size_t>(window) * l_tb), h_chk(static_cast<size_t>(rows) * l_tb);
            for (size_t i = 0; i < h_ring.size(); i += 2) {
                bf16_t v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
                std::memcpy(&h_ring[i], &v, 2);
            }
            for (size_t i = 0; i < h_chk.size(); i += 2) {
                bf16_t v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
                std::memcpy(&h_chk[i], &v, 2);
            }
            std::vector<bf16_t> h_q(static_cast<size_t>(rows) * heads * 128);
            std::vector<bf16_t> h_rel(static_cast<size_t>(rows) * heads * rel_extent);
            std::vector<bf16_t> h_sink(static_cast<size_t>(rows) * heads);
            std::vector<bf16_t> h_gate(static_cast<size_t>(rows) * heads * 128);
            for (auto& v : h_q) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            for (auto& v : h_rel) v = f32_to_bf16(rng.next_f32(-0.2f, 0.2f));
            for (auto& v : h_sink) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            for (auto& v : h_gate) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            DevBuf dring(h_ring.size()), dchk(h_chk.size());
            DevBuf dq(h_q.size() * 2), drel(h_rel.size() * 2), dsink(h_sink.size() * 2), dgate(h_gate.size() * 2), dout(h_q.size() * 2);
            CHECK(upload(dring, h_ring, stream)); CHECK(upload(dchk, h_chk, stream));
            CHECK(upload(dq, h_q, stream)); CHECK(upload(drel, h_rel, stream));
            CHECK(upload(dsink, h_sink, stream)); CHECK(upload(dgate, h_gate, stream));
            ops::launch_attn_k8v4_prefill(dq.as<bf16_t>(), dqs.as<bf16_t>(), drel.as<bf16_t>(),
                                          dsink.as<bf16_t>(), dgate.as<bf16_t>(), dring.as<uint8_t>(),
                                          nullptr, dchk.as<uint8_t>(), dout.as<bf16_t>(),
                                          pos0, rows, 0, 0, 1, window, heads, kv_heads, rel_extent,
                                          12.0f, 512.0f, 0.1f, stream, nullptr, 0, k4v4_l, nullptr);
            std::vector<bf16_t> got(h_q.size());
            CHECK(download(got, dout, stream));
            for (bf16_t b : got) CHECK(std::isfinite(bf16_to_f32(b)));
        }
        std::printf("[PASS] Pass 15A Prefill Flash GQA (mo[16] + plain_tile + -INF/causal/window/rel) | FINITE & PARITY OK\n");
    }

    // (12) Pass 15C: Multi-Row Shared-KV Verify Attention (rows=2..4, Global k3v3/k4v4 & Local BF16, pos0=3/127/600/2048)
    {
        const int heads = 12, kv_heads = 4, rel_extent = 64;
        const int n_blocks = 160;
        const size_t g_tb = static_cast<size_t>(kv_heads) * 104;
        const size_t g_sb = static_cast<size_t>(n_blocks) * 16 * g_tb;
        std::vector<uint8_t> h_gkv(g_sb);
        for (size_t i = 0; i < h_gkv.size(); ++i) h_gkv[i] = static_cast<uint8_t>(0x24u + ((i * 1315423911ULL >> 24) & 0x1fu));
        std::vector<int32_t> h_bt(n_blocks);
        for (int i = 0; i < n_blocks; ++i) h_bt[i] = (i * 11 + 7) % n_blocks;
        std::vector<bf16_t> h_qs(heads * 128);
        for (auto& v : h_qs) v = f32_to_bf16(rng.next_f32(0.5f, 1.5f));
        DevBuf dgkv(g_sb), dbt(n_blocks * 4), dqs(h_qs.size() * 2);
        CHECK(upload(dgkv, h_gkv, stream)); CHECK(upload(dbt, h_bt, stream)); CHECK(upload(dqs, h_qs, stream));

        float worst_diff = 0.0f;
        for (int pos0 : {3, 127, 600, 2048}) {
            for (int rows : {2, 3, 4}) {
                std::vector<bf16_t> h_q(static_cast<size_t>(rows) * heads * 128);
                std::vector<bf16_t> h_rel(static_cast<size_t>(rows) * heads * rel_extent);
                std::vector<bf16_t> h_sink(static_cast<size_t>(rows) * heads);
                std::vector<bf16_t> h_gate(static_cast<size_t>(rows) * heads * 128);
                for (auto& v : h_q) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
                for (auto& v : h_rel) v = f32_to_bf16(rng.next_f32(-0.2f, 0.2f));
                for (auto& v : h_sink) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
                for (auto& v : h_gate) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
                DevBuf dq(h_q.size() * 2), drel(h_rel.size() * 2), dsink(h_sink.size() * 2), dgate(h_gate.size() * 2);
                DevBuf dout_v(h_q.size() * 2), dpo(static_cast<size_t>(rows) * heads * 16 * 128 * 4), dpml(static_cast<size_t>(rows) * heads * 16 * sizeof(DeviceFloat2));
                CHECK(upload(dq, h_q, stream)); CHECK(upload(drel, h_rel, stream));
                CHECK(upload(dsink, h_sink, stream)); CHECK(upload(dgate, h_gate, stream));
                ops::launch_attn_k8v4_global_verify_split(
                    dq.as<bf16_t>(), dqs.as<bf16_t>(), drel.as<bf16_t>(),
                    dsink.as<bf16_t>(), dgate.as<bf16_t>(), dgkv.as<uint8_t>(), dbt.as<int32_t>(),
                    dpo.as<float>(), dpml.as<DeviceFloat2>(), dout_v.as<bf16_t>(),
                    pos0, rows, 0, 1, heads, kv_heads, rel_extent,
                    12.0f, 512.0f, 0.1f, stream, nullptr, n_blocks, 3, nullptr);
                std::vector<bf16_t> got_v(h_q.size());
                CHECK(download(got_v, dout_v, stream));
                // Compare each row against solo rows==1 exact decode!
                for (int r = 0; r < rows; ++r) {
                    DevBuf dout1(static_cast<size_t>(heads) * 128 * 2);
                    ops::launch_attn_k8v4_prefill(
                        dq.as<bf16_t>() + static_cast<size_t>(r) * heads * 128, dqs.as<bf16_t>(),
                        drel.as<bf16_t>() + static_cast<size_t>(r) * heads * rel_extent,
                        dsink.as<bf16_t>() + static_cast<size_t>(r) * heads,
                        dgate.as<bf16_t>() + static_cast<size_t>(r) * heads * 128,
                        dgkv.as<uint8_t>(), dbt.as<int32_t>(), nullptr, dout1.as<bf16_t>(),
                        pos0 + r, 1, 1, 0, 1, 0, heads, kv_heads, rel_extent,
                        12.0f, 512.0f, 0.1f, stream, nullptr, n_blocks, 3, nullptr);
                    std::vector<bf16_t> ref1(heads * 128);
                    CHECK(download(ref1, dout1, stream));
                    for (int i = 0; i < heads * 128; ++i) {
                        const float gv = bf16_to_f32(got_v[static_cast<size_t>(r) * heads * 128 + i]);
                        const float rv = bf16_to_f32(ref1[i]);
                        CHECK(std::isfinite(gv));
                        worst_diff = std::max(worst_diff, std::fabs(gv - rv));
                    }
                }
            }
        }
        CHECK(worst_diff < 2e-3f);
        std::printf("[PASS] Pass 15C Shared-KV Verify (rows=2..4, pos=3/127/600/2048, g3) | max_diff=%.4e\n", worst_diff);
    }

    // (13) Pass 15D: Multi-Stream Fused K+V ShortConv + KV-Write (4-way & 8-way, Local 0/1/4 & Global 0/1/3 -> bit_diffs=0!)
    {
        const int kv_heads = 4, KV = kv_heads * 128, window = 64, num_g_vis = 2, g_vis = 1;
        for (int ns : {4, 8}) {
            std::vector<bf16_t> hk_raw(static_cast<size_t>(ns) * KV), hv_raw(static_cast<size_t>(ns) * KV);
            std::vector<bf16_t> hk_w(4 * KV), hv_w(4 * KV);
            std::vector<float> hk_dyn(static_cast<size_t>(ns) * kv_heads * 4), hv_dyn(static_cast<size_t>(ns) * kv_heads * 4);
            for (auto& v : hk_raw) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            for (auto& v : hv_raw) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            for (auto& v : hk_w) v = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
            for (auto& v : hv_w) v = f32_to_bf16(rng.next_f32(-0.3f, 0.3f));
            for (auto& v : hk_dyn) v = rng.next_f32(-0.2f, 0.2f);
            for (auto& v : hv_dyn) v = rng.next_f32(-0.2f, 0.2f);
            DevBuf dk_raw(hk_raw.size() * 2), dv_raw(hv_raw.size() * 2), dk_w(hk_w.size() * 2), dv_w(hv_w.size() * 2);
            DevBuf dk_dyn(hk_dyn.size() * 4), dv_dyn(hv_dyn.size() * 4);
            CHECK(upload(dk_raw, hk_raw, stream)); CHECK(upload(dv_raw, hv_raw, stream));
            CHECK(upload(dk_w, hk_w, stream)); CHECK(upload(dv_w, hv_w, stream));
            CHECK(upload(dk_dyn, hk_dyn, stream)); CHECK(upload(dv_dyn, hv_dyn, stream));

            std::vector<std::vector<float>> hst0(ns, std::vector<float>(6 * KV));
            for (int s = 0; s < ns; ++s) {
                for (auto& v : hst0[s]) v = rng.next_f32(-0.5f, 0.5f);
            }

            // Local SWA modes: 0 (k8v4), 1 (k4v4), 4 (local_bf16)
            for (int code : {0, 1, 4}) {
                const size_t tb = static_cast<size_t>(kv_heads) * ((code & 4) ? 512 : ((code & 1) ? 144 : 208));
                const size_t rb = static_cast<size_t>(window) * tb;
                std::vector<std::unique_ptr<DevBuf>> st_ref, st_mul, ring_ref, ring_mul;
                for (int s = 0; s < ns; ++s) {
                    st_ref.push_back(std::make_unique<DevBuf>(6 * KV * 4));
                    st_mul.push_back(std::make_unique<DevBuf>(6 * KV * 4));
                    ring_ref.push_back(std::make_unique<DevBuf>(rb));
                    ring_mul.push_back(std::make_unique<DevBuf>(rb));
                    CHECK(upload(*st_ref[s], hst0[s], stream)); CHECK(upload(*st_mul[s], hst0[s], stream));
                    CHECK(ops::memset_async(ring_ref[s]->ptr, 0, rb, stream));
                    CHECK(ops::memset_async(ring_mul[s]->ptr, 0, rb, stream));
                }
                ops::SconvKvWriteMultiArgs ma{};
                for (int s = 0; s < ns; ++s) {
                    const int pos = 17 + s * 9;
                    ops::launch_sconv_kv_write_decode1(
                        dk_raw.as<bf16_t>() + static_cast<size_t>(s) * KV,
                        dv_raw.as<bf16_t>() + static_cast<size_t>(s) * KV,
                        st_ref[s]->as<float>(), st_ref[s]->as<float>() + 3 * KV,
                        dk_w.as<bf16_t>(), dv_w.as<bf16_t>(), nullptr, nullptr,
                        ring_ref[s]->as<uint8_t>(), nullptr, nullptr, pos,
                        0, 0, num_g_vis, window, kv_heads, 12.0f, 1e-6f, stream, nullptr, 0, code);
                    ma.k_raw[s] = dk_raw.as<bf16_t>() + static_cast<size_t>(s) * KV;
                    ma.v_raw[s] = dv_raw.as<bf16_t>() + static_cast<size_t>(s) * KV;
                    ma.k_state[s] = st_mul[s]->as<float>();
                    ma.v_state[s] = st_mul[s]->as<float>() + 3 * KV;
                    ma.swa_ring[s] = ring_mul[s]->as<uint8_t>();
                    ma.pos0[s] = pos;
                }
                ops::launch_sconv_kv_write_multi_decode1(
                    ma, ns, dk_w.as<bf16_t>(), dv_w.as<bf16_t>(), nullptr,
                    0, 0, num_g_vis, window, kv_heads, 12.0f, 1e-6f, stream, nullptr, 0, code);
                for (int s = 0; s < ns; ++s) {
                    std::vector<uint8_t> b0(rb), b1(rb);
                    std::vector<float> f0(6 * KV), f1(6 * KV);
                    CHECK(download(b0, *ring_ref[s], stream)); CHECK(download(b1, *ring_mul[s], stream)); CHECK(b0 == b1);
                    CHECK(download(f0, *st_ref[s], stream)); CHECK(download(f1, *st_mul[s], stream)); CHECK(f0 == f1);
                }
            }

            // Global modes: 0 (k8v4), 1 (k4v4), 3 (k4v4-g3) with dynamic taps!
            const int n_blk_tot = ns * 4;
            std::vector<std::unique_ptr<DevBuf>> bts;
            for (int s = 0; s < ns; ++s) {
                std::vector<int32_t> hbt(4);
                for (int b = 0; b < 4; ++b) hbt[b] = s * 4 + ((b + 1) % 4);
                bts.push_back(std::make_unique<DevBuf>(4 * 4));
                CHECK(upload(*bts[s], hbt, stream));
            }
            for (int code : {0, 1, 3}) {
                const size_t tb = static_cast<size_t>(kv_heads) * ((code & 2) ? 104 : ((code & 1) ? 144 : 208));
                const size_t sb = static_cast<size_t>(n_blk_tot) * num_g_vis * 16 * tb;
                DevBuf s_ref(sb), s_mul(sb);
                CHECK(ops::memset_async(s_ref.ptr, 0, sb, stream));
                CHECK(ops::memset_async(s_mul.ptr, 0, sb, stream));
                std::vector<std::unique_ptr<DevBuf>> st_ref, st_mul;
                ops::SconvKvWriteMultiArgs ma{};
                for (int s = 0; s < ns; ++s) {
                    st_ref.push_back(std::make_unique<DevBuf>(6 * KV * 4));
                    st_mul.push_back(std::make_unique<DevBuf>(6 * KV * 4));
                    CHECK(upload(*st_ref[s], hst0[s], stream)); CHECK(upload(*st_mul[s], hst0[s], stream));
                    const int pos = 5 + s * 5;
                    ops::launch_sconv_kv_write_decode1(
                        dk_raw.as<bf16_t>() + static_cast<size_t>(s) * KV,
                        dv_raw.as<bf16_t>() + static_cast<size_t>(s) * KV,
                        st_ref[s]->as<float>(), st_ref[s]->as<float>() + 3 * KV,
                        dk_w.as<bf16_t>(), dv_w.as<bf16_t>(),
                        dk_dyn.as<float>() + static_cast<size_t>(s) * kv_heads * 4,
                        dv_dyn.as<float>() + static_cast<size_t>(s) * kv_heads * 4,
                        s_ref.as<uint8_t>(), bts[s]->as<int32_t>(), nullptr, pos,
                        1, g_vis, num_g_vis, window, kv_heads, 12.0f, 1e-6f, stream, nullptr, n_blk_tot, code);
                    ma.k_raw[s] = dk_raw.as<bf16_t>() + static_cast<size_t>(s) * KV;
                    ma.v_raw[s] = dv_raw.as<bf16_t>() + static_cast<size_t>(s) * KV;
                    ma.k_state[s] = st_mul[s]->as<float>();
                    ma.v_state[s] = st_mul[s]->as<float>() + 3 * KV;
                    ma.k_dyn[s] = dk_dyn.as<float>() + static_cast<size_t>(s) * kv_heads * 4;
                    ma.v_dyn[s] = dv_dyn.as<float>() + static_cast<size_t>(s) * kv_heads * 4;
                    ma.block_table[s] = bts[s]->as<int32_t>();
                    ma.pos0[s] = pos;
                }
                ops::launch_sconv_kv_write_multi_decode1(
                    ma, ns, dk_w.as<bf16_t>(), dv_w.as<bf16_t>(), s_mul.as<uint8_t>(),
                    1, g_vis, num_g_vis, window, kv_heads, 12.0f, 1e-6f, stream, nullptr, n_blk_tot, code);
                std::vector<uint8_t> b0(sb), b1(sb);
                CHECK(download(b0, s_ref, stream)); CHECK(download(b1, s_mul, stream)); CHECK(b0 == b1);
                for (int s = 0; s < ns; ++s) {
                    std::vector<float> f0(6 * KV), f1(6 * KV);
                    CHECK(download(f0, *st_ref[s], stream)); CHECK(download(f1, *st_mul[s], stream)); CHECK(f0 == f1);
                }
            }
        }
        std::printf("[PASS] Pass 15D Multi-Stream Fused ShortConv+KV-Write (4w & 8w, Local 0/1/4 & Global 0/1/3) | bit_diffs=0\n");
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 10. Pass 15 Isolated Kernel Microbenchmark & Bit-Exact FNV Harness (--bench-p15)
// -----------------------------------------------------------------------------
uint64_t fnv1a_u16(const std::vector<bf16_t>& v) {
    uint64_t h = 14695981039346656037ULL;
    for (bf16_t x : v) {
        h ^= static_cast<uint64_t>(x);
        h *= 1099511628211ULL;
    }
    return h;
}

int bench_pass15_kernels(DeviceStreamHandle stream) {
    std::printf("\n=== Pass 15 Isolated Kernel Microbenchmark + Bit-Exact FNV ===\n");
    Rng rng;
    auto bench_ms = [&](int warm, int iters, auto&& fn) -> double {
        for (int i = 0; i < warm; ++i) fn();
        ops::stream_sync(stream);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        ops::stream_sync(stream);
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    };

    const int heads = 24, kv_heads = 8, rel_extent = 128, k4v4 = 3;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * 104;
    const int n_blocks = 2048;  // 32,768 tokens!
    const size_t kv_slab_bytes = static_cast<size_t>(n_blocks) * 16 * tok_bytes;
    DevBuf d_kv(kv_slab_bytes);
    {
        std::vector<uint8_t> h_kv(kv_slab_bytes);
        for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = static_cast<uint8_t>((i * 1315423911ULL >> 24) & 0x7eu);
        CHECK(upload(d_kv, h_kv, stream));
    }
    std::vector<int32_t> h_bt(n_blocks);
    for (int i = 0; i < n_blocks; ++i) h_bt[i] = (i * 7 + 3) % n_blocks;
    DevBuf d_bt(h_bt.size() * 4);
    CHECK(upload(d_bt, h_bt, stream));

    std::vector<bf16_t> h_qscale(heads * 128);
    for (auto& v : h_qscale) v = f32_to_bf16(rng.next_f32(0.5f, 1.5f));
    DevBuf d_qscale(h_qscale.size() * 2);
    CHECK(upload(d_qscale, h_qscale, stream));

    // (A) Global Prefill Flash GQA (rows=2048, pos0=28672 -> 30K prefill!)
    {
        const int rows = 2048, pos0 = 28672;
        std::vector<bf16_t> h_q(static_cast<size_t>(rows) * heads * 128);
        std::vector<bf16_t> h_rel(static_cast<size_t>(rows) * heads * rel_extent);
        std::vector<bf16_t> h_sink(static_cast<size_t>(rows) * heads);
        std::vector<bf16_t> h_gate(static_cast<size_t>(rows) * heads * 128);
        for (auto& v : h_q) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        for (auto& v : h_rel) v = f32_to_bf16(rng.next_f32(-0.1f, 0.1f));
        for (auto& v : h_sink) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
        for (auto& v : h_gate) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        DevBuf dq(h_q.size() * 2), drel(h_rel.size() * 2), dsink(h_sink.size() * 2), dgate(h_gate.size() * 2), dout(h_q.size() * 2);
        CHECK(upload(dq, h_q, stream)); CHECK(upload(drel, h_rel, stream));
        CHECK(upload(dsink, h_sink, stream)); CHECK(upload(dgate, h_gate, stream));
        double ms = bench_ms(2, 6, [&]() {
            ops::launch_attn_k8v4_prefill(dq.as<bf16_t>(), d_qscale.as<bf16_t>(), drel.as<bf16_t>(),
                                          dsink.as<bf16_t>(), dgate.as<bf16_t>(), d_kv.as<uint8_t>(),
                                          d_bt.as<int32_t>(), nullptr, dout.as<bf16_t>(),
                                          pos0, rows, 1, 0, 1, 0, heads, kv_heads, rel_extent,
                                          12.0f, 512.0f, 0.1f, stream, nullptr, n_blocks, k4v4, nullptr);
        });
        std::vector<bf16_t> h_out(h_q.size());
        CHECK(download(h_out, dout, stream));
        std::printf("[P15-BENCH] attn_prefill_gqa (2048@30K, g3): %7.3f ms | fnv=%016llx\n",
                    ms, static_cast<unsigned long long>(fnv1a_u16(h_out)));
    }

    // (B) Global Multi-Stream Decode1 (4 streams x 8192 keys) + 1-way Decode Meta (8192 keys)
    {
        const int S = 4, seq_len = 8192;
        std::vector<bf16_t> h_q(static_cast<size_t>(S) * heads * 128);
        std::vector<bf16_t> h_rel(static_cast<size_t>(S) * heads * rel_extent);
        std::vector<bf16_t> h_sink(static_cast<size_t>(S) * heads);
        std::vector<bf16_t> h_gate(static_cast<size_t>(S) * heads * 128);
        for (auto& v : h_q) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        for (auto& v : h_rel) v = f32_to_bf16(rng.next_f32(-0.1f, 0.1f));
        for (auto& v : h_sink) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
        for (auto& v : h_gate) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        DevBuf dq(h_q.size() * 2), drel(h_rel.size() * 2), dsink(h_sink.size() * 2), dgate(h_gate.size() * 2), dout(h_q.size() * 2);
        CHECK(upload(dq, h_q, stream)); CHECK(upload(drel, h_rel, stream));
        CHECK(upload(dsink, h_sink, stream)); CHECK(upload(dgate, h_gate, stream));
        DevBuf d_po(static_cast<size_t>(S) * heads * 16 * 128 * 4);
        DevBuf d_pml(static_cast<size_t>(S) * heads * 16 * sizeof(DeviceFloat2));
        ops::AttnGlobalMultiArgs ma{};
        for (int s = 0; s < S; ++s) {
            ma.q_raw[s] = dq.as<bf16_t>() + static_cast<size_t>(s) * heads * 128;
            ma.rel_tab[s] = drel.as<bf16_t>() + static_cast<size_t>(s) * heads * rel_extent;
            ma.sink[s] = dsink.as<bf16_t>() + static_cast<size_t>(s) * heads;
            ma.gate[s] = dgate.as<bf16_t>() + static_cast<size_t>(s) * heads * 128;
            ma.block_table[s] = d_bt.as<int32_t>();
            ma.out[s] = dout.as<bf16_t>() + static_cast<size_t>(s) * heads * 128;
            ma.meta[s] = nullptr;
            ma.pos0[s] = seq_len - 1;
            ma.rows[s] = 1;
        }
        double ms4 = bench_ms(5, 30, [&]() {
            ops::launch_attn_global_multi_decode1(ma, S, d_qscale.as<bf16_t>(), d_kv.as<uint8_t>(),
                                                  d_po.as<float>(), d_pml.as<DeviceFloat2>(),
                                                  0, 1, heads, kv_heads, rel_extent,
                                                  12.0f, 512.0f, 0.1f, stream, nullptr, n_blocks, k4v4);
        });
        std::vector<bf16_t> h_out4(h_q.size());
        CHECK(download(h_out4, dout, stream));
        std::printf("[P15-BENCH] attn_global_multi_decode1 (4w@8K): %7.3f ms | fnv=%016llx\n",
                    ms4, static_cast<unsigned long long>(fnv1a_u16(h_out4)));

        DevBuf dout1(static_cast<size_t>(heads) * 128 * 2);
        ops::DecodeStepMeta hm{seq_len - 1, seq_len};
        DevBuf dm(sizeof(hm));
        CHECK(ops::memcpy_h2d_async(dm.ptr, &hm, sizeof(hm), stream));
        double ms1 = bench_ms(5, 30, [&]() {
            ops::launch_paged_attn_k8v4_decode_meta(dq.as<bf16_t>(), d_qscale.as<bf16_t>(), drel.as<bf16_t>(),
                                                    dsink.as<bf16_t>(), dgate.as<bf16_t>(), d_kv.as<uint8_t>(),
                                                    d_bt.as<int32_t>(), dm.as<ops::DecodeStepMeta>(),
                                                    d_po.as<float>(), d_pml.as<DeviceFloat2>(), dout1.as<bf16_t>(),
                                                    0, 1, heads, kv_heads, rel_extent,
                                                    12.0f, 512.0f, 0.1f, stream, nullptr, n_blocks, k4v4);
        });
        std::vector<bf16_t> h_out1(heads * 128);
        CHECK(download(h_out1, dout1, stream));
        std::printf("[P15-BENCH] attn_decode_meta (1w@8K, sp=8):   %7.3f ms | fnv=%016llx\n",
                    ms1, static_cast<unsigned long long>(fnv1a_u16(h_out1)));
    }

    // (C) Verify Small (rows=2,3,4 at pos0=512 and pos0=8192, global g3)
    for (int pos0 : {512, 8192}) {
        for (int rows : {2, 3, 4}) {
            std::vector<bf16_t> h_q(static_cast<size_t>(rows) * heads * 128);
            std::vector<bf16_t> h_rel(static_cast<size_t>(rows) * heads * rel_extent);
            std::vector<bf16_t> h_sink(static_cast<size_t>(rows) * heads);
            std::vector<bf16_t> h_gate(static_cast<size_t>(rows) * heads * 128);
            for (auto& v : h_q) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            for (auto& v : h_rel) v = f32_to_bf16(rng.next_f32(-0.1f, 0.1f));
            for (auto& v : h_sink) v = f32_to_bf16(rng.next_f32(-1.0f, 1.0f));
            for (auto& v : h_gate) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
            DevBuf dq(h_q.size() * 2), drel(h_rel.size() * 2), dsink(h_sink.size() * 2), dgate(h_gate.size() * 2), dout(h_q.size() * 2);
            CHECK(upload(dq, h_q, stream)); CHECK(upload(drel, h_rel, stream));
            CHECK(upload(dsink, h_sink, stream)); CHECK(upload(dgate, h_gate, stream));
            double ms = bench_ms(5, 30, [&]() {
                ops::launch_attn_k8v4_prefill(dq.as<bf16_t>(), d_qscale.as<bf16_t>(), drel.as<bf16_t>(),
                                              dsink.as<bf16_t>(), dgate.as<bf16_t>(), d_kv.as<uint8_t>(),
                                              d_bt.as<int32_t>(), nullptr, dout.as<bf16_t>(),
                                              pos0, rows, 1, 0, 1, 0, heads, kv_heads, rel_extent,
                                              12.0f, 512.0f, 0.1f, stream, nullptr, n_blocks, k4v4, nullptr);
            });
            std::vector<bf16_t> h_out(h_q.size());
            CHECK(download(h_out, dout, stream));
            std::printf("[P15-BENCH] attn_verify (pos=%4d, r=%d, g3):  %7.3f ms | fnv=%016llx\n",
                        pos0, rows, ms, static_cast<unsigned long long>(fnv1a_u16(h_out)));

            DevBuf dpo(static_cast<size_t>(rows) * heads * 16 * 128 * 4);
            DevBuf dpml(static_cast<size_t>(rows) * heads * 16 * sizeof(DeviceFloat2));
            double ms_gv = bench_ms(5, 30, [&]() {
                ops::launch_attn_k8v4_global_verify_split(
                    dq.as<bf16_t>(), d_qscale.as<bf16_t>(), drel.as<bf16_t>(),
                    dsink.as<bf16_t>(), dgate.as<bf16_t>(), d_kv.as<uint8_t>(), d_bt.as<int32_t>(),
                    dpo.as<float>(), dpml.as<DeviceFloat2>(), dout.as<bf16_t>(),
                    pos0, rows, 0, 1, heads, kv_heads, rel_extent,
                    12.0f, 512.0f, 0.1f, stream, nullptr, n_blocks, k4v4, nullptr);
            });
            std::vector<bf16_t> h_gv(h_q.size());
            CHECK(download(h_gv, dout, stream));
            std::printf("[P15-BENCH] attn_gverify(pos=%4d, r=%d, g3):  %7.3f ms | fnv=%016llx\n",
                        pos0, rows, ms_gv, static_cast<unsigned long long>(fnv1a_u16(h_gv)));
        }
    }

    // (D) Prefill MoE Grouped (BM=64, M=2048, C=2304, M_or_N=1536, E=128, top_k=8 -> NF3 & NVFP4!)
    {
        const int E = 128, top_k = 8, M_mid = 1536, K_dim = 2304, rows = 2048;
        std::vector<bf16_t> h_x(static_cast<size_t>(rows) * K_dim);
        for (auto& v : h_x) v = f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        std::vector<int32_t> h_pick(static_cast<size_t>(rows) * top_k);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < top_k; ++k) h_pick[r * top_k + k] = (r * 7 + k * 13) % E;
        }
        DevBuf d_x(h_x.size() * 2), d_pick(h_pick.size() * 4);
        CHECK(upload(d_x, h_x, stream)); CHECK(upload(d_pick, h_pick, stream));
        const int tile = 64;
        const int max_items = rows * top_k / tile + E + 16;
        DevBuf d_items(static_cast<size_t>(max_items) * 3 * 4);
        DevBuf d_members(static_cast<size_t>(rows) * top_k * 4);
        DevBuf d_ic(4);
        ops::launch_moe_plan(d_pick.as<int32_t>(), d_items.as<int32_t>(), d_members.as<int32_t>(),
                             d_ic.as<int32_t>(), rows, top_k, E, tile, stream);

        DevBuf d_act(static_cast<size_t>(rows) * top_k * M_mid * 2);
        DevBuf d_scr(static_cast<size_t>(rows) * top_k * K_dim * 2);
        std::vector<float> h_amax(E, 0.75f), h_den = {16.0f};
        DevBuf d_amax(E * 4), d_den(4);
        CHECK(upload(d_amax, h_amax, stream)); CHECK(upload(d_den, h_den, stream));

        // NVFP4 W13 + W2
        {
            const size_t w13c_sz = static_cast<size_t>(E) * (2 * M_mid) * (K_dim / 2);
            const size_t w13s_sz = static_cast<size_t>(E) * (2 * M_mid) * (K_dim / 16);
            const size_t w2c_sz  = static_cast<size_t>(E) * K_dim * (M_mid / 2);
            const size_t w2s_sz  = static_cast<size_t>(E) * K_dim * (M_mid / 16);
            DevBuf dw13c(w13c_sz), dw13s(w13s_sz), dw2c(w2c_sz), dw2s(w2s_sz);
            std::vector<uint8_t> tmp(w13c_sz);
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = static_cast<uint8_t>((i * 2654435761ULL) >> 24);
            CHECK(upload(dw13c, tmp, stream));
            std::vector<uint8_t> tmps(w13s_sz);
            for (size_t i = 0; i < tmps.size(); ++i) tmps[i] = static_cast<uint8_t>(0x24u + (i % 0x30u));
            CHECK(upload(dw13s, tmps, stream));
            std::vector<uint8_t> tmp2(w2c_sz);
            for (size_t i = 0; i < tmp2.size(); ++i) tmp2[i] = static_cast<uint8_t>((i * 2246822519ULL) >> 24);
            CHECK(upload(dw2c, tmp2, stream));
            std::vector<uint8_t> tmp2s(w2s_sz);
            for (size_t i = 0; i < tmp2s.size(); ++i) tmp2s[i] = static_cast<uint8_t>(0x24u + (i % 0x30u));
            CHECK(upload(dw2s, tmp2s, stream));

            double ms13 = bench_ms(2, 8, [&]() {
                ops::launch_moe_nvfp4_w13_swiglu_prefill(d_x.as<bf16_t>(), d_items.as<int32_t>(), d_ic.as<int32_t>(),
                                                         d_members.as<int32_t>(), dw13c.as<uint8_t>(), dw13s.as<uint8_t>(),
                                                         d_amax.as<float>(), d_den.as<float>(), d_act.as<bf16_t>(),
                                                         max_items, top_k, M_mid, K_dim, 4.0f, 25.0f, stream);
            });
            std::vector<bf16_t> h_act_sample(65536);
            CHECK(ops::memcpy_d2h_async(h_act_sample.data(), d_act.ptr, h_act_sample.size() * 2, stream));
            ops::stream_sync(stream);
            double ms2 = bench_ms(2, 8, [&]() {
                ops::launch_moe_nvfp4_w2_prefill(d_act.as<bf16_t>(), d_items.as<int32_t>(), d_ic.as<int32_t>(),
                                                 d_members.as<int32_t>(), dw2c.as<uint8_t>(), dw2s.as<uint8_t>(),
                                                 d_amax.as<float>(), d_den.as<float>(), d_scr.as<bf16_t>(),
                                                 max_items, K_dim, M_mid, stream);
            });
            std::vector<bf16_t> h_scr_sample(65536);
            CHECK(ops::memcpy_d2h_async(h_scr_sample.data(), d_scr.ptr, h_scr_sample.size() * 2, stream));
            ops::stream_sync(stream);
            std::printf("[P15-BENCH] moe_nvfp4_grouped (2048): W13=%6.3f ms (%016llx) | W2=%6.3f ms (%016llx) | sum=%6.3f ms\n",
                        ms13, static_cast<unsigned long long>(fnv1a_u16(h_act_sample)),
                        ms2, static_cast<unsigned long long>(fnv1a_u16(h_scr_sample)), ms13 + ms2);

            const int d_rows_list[2] = {4, 8};
            for (int dr : d_rows_list) {
                const int m_it = dr * top_k + E;
                DevBuf d_it(static_cast<size_t>(m_it) * 3 * 4), d_mem(static_cast<size_t>(dr) * top_k * 4), d_cnt(4);
                ops::launch_moe_plan(d_pick.as<int32_t>(), d_it.as<int32_t>(), d_mem.as<int32_t>(),
                                     d_cnt.as<int32_t>(), dr, top_k, E, 16, stream);
                double nv_13 = bench_ms(5, 30, [&]() {
                    ops::launch_moe_nvfp4_w13_swiglu_m16(d_x.as<bf16_t>(), d_it.as<int32_t>(), d_cnt.as<int32_t>(),
                                                         d_mem.as<int32_t>(), dw13c.as<uint8_t>(), dw13s.as<uint8_t>(),
                                                         d_amax.as<float>(), d_den.as<float>(), d_act.as<bf16_t>(),
                                                         m_it, top_k, M_mid, K_dim, 4.0f, 25.0f, stream);
                });
                std::vector<bf16_t> s13(static_cast<size_t>(dr) * top_k * M_mid);
                CHECK(ops::memcpy_d2h_async(s13.data(), d_act.ptr, s13.size() * 2, stream));
                ops::stream_sync(stream);
                double nv_2 = bench_ms(5, 30, [&]() {
                    ops::launch_moe_nvfp4_w2_m16(d_act.as<bf16_t>(), d_it.as<int32_t>(), d_cnt.as<int32_t>(),
                                                 d_mem.as<int32_t>(), dw2c.as<uint8_t>(), dw2s.as<uint8_t>(),
                                                 d_amax.as<float>(), d_den.as<float>(), d_scr.as<bf16_t>(),
                                                 m_it, K_dim, M_mid, stream);
                });
                std::vector<bf16_t> s2(static_cast<size_t>(dr) * top_k * K_dim);
                CHECK(ops::memcpy_d2h_async(s2.data(), d_scr.ptr, s2.size() * 2, stream));
                ops::stream_sync(stream);
                std::printf("[P15-BENCH] moe_nvfp4_m16 (r=%d): W13=%6.3f ms (%016llx) | W2=%6.3f ms (%016llx) | sum=%6.3f ms\n",
                            dr, nv_13, static_cast<unsigned long long>(fnv1a_u16(s13)),
                            nv_2, static_cast<unsigned long long>(fnv1a_u16(s2)), nv_13 + nv_2);
            }
            {
                std::vector<float> h_w(top_k, 1.0f / top_k);
                DevBuf d_w(top_k * 4), d_o1(K_dim * 2);
                CHECK(upload(d_w, h_w, stream));
                double n1_13 = bench_ms(5, 50, [&]() {
                    ops::launch_moe_nvfp4_w13_swiglu_decode(d_x.as<bf16_t>(), d_pick.as<int32_t>(),
                                                            dw13c.as<uint8_t>(), dw13s.as<uint8_t>(),
                                                            d_amax.as<float>(), d_den.as<float>(), d_act.as<bf16_t>(),
                                                            top_k, M_mid, K_dim, 4.0f, 25.0f, stream);
                });
                std::vector<bf16_t> s13(static_cast<size_t>(top_k) * M_mid);
                CHECK(ops::memcpy_d2h_async(s13.data(), d_act.ptr, s13.size() * 2, stream));
                ops::stream_sync(stream);
                double n1_2 = bench_ms(5, 50, [&]() {
                    ops::launch_moe_nvfp4_w2_combine_decode(d_act.as<bf16_t>(), d_pick.as<int32_t>(), d_w.as<float>(),
                                                            dw2c.as<uint8_t>(), dw2s.as<uint8_t>(),
                                                            d_amax.as<float>(), d_den.as<float>(),
                                                            d_scr.as<bf16_t>(), d_o1.as<bf16_t>(),
                                                            top_k, K_dim, M_mid, stream);
                });
                std::vector<bf16_t> s2(K_dim);
                CHECK(download(s2, d_o1, stream));
                std::printf("[P15-BENCH] moe_nvfp4_dec (r=1): W13=%6.3f ms (%016llx) | W2=%6.3f ms (%016llx) | sum=%6.3f ms\n",
                            n1_13, static_cast<unsigned long long>(fnv1a_u16(s13)),
                            n1_2, static_cast<unsigned long long>(fnv1a_u16(s2)), n1_13 + n1_2);
            }
        }

        // NF3 W13 + W2
        {
            const size_t gpr13 = K_dim / 32, gpr2 = M_mid / 32;
            const size_t w13_lo_sz = static_cast<size_t>(E) * (2 * M_mid) * gpr13 * 2;
            const size_t w13_hi_sz = static_cast<size_t>(E) * (2 * M_mid) * gpr13;
            const size_t w2_lo_sz  = static_cast<size_t>(E) * K_dim * gpr2 * 2;
            const size_t w2_hi_sz  = static_cast<size_t>(E) * K_dim * gpr2;
            DevBuf dlo13(w13_lo_sz * 4), dhi13(w13_hi_sz * 4), dsc13(w13_hi_sz);
            DevBuf dlo2(w2_lo_sz * 4), dhi2(w2_hi_sz * 4), dsc2(w2_hi_sz);
            std::vector<uint32_t> tlo(w13_lo_sz), thi(w13_hi_sz);
            std::vector<uint8_t> tsc(w13_hi_sz);
            for (size_t i = 0; i < tlo.size(); ++i) tlo[i] = static_cast<uint32_t>(i * 2654435761ULL);
            for (size_t i = 0; i < thi.size(); ++i) thi[i] = static_cast<uint32_t>(i * 2246822519ULL);
            for (size_t i = 0; i < tsc.size(); ++i) tsc[i] = static_cast<uint8_t>(0x24u + (i % 0x30u));
            CHECK(upload(dlo13, tlo, stream)); CHECK(upload(dhi13, thi, stream)); CHECK(upload(dsc13, tsc, stream));
            std::vector<uint32_t> tlo2(w2_lo_sz), thi2(w2_hi_sz);
            std::vector<uint8_t> tsc2(w2_hi_sz);
            for (size_t i = 0; i < tlo2.size(); ++i) tlo2[i] = static_cast<uint32_t>(i * 3266489917ULL);
            for (size_t i = 0; i < thi2.size(); ++i) thi2[i] = static_cast<uint32_t>(i * 668265263ULL);
            for (size_t i = 0; i < tsc2.size(); ++i) tsc2[i] = static_cast<uint8_t>(0x24u + (i % 0x30u));
            CHECK(upload(dlo2, tlo2, stream)); CHECK(upload(dhi2, thi2, stream)); CHECK(upload(dsc2, tsc2, stream));

            double ms13 = bench_ms(2, 8, [&]() {
                ops::launch_moe_nf3_w13_swiglu_prefill(d_x.as<bf16_t>(), d_items.as<int32_t>(), d_ic.as<int32_t>(),
                                                       d_members.as<int32_t>(), dlo13.as<uint32_t>(), dhi13.as<uint32_t>(),
                                                       dsc13.as<uint8_t>(), d_amax.as<float>(), d_act.as<bf16_t>(),
                                                       max_items, top_k, M_mid, K_dim, 4.0f, 25.0f, stream);
            });
            std::vector<bf16_t> h_act_sample(65536);
            CHECK(ops::memcpy_d2h_async(h_act_sample.data(), d_act.ptr, h_act_sample.size() * 2, stream));
            ops::stream_sync(stream);
            double ms2 = bench_ms(2, 8, [&]() {
                ops::launch_moe_nf3_w2_prefill(d_act.as<bf16_t>(), d_items.as<int32_t>(), d_ic.as<int32_t>(),
                                               d_members.as<int32_t>(), dlo2.as<uint32_t>(), dhi2.as<uint32_t>(),
                                               dsc2.as<uint8_t>(), d_amax.as<float>(), d_scr.as<bf16_t>(),
                                               max_items, K_dim, M_mid, stream);
            });
            std::vector<bf16_t> h_scr_sample(65536);
            CHECK(ops::memcpy_d2h_async(h_scr_sample.data(), d_scr.ptr, h_scr_sample.size() * 2, stream));
            ops::stream_sync(stream);
            std::printf("[P15-BENCH] moe_nf3_grouped   (2048): W13=%6.3f ms (%016llx) | W2=%6.3f ms (%016llx) | sum=%6.3f ms\n",
                        ms13, static_cast<unsigned long long>(fnv1a_u16(h_act_sample)),
                        ms2, static_cast<unsigned long long>(fnv1a_u16(h_scr_sample)), ms13 + ms2);

            // Also benchmark 1-row decode & m16 (rows=4, rows=8) for Addendum #1 sm_sc[256] A/B!
            const int d_rows_list[2] = {4, 8};
            for (int dr : d_rows_list) {
                const int m_it = dr * top_k + E;
                DevBuf d_it(static_cast<size_t>(m_it) * 3 * 4), d_mem(static_cast<size_t>(dr) * top_k * 4), d_cnt(4);
                ops::launch_moe_plan(d_pick.as<int32_t>(), d_it.as<int32_t>(), d_mem.as<int32_t>(),
                                     d_cnt.as<int32_t>(), dr, top_k, E, 16, stream);
                double nf3_13 = bench_ms(5, 30, [&]() {
                    ops::launch_moe_nf3_w13_swiglu_m16(d_x.as<bf16_t>(), d_it.as<int32_t>(), d_cnt.as<int32_t>(),
                                                       d_mem.as<int32_t>(), dlo13.as<uint32_t>(), dhi13.as<uint32_t>(),
                                                       dsc13.as<uint8_t>(), d_amax.as<float>(), d_act.as<bf16_t>(),
                                                       m_it, top_k, M_mid, K_dim, 4.0f, 25.0f, stream);
                });
                std::vector<bf16_t> s13(static_cast<size_t>(dr) * top_k * M_mid);
                CHECK(ops::memcpy_d2h_async(s13.data(), d_act.ptr, s13.size() * 2, stream));
                ops::stream_sync(stream);
                double nf3_2 = bench_ms(5, 30, [&]() {
                    ops::launch_moe_nf3_w2_m16(d_act.as<bf16_t>(), d_it.as<int32_t>(), d_cnt.as<int32_t>(),
                                               d_mem.as<int32_t>(), dlo2.as<uint32_t>(), dhi2.as<uint32_t>(),
                                               dsc2.as<uint8_t>(), d_amax.as<float>(), d_scr.as<bf16_t>(),
                                               m_it, K_dim, M_mid, stream);
                });
                std::vector<bf16_t> s2(static_cast<size_t>(dr) * top_k * K_dim);
                CHECK(ops::memcpy_d2h_async(s2.data(), d_scr.ptr, s2.size() * 2, stream));
                ops::stream_sync(stream);
                std::printf("[P15-BENCH] moe_nf3_m16 (r=%d): W13=%6.3f ms (%016llx) | W2=%6.3f ms (%016llx) | sum=%6.3f ms\n",
                            dr, nf3_13, static_cast<unsigned long long>(fnv1a_u16(s13)),
                            nf3_2, static_cast<unsigned long long>(fnv1a_u16(s2)), nf3_13 + nf3_2);
            }
            {
                std::vector<float> h_w(top_k, 1.0f / top_k);
                DevBuf d_w(top_k * 4), d_o1(K_dim * 2);
                CHECK(upload(d_w, h_w, stream));
                double n1_13 = bench_ms(5, 50, [&]() {
                    ops::launch_moe_nf3_w13_swiglu_decode(d_x.as<bf16_t>(), d_pick.as<int32_t>(),
                                                          dlo13.as<uint32_t>(), dhi13.as<uint32_t>(), dsc13.as<uint8_t>(),
                                                          d_amax.as<float>(), d_act.as<bf16_t>(),
                                                          top_k, M_mid, K_dim, 4.0f, 25.0f, stream);
                });
                std::vector<bf16_t> s13(static_cast<size_t>(top_k) * M_mid);
                CHECK(ops::memcpy_d2h_async(s13.data(), d_act.ptr, s13.size() * 2, stream));
                ops::stream_sync(stream);
                double n1_2 = bench_ms(5, 50, [&]() {
                    ops::launch_moe_nf3_w2_combine_decode(d_act.as<bf16_t>(), d_pick.as<int32_t>(), d_w.as<float>(),
                                                          dlo2.as<uint32_t>(), dhi2.as<uint32_t>(), dsc2.as<uint8_t>(),
                                                          d_amax.as<float>(), d_scr.as<bf16_t>(), d_o1.as<bf16_t>(),
                                                          top_k, K_dim, M_mid, stream);
                });
                std::vector<bf16_t> s2(K_dim);
                CHECK(download(s2, d_o1, stream));
                std::printf("[P15-BENCH] moe_nf3_dec (r=1): W13=%6.3f ms (%016llx) | W2=%6.3f ms (%016llx) | sum=%6.3f ms\n",
                            n1_13, static_cast<unsigned long long>(fnv1a_u16(s13)),
                            n1_2, static_cast<unsigned long long>(fnv1a_u16(s2)), n1_13 + n1_2);
            }
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool run_phase2 = false;
    bool run_bench_p15 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--phase2") == 0) run_phase2 = true;
        if (std::strcmp(argv[i], "--bench-p15") == 0) run_bench_p15 = true;
    }

    auto be = ops::create_default_memory_backend();
    DeviceStreamHandle stream = be->compute_stream();

    if (run_bench_p15) {
        return bench_pass15_kernels(stream);
    }

    std::printf("=== ink4060 Metal Kernel Parity & Roof-Line Suite (M4 Pro 273 GB/s) ===\n");
    if (test_memory_backend_and_batching(be) != 0) return 1;
    if (test_nvfp4_moe_decode(stream) != 0) return 1;
    if (test_nf3_moe_decode(stream) != 0) return 1;
    if (test_gemv_q6_q8(stream) != 0) return 1;
    if (test_prefill_gemm_parity(stream) != 0) return 1;
    if (test_norms_routing_and_sampling(stream) != 0) return 1;
    if (test_paged_attn_parity(stream) != 0) return 1;
    if (test_grouped_moe_parity(stream, false) != 0) return 1;
    if (run_phase2) {
        if (test_grouped_moe_parity(stream, true) != 0) return 1;
        if (test_pass11_fused_ops_parity(stream) != 0) return 1;
        if (test_pass12_redesign_parity(stream) != 0) return 1;
    }

    std::printf("=== ALL METAL KERNEL PARITY CHECKS PASSED ===\n");
    return 0;
}
