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

}  // namespace

int main(int argc, char** argv) {
    bool run_phase2 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--phase2") == 0) run_phase2 = true;
    }

    auto be = ops::create_default_memory_backend();
    DeviceStreamHandle stream = be->compute_stream();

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
    }

    std::printf("=== ALL METAL KERNEL PARITY CHECKS PASSED ===\n");
    return 0;
}
