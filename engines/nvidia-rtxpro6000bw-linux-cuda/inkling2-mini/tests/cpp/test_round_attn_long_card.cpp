// Card test and isolated benchmark of the long-context attention kernels of node D3 (kernels/decode_attn_long.cuh)
// against the present round kernel mxd::k_dec_attn_blk<3>, on synthetic inputs (no checkpoint).
// Compiled as CUDA (cmake/d3.cmake).
// Usage: test_round_attn_long_card [--rows R] [--ctx N] [--cap C] [--reps K] [--no-check] [--no-bench] [--short] [--probe]
//   check  the two launches against k_dec_attn_blk<3>, bit for bit, for several row positions, stripe counts,
//          dimension splits and logit layouts. Exit code 1 when a value is different.
//   bench  time of one launch (K launches queued, one synchronisation; 1 warm-up before). R rows of N keys.
//          Run it under the exclusive card lock. Lines "bench NAME rows keys ms GB/s pct_of_floor".
//          The byte floor of a line counts the key or value bytes that its launches read (256 B per key and
//          key group and side) at 1,536 GB/s.
//   --short  also the time at 650, 4,096 and 19,000 keys.
//   --probe  read probes: the memory rate of several thread-to-address maps on the same bytes (k_probe).
// Memory: 2 x R x C x 2,048 B (5.6 GiB at R = 16, C = 86,016) + scratch.
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/numeric.hpp"
#include "kernels/ref_kernels.cuh"
#include "kernels/decode_round.cuh"
#include "kernels/decode_attn_long.cuh"
#include "engine/round_attn_long.cuh"

namespace {

using namespace mx;
constexpr int H = 24, KH = 8, HG = 3, EXT = 1024;
constexpr double kPeak = 1536e9;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
uint64_t g_seed = 0x13198A2E03707344ull;
uint32_t rnd32() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(g_seed >> 32);
}
float rndf(float scale) { return (static_cast<float>(rnd32() >> 8) / 8388608.0f - 1.0f) * scale; }
template <class T>
T* dev(size_t n) {
    void* p = nullptr;
    cu(cudaMalloc(&p, (n ? n : 1) * sizeof(T)), "cudaMalloc");
    return static_cast<T*>(p);
}
uint16_t* dev_bf16(size_t n, float scale) {
    std::vector<uint16_t> h(n);
    for (auto& x : h) x = f32_to_bf16(rndf(scale));
    uint16_t* p = dev<uint16_t>(n);
    cu(cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice), "copy");
    return p;
}

// Pseudo-random BF16 values in (-scale, scale) on the device.
__global__ void k_fill(uint16_t* p, int64_t n, uint64_t seed, float scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = (static_cast<uint64_t>(i) + seed) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 32;
    const float f = (static_cast<float>(static_cast<uint32_t>(x) >> 8) / 8388608.0f - 1.0f) * scale;
    p[i] = f32_to_bf16(f);
}

// Copy of mxd::k_dec_attn_blk<HG> with ablation exits (the split of the present kernel by role):
// ABL 1: the key loads only, then return. 2: keys and logits (read + score), then return.
// 3: 2 and the value staging without the sums. The output is not valid.
template <int ABL>
__global__ void k_blk_abl(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off) {
    __shared__ __align__(16) uint16_t sv[128 * 128];
    __shared__ float sl[HG][128];
    __shared__ float qs[HG][128];
    __shared__ float sh[128];
    const int t = blockIdx.y, g = blockIdx.x, d = threadIdx.x;
    const int64_t row0 = static_cast<int64_t>(t) * a.H + static_cast<int64_t>(g) * HG;
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) qs[hh][d] = bf16_to_f32(a.q[(row0 + hh) * 128 + d]);
    __syncthreads();
    const int64_t pos = row_pos[t];
    const uint16_t* kcache = mxd::at_off(a.kcache, row_off[t]);
    const uint16_t* vcache = mxd::at_off(a.vcache, row_off[t]);
    const int64_t n = pos + 1;
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    float* L = a.scratch + row0 * a.maxkeys;
    float mxv[HG];
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) mxv[hh] = -INFINITY;
    for (int64_t jj = d; jj < n; jj += 128) {
        const uint4* k = reinterpret_cast<const uint4*>(kcache + jj * kstride + g * 128);
        uint4 r[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) r[i] = k[i];
        float dot[HG] = {};
        if (ABL == 1) {
            uint32_t x = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) x ^= r[i].x ^ r[i].y ^ r[i].z ^ r[i].w;
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) dot[hh] = static_cast<float>(x & 255u);
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float kv = bf16_to_f32(mxd::u4_bf16(r[i], e));
#pragma unroll
                    for (int hh = 0; hh < HG; ++hh) dot[hh] = fmaf(qs[hh][i * 8 + e], kv, dot[hh]);
                }
            }
        }
#pragma unroll
        for (int hh = 0; hh < HG; ++hh) {
            const float l = dot[hh] * a.scaling;
            L[static_cast<int64_t>(hh) * a.maxkeys + jj] = l;
            mxv[hh] = fmaxf(mxv[hh], l);
        }
    }
    float m[HG] = {};
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) m[hh] = mxk::block_max(mxv[hh], sh);
    if (ABL != 3) return;
    for (int64_t j0 = 0; j0 < n; j0 += 128) {
        const int cnt = n - j0 < 128 ? static_cast<int>(n - j0) : 128;
        if (d < cnt) {
            const int64_t jj = j0 + d;
            const uint4* v = reinterpret_cast<const uint4*>(vcache + jj * kstride + g * 128);
            uint4 r[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) r[i] = v[i];
            uint4* dst = reinterpret_cast<uint4*>(sv + d * 128);
#pragma unroll
            for (int i = 0; i < 16; ++i) dst[i] = r[i];
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) sl[hh][d] = expf(L[static_cast<int64_t>(hh) * a.maxkeys + jj] - m[hh]);
        }
        __syncthreads();
        __syncthreads();
    }
    if (d == 0) a.out[row0 * 128] = sv[5] + static_cast<uint16_t>(sl[0][3]);
}

// Read probes (no arithmetic on the values): which thread-to-address map gets the memory rate.
// All maps read the same bytes: R rows x keys x 2,048 B of the key cache.
//   MODE 0  contiguous, one 16-byte load per thread and iteration (the map of the peak probe): CTA c reads
//           the c-th part of the bytes; thread t reads bytes 16 t + 16 blockDim i.
//   MODE 1  contiguous, 16 loads (256 B) per thread and iteration: thread t reads bytes 256 t + 256 blockDim i.
//   MODE 2  the map of the attention kernels: CTA (key group, row); thread t reads the 256 B of its key group of
//           key t + blockDim i (rows of 256 B at a stride of 2,048 B).
//   MODE 3  CTA (key group, row); 16 threads per key: thread t reads piece t mod 16 (16 B) of key t / 16 + i blockDim / 16.
template <int MODE>
__global__ void k_probe(const uint4* base, int64_t row_bytes, int64_t keys, int groups, uint32_t* sink) {
    uint32_t x = 0;
    const int tid = threadIdx.x;
    if (MODE == 0 || MODE == 1) {
        const int64_t total = row_bytes * gridDim.y / 16;   // 16-byte pieces
        const int64_t per = total / (gridDim.x * gridDim.y) / 16 * 16;     // pieces per CTA (a multiple of 16)
        const uint4* p = base + per * (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x);
        if (MODE == 0) {
            for (int64_t i = tid; i < per; i += blockDim.x) x ^= p[i].x ^ p[i].w;
        } else {
            for (int64_t i = static_cast<int64_t>(tid) * 16; i < per; i += static_cast<int64_t>(blockDim.x) * 16) {
                uint4 r[16];
#pragma unroll
                for (int l = 0; l < 16; ++l) r[l] = p[i + l];
#pragma unroll
                for (int l = 0; l < 16; ++l) x ^= r[l].x ^ r[l].w;
            }
        }
    } else {
        const uint4* p = base + (row_bytes / 16) * blockIdx.y + 16 * blockIdx.x;
        const int64_t kst = static_cast<int64_t>(groups) * 16;   // pieces per key
        if (MODE == 2) {
            for (int64_t j = tid; j < keys; j += blockDim.x) {
                uint4 r[16];
#pragma unroll
                for (int l = 0; l < 16; ++l) r[l] = p[j * kst + l];
#pragma unroll
                for (int l = 0; l < 16; ++l) x ^= r[l].x ^ r[l].w;
            }
        } else {
            const int l = tid & 15;
            for (int64_t j = tid >> 4; j < keys; j += blockDim.x >> 4) {
                const uint4 r = p[j * kst + l];
                x ^= r.x ^ r.w;
            }
        }
    }
    __shared__ uint32_t sh[1024];
    sh[tid] = x;
    __syncthreads();
    if (tid == 0) {
        uint32_t y = 0;
        for (unsigned i = 0; i < blockDim.x; ++i) y ^= sh[i];
        sink[blockIdx.y * gridDim.x + blockIdx.x] = y;
    }
}

struct Case {
    int R = 0;
    int64_t cap = 0;
    mxk::AttnArgs a{};
    int64_t *d_pos = nullptr, *d_off = nullptr;
    uint16_t* out0 = nullptr;
    uint16_t* out1 = nullptr;
    float* segmax = nullptr;
    std::vector<void*> allocs;
    void set_pos(const std::vector<int64_t>& pos) {
        cu(cudaMemcpy(d_pos, pos.data(), pos.size() * 8, cudaMemcpyHostToDevice), "pos");
    }
    void free_all() {
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
    }
};

Case make_case(int R, int64_t cap) {
    Case c;
    c.R = R;
    c.cap = cap;
    const size_t cache_n = static_cast<size_t>(R) * static_cast<size_t>(cap) * KH * 128;
    uint16_t* kcache = dev<uint16_t>(cache_n);
    uint16_t* vcache = dev<uint16_t>(cache_n);
    const unsigned blocks = static_cast<unsigned>((cache_n + 255) / 256);
    k_fill<<<blocks, 256>>>(kcache, static_cast<int64_t>(cache_n), 1, 1.0f);
    k_fill<<<blocks, 256>>>(vcache, static_cast<int64_t>(cache_n), 0x1234567, 2.0f);
    c.a.q = dev_bf16(static_cast<size_t>(R) * H * 128, 1.5f);
    c.a.rel = dev_bf16(static_cast<size_t>(R) * H * EXT, 1.0f);
    c.a.gate = dev_bf16(static_cast<size_t>(R) * H * 128, 2.0f);
    c.a.sink = dev_bf16(static_cast<size_t>(R) * H, 2.0f);
    c.a.kc = dev_bf16(static_cast<size_t>(R) * KH * 128, 1.0f);
    c.a.vc = dev_bf16(static_cast<size_t>(R) * KH * 128, 2.0f);
    c.a.kcache = kcache;
    c.a.vcache = vcache;
    c.a.maxkeys = cap + 1;
    c.a.scratch = dev<float>(static_cast<size_t>(R) * H * static_cast<size_t>(c.a.maxkeys));
    c.out0 = dev<uint16_t>(static_cast<size_t>(R) * H * 128);
    c.out1 = dev<uint16_t>(static_cast<size_t>(R) * H * 128);
    c.a.out = c.out0;
    c.a.pos0 = -1;
    c.a.cap = cap;
    c.a.window = 0;
    c.a.extent = EXT;
    c.a.H = H;
    c.a.KH = KH;
    c.a.scaling = 1.0f / std::sqrt(128.0f);
    c.d_pos = dev<int64_t>(static_cast<size_t>(R));
    c.d_off = dev<int64_t>(static_cast<size_t>(R));
    std::vector<int64_t> off(static_cast<size_t>(R));
    for (int t = 0; t < R; ++t) off[static_cast<size_t>(t)] = static_cast<int64_t>(R - 1 - t) * cap * KH * 128 * 2;   // rows and streams in another order
    cu(cudaMemcpy(c.d_off, off.data(), off.size() * 8, cudaMemcpyHostToDevice), "off");
    c.segmax = dev<float>(static_cast<size_t>(R) * H * 64);
    c.allocs = {kcache, vcache, const_cast<uint16_t*>(c.a.q), const_cast<uint16_t*>(c.a.rel), const_cast<uint16_t*>(c.a.gate),
                const_cast<uint16_t*>(c.a.sink), const_cast<uint16_t*>(c.a.kc), const_cast<uint16_t*>(c.a.vc), c.a.scratch, c.out0, c.out1,
                c.d_pos, c.d_off, c.segmax};
    cu(cudaDeviceSynchronize(), "fill");
    return c;
}

void launch_present(const Case& c, uint16_t* out) {
    mxk::AttnArgs a = c.a;
    a.out = out;
    mxd::k_dec_attn_blk<HG><<<dim3(KH, static_cast<unsigned>(c.R)), 128>>>(a, c.d_pos, c.d_off);
}
template <int ABL = 0>
void launch_logits(const Case& c, int ns, int aos) {
    mxl::k_long_logits<HG, ABL><<<dim3(static_cast<unsigned>(KH * ns), static_cast<unsigned>(c.R)), static_cast<unsigned>(mxl::long_logits_threads(HG))>>>(c.a, c.d_pos, c.d_off,
                                                                                                                                                c.segmax, ns, aos);
}
void launch_values(const Case& c, int ds, int ns, int aos, uint16_t* out) {
    mxk::AttnArgs a = c.a;
    a.out = out;
    attn_long_values(a, c.R, c.d_pos, c.d_off, c.segmax, ns, aos, ds);
}
template <int DS>
void launch_values_sums_only(const Case& c, int ns, int aos, uint16_t* out) {
    mxk::AttnArgs a = c.a;
    a.out = out;
    mxl::k_long_values<HG, DS, 2><<<dim3(static_cast<unsigned>(KH * DS), static_cast<unsigned>(c.R)), static_cast<unsigned>(mxl::long_values_threads(HG, DS))>>>(
        a, c.d_pos, c.d_off, c.segmax, ns, aos);
}

int g_bad = 0, g_checks = 0;
void check_one(Case& c, const std::vector<int64_t>& pos, const char* name) {
    const size_t n = static_cast<size_t>(c.R) * H * 128;
    c.set_pos(pos);
    cu(cudaMemset(c.out0, 0x55, n * 2), "memset");
    launch_present(c, c.out0);
    cu(cudaDeviceSynchronize(), "present");
    std::vector<uint16_t> ref(n), got(n);
    cu(cudaMemcpy(ref.data(), c.out0, n * 2, cudaMemcpyDeviceToHost), "copy");
    auto compare = [&](const char* what, int ns, int aos, int ds) {
        cu(cudaDeviceSynchronize(), "long");
        cu(cudaMemcpy(got.data(), c.out1, n * 2, cudaMemcpyDeviceToHost), "copy");
        size_t diff = 0;
        for (size_t i = 0; i < n; ++i) diff += ref[i] != got[i];
        ++g_checks;
        if (diff) {
            ++g_bad;
            std::printf("check %s rows=%d %s ns=%d aos=%d ds=%d: DIFF in %zu of %zu values\n", name, c.R, what, ns, aos, ds, diff, n);
        }
    };
    for (int ns : {1, 2, 5, 32}) {
        for (int aos : {0, 1}) {
            for (int ds : {1, 2, 4}) {
                cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
                cu(cudaMemset(c.a.scratch, 0x7f, static_cast<size_t>(c.R) * H * static_cast<size_t>(c.a.maxkeys) * 4), "memset");
                launch_logits<0>(c, ns, aos);
                launch_values(c, ds, ns, aos, c.out1);
                compare("kernels", ns, aos, ds);
            }
        }
    }
    // The launch code of the engine (RoundAttnLong) with its default switches.
    {
        AttnLongSwitches sw;
        sw.min_keys = 1;
        RoundAttnLong d3(sw);
        mxk::AttnArgs a = c.a;
        a.out = c.out1;
        cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
        int64_t max_pos = 0;
        for (int64_t p : pos) max_pos = max_pos > p ? max_pos : p;
        const int nl = d3.attn(a, c.R, true, max_pos, c.d_pos, c.d_off, true);
        const AttnLongPlan p = attn_long_plan(c.R, KH, sw);
        compare("launch code", p.ns, 1, p.ds);
        ++g_checks;
        if (nl != 2 || d3.cnt.calls != 1) {
            ++g_bad;
            std::printf("check %s rows=%d launch code: launches=%d\n", name, c.R, nl);
        }
        // Calls that the launch code does not take: 0 launches, the counter of the reason, no write to the output.
        sw.min_keys = max_pos + 2;
        RoundAttnLong d3s(sw);
        sw.on = false;
        RoundAttnLong d3o(sw);
        cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
        const int n_short = d3s.attn(a, c.R, true, max_pos, c.d_pos, c.d_off, true);
        const int n_local = d3s.attn(a, c.R, false, max_pos, c.d_pos, c.d_off, true);
        const int n_off = d3o.attn(a, c.R, true, max_pos, c.d_pos, c.d_off, true);
        cu(cudaDeviceSynchronize(), "fallback");
        cu(cudaMemcpy(got.data(), c.out1, n * 2, cudaMemcpyDeviceToHost), "copy");
        size_t touched = 0;
        for (size_t i = 0; i < n; ++i) touched += got[i] != 0xAAAAu;
        ++g_checks;
        if (n_short != 0 || n_local != 0 || n_off != 0 || touched != 0 || d3s.cnt.fallback[kAlShort] != 1 || d3s.cnt.fallback[kAlShape] != 1 ||
            d3o.cnt.fallback[kAlSwitch] != 1 || d3s.cnt.calls != 0 || d3s.segmax == nullptr || d3o.segmax != nullptr) {
            ++g_bad;
            std::printf("check %s rows=%d launch code, calls not taken: %d %d %d touched=%zu\n", name, c.R, n_short, n_local, n_off, touched);
        }
    }
    size_t zero = 0;
    for (size_t i = 0; i < n; ++i) zero += (ref[i] & 0x7fffu) == 0;
    std::printf("check %s rows=%d: done (reference zeros %zu of %zu)\n", name, c.R, zero, n);
}

double time_ms(int reps, const std::function<void()>& f) {
    f();
    cu(cudaDeviceSynchronize(), "warm");
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    cu(cudaDeviceSynchronize(), "run");
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
}
// sides: 1 = the launches read the keys or the values, 2 = both.
void line(const std::string& name, int R, int64_t keys, int sides, double ms) {
    const double bytes = static_cast<double>(R) * static_cast<double>(keys) * KH * 256.0 * sides;
    const double floor_ms = bytes / kPeak * 1e3;
    std::printf("bench %-30s rows=%2d keys=%6lld ms=%8.3f GBps=%7.1f floor_ms=%6.3f pct_of_floor=%6.1f\n", name.c_str(), R, static_cast<long long>(keys), ms,
                bytes / (ms * 1e-3) / 1e9, floor_ms, 100.0 * ms / floor_ms);
    std::fflush(stdout);
}
std::string nm(const char* fmt, int a = 0, int b = 0, int c = 0) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), fmt, a, b, c);
    return buf;
}

// full: the ablations and the complete geometry sweep (the row count of the goal cell).
void bench(Case& c, int64_t keys, int reps, bool full) {
    const int R = c.R;
    std::vector<int64_t> pos(static_cast<size_t>(R), keys - 1);
    c.set_pos(pos);
    const AttnLongSwitches sw;
    const AttnLongPlan plan = attn_long_plan(R, KH, sw);
    line("present", R, keys, 2, time_ms(reps, [&] { launch_present(c, c.out0); }));
    for (int ns : {1, 2, 3, 4, 8, 16, 32}) {
        if (!(full ? ns <= 4 * plan.ns + 4 : (ns == plan.ns || ns * 2 == plan.ns || ns == plan.ns * 2))) continue;
        line(nm("logits_ns%d_aos", ns), R, keys, 1, time_ms(reps, [&] { launch_logits<0>(c, ns, 1); }));
    }
    if (full) {
        for (int ns : {1, 2}) {
            line(nm("logits_ns%d_soa", ns), R, keys, 1, time_ms(reps, [&] { launch_logits<0>(c, ns, 0); }));
            line(nm("logits_ns%d_aos_stage_only", ns), R, keys, 1, time_ms(reps, [&] { launch_logits<1>(c, ns, 1); }));
            line(nm("logits_ns%d_aos_dots_only", ns), R, keys, 1, time_ms(reps, [&] { launch_logits<2>(c, ns, 1); }));
        }
    }
    for (int aos : {1, 0}) {
        if (!aos && !full) continue;
        launch_logits<0>(c, plan.ns, aos);   // valid logits and maxima for the value launches
        cu(cudaDeviceSynchronize(), "logits");
        for (int ds : {1, 2, 4}) line(nm(aos ? "values_ds%d_aos" : "values_ds%d_soa", ds), R, keys, 1, time_ms(reps, [&] { launch_values(c, ds, plan.ns, aos, c.out1); }));
    }
    if (full) {
        line("values_ds1_sums_only", R, keys, 1, time_ms(reps, [&] { launch_values_sums_only<1>(c, plan.ns, 1, c.out1); }));
        line("values_ds2_sums_only", R, keys, 1, time_ms(reps, [&] { launch_values_sums_only<2>(c, plan.ns, 1, c.out1); }));
    }
    line(nm("long_plan_ns%d_ds%d", plan.ns, plan.ds), R, keys, 2, time_ms(reps, [&] {
             launch_logits<0>(c, plan.ns, 1);
             launch_values(c, plan.ds, plan.ns, 1, c.out1);
         }));
    line("present_again", R, keys, 2, time_ms(reps, [&] { launch_present(c, c.out0); }));
}

void probes(Case& c, int64_t keys, int reps) {
    const int R = c.R;
    const int64_t row_bytes = c.cap * KH * 256;
    const uint4* base = reinterpret_cast<const uint4*>(c.a.kcache);
    uint32_t* sink = dev<uint32_t>(1 << 20);
    // Modes 0 and 1 read R x cap keys (all bytes of the cache); the line uses that key count.
    for (int th : {128, 256, 1024}) {
        for (int g : {128, 512, 1504, 6016}) {
            if (static_cast<int64_t>(g) * R > (1 << 20)) continue;
            line(nm("probe_contig_1load_g%d_t%d", g * R, th), R, c.cap, 1, time_ms(reps, [&] { k_probe<0><<<dim3(static_cast<unsigned>(g), static_cast<unsigned>(R)), static_cast<unsigned>(th)>>>(base, row_bytes, keys, KH, sink); }));
        }
    }
    for (int th : {128, 256}) {
        for (int g : {8, 16, 64, 256}) {
            line(nm("probe_contig_16load_g%d_t%d", g * R, th), R, c.cap, 1, time_ms(reps, [&] { k_probe<1><<<dim3(static_cast<unsigned>(g), static_cast<unsigned>(R)), static_cast<unsigned>(th)>>>(base, row_bytes, keys, KH, sink); }));
        }
    }
    for (int th : {128, 256, 512})
        line(nm("probe_kernel_map_t%d", th), R, keys, 1, time_ms(reps, [&] { k_probe<2><<<dim3(KH, static_cast<unsigned>(R)), static_cast<unsigned>(th)>>>(base, row_bytes, keys, KH, sink); }));
    for (int th : {128, 256, 512, 1024})
        line(nm("probe_piece_map_t%d", th), R, keys, 1, time_ms(reps, [&] { k_probe<3><<<dim3(KH, static_cast<unsigned>(R)), static_cast<unsigned>(th)>>>(base, row_bytes, keys, KH, sink); }));
    cudaFree(sink);
}

}  // namespace

int main(int argc, char** argv) {
    int rows = 16, reps = 3;
    int64_t ctx = 83000, cap = 86016;
    bool do_check = true, do_bench = true, do_short = false, do_probe = false;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error("missing value of " + k);
            return argv[++i];
        };
        if (k == "--rows") rows = std::atoi(val());
        else if (k == "--ctx") ctx = std::atoll(val());
        else if (k == "--cap") cap = std::atoll(val());
        else if (k == "--reps") reps = std::atoi(val());
        else if (k == "--no-check") do_check = false;
        else if (k == "--no-bench") do_bench = false;
        else if (k == "--short") do_short = true;
        else if (k == "--probe") do_probe = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", k.c_str());
            return 2;
        }
    }
    try {
        if (rows < 1 || rows > 64 || ctx < 1 || ctx > cap || reps < 1) throw std::runtime_error("bad number");
        if (do_check) {
            {
                Case c = make_case(5, 9000);
                check_one(c, {0, 1, 127, 128, 4500}, "small");
                check_one(c, {129, 255, 256, 8191, 8192}, "edges");
                check_one(c, {8999, 4095, 4096, 4097, 300}, "cap");
                c.free_all();
            }
            {
                Case c = make_case(2, 86016);
                check_one(c, {82999, 20000}, "long");
                c.free_all();
            }
            {
                Case c = make_case(16, 3000);
                std::vector<int64_t> pos;
                for (int t = 0; t < 16; ++t) pos.push_back(2999 - 177 * t);
                check_one(c, pos, "rows16");
                c.free_all();
            }
            std::printf("check: %d of %d comparisons differ: %s\n", g_bad, g_checks, g_bad ? "FAIL" : "PASS");
        }
        if (do_probe) {
            Case c = make_case(rows, cap);
            probes(c, ctx, reps);
            c.free_all();
        }
        if (do_bench) {
            Case c = make_case(rows, cap);
            bench(c, ctx, reps, true);
            if (do_short) {
                bench(c, 650, 20, false);
                bench(c, 4096, 10, false);
                bench(c, 19000, reps, false);
            }
            c.free_all();
            if (rows > 4) {
                for (int r : {8, 4, 1}) {
                    Case cr = make_case(r, cap);
                    bench(cr, ctx, reps, false);
                    cr.free_all();
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    return g_bad ? 1 : 0;
}
