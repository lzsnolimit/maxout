// KMOE tests (perf/pw-kmoe): the kmoe kernels replace the FP32 MoE kernels of decode launches with 1..15 rows
// (moe_*_verify_kernel behind launch_moe_*_verify, and the 1-row decode kernels behind launch_moe_*_decode) and must
// give the same output bits. Each case runs the launcher with INK4060_KMOE off (reference) and on, and compares
// every output byte; the buffers are preset, so a stray write shows.
//
//   verify    NVFP4 and NF3, W13 + SwiGLU and W2, rows 1..15 and 16, 20, 32, production planner (launch_moe_plan),
//             few experts (items of up to 16 rows: two passes) and many experts (items of 1..3 rows), production
//             dimensions, N tails (partial blocks), K tails (lanes with different group counts, K below one lane
//             set), data classes normal / wide finite / wild (NaN codes, any activation bits)
//   items     items of exactly 1..16 rows written by hand, empty item slots, finite outputs, captured CUDA graph
//   decode    the 1-row launchers with the combine, same comparison
//   switch    each mask bit alone, master switch, run-time override, launch counter
//
//   ink4060_test_kmoe            all suites (CTest), about 200 MiB of device memory at the peak
//   ink4060_test_kmoe --bench    adds isolated timings, reference kernels against kmoe kernels (about 330 MiB)
#include "ink4060_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

namespace {

constexpr int kTopK = 8;
constexpr float kGateCap = 4.0f, kUpCap = 25.0f;
constexpr int kBitNvW13 = 1, kBitNvW2 = 2, kBitNf3W13 = 4, kBitNf3W2 = 8, kBitDecode = 16, kAll = 31;

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    uint32_t next_u32() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<uint32_t>(s >> 16);
    }
    float next_f32(float lo, float hi) { return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xffffffu) / 16777216.0f); }
};

template <typename T>
int upload(T** d, const std::vector<T>& h) {
    CUDA_CHECK(cudaMalloc(d, std::max<size_t>(1, h.size()) * sizeof(T)));
    if (!h.empty()) CUDA_CHECK(cudaMemcpy(*d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return 0;
}

template <typename T>
int put(T* d, const std::vector<T>& h) {
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return 0;
}

void rand_bytes(Rng& rng, void* p, size_t n) {
    auto* b = static_cast<uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) b[i] = static_cast<uint8_t>(rng.next_u32() >> 3);
}

// Data classes. kNormal: scale bytes with values in [0.5, 3.75], activations in [-0.5, 0.5]. kWide: every scale byte
// that is not a NaN code (both signs, zero, the subnormal range, large exponents) and finite activations with
// exponents 2^-24 .. 2^3, both signs and signed zeros; the outputs stay finite. kWild: all 256 scale bytes and any 16
// activation bits (infinities, NaN): most outputs are NaN, the test is that the NaN bits are equal too.
enum Data { kNormal = 0, kWide = 1, kWild = 2 };

void fill_scales(Rng& rng, std::vector<uint8_t>& v, Data cls) {
    for (auto& b : v) {
        if (cls == kNormal) { b = static_cast<uint8_t>(((6u + rng.next_u32() % 3u) << 3) | (rng.next_u32() & 7u)); continue; }
        b = static_cast<uint8_t>(rng.next_u32() >> 5);
        if (cls == kWide && (b & 0x7fu) == 0x7fu) b ^= 1u;
    }
}

std::vector<__nv_bfloat16> rand_act(Rng& rng, size_t n, Data cls) {
    std::vector<__nv_bfloat16> v(n);
    if (cls == kNormal) {
        for (auto& x : v) x = __float2bfloat16_rn(rng.next_f32(-0.5f, 0.5f));
    } else if (cls == kWide) {
        for (auto& x : v) {
            const uint32_t r = rng.next_u32();
            float f = (r & 15u) == 0u ? 0.0f : std::ldexp(1.0f + rng.next_f32(0.0f, 1.0f), static_cast<int>((r >> 8) % 28u) - 24);
            if (r & 16u) f = -f;
            x = __float2bfloat16_rn(f);
        }
    } else {
        rand_bytes(rng, v.data(), n * sizeof(__nv_bfloat16));
    }
    return v;
}

// One stage of one format: R output rows for each expert (W13: 2 M rows, gate and up; W2: N rows), K inputs.
struct Stage {
    bool nf3 = false, w13 = false;
    int E = 0, N = 0, K = 0;   // N = M for W13
    uint8_t *codes = nullptr, *scales = nullptr;
    uint32_t *lo2 = nullptr, *hi1 = nullptr;
    float *amax = nullptr, *den = nullptr, *outer = nullptr;

    int init(Rng& rng, bool is_nf3, bool is_w13, int experts, int n, int k, Data wild) {
        nf3 = is_nf3; w13 = is_w13; E = experts; N = n; K = k;
        const size_t rows = static_cast<size_t>(E) * (w13 ? 2 : 1) * N;
        if (!nf3) {
            std::vector<uint8_t> hc(rows * (K / 2)), hs(rows * (K / 16));
            rand_bytes(rng, hc.data(), hc.size());
            fill_scales(rng, hs, wild);
            if (upload(&codes, hc) || upload(&scales, hs)) return 1;
        } else {
            std::vector<uint32_t> hl(rows * (K / 16)), hh(rows * (K / 32));
            std::vector<uint8_t> hs(rows * (K / 32));
            rand_bytes(rng, hl.data(), hl.size() * 4);
            rand_bytes(rng, hh.data(), hh.size() * 4);
            fill_scales(rng, hs, wild);
            if (upload(&lo2, hl) || upload(&hi1, hh) || upload(&scales, hs)) return 1;
        }
        std::vector<float> ha(static_cast<size_t>(E)), ho(static_cast<size_t>(E)), hd(1, 16.0f);
        for (int i = 0; i < E; ++i) {
            ha[static_cast<size_t>(i)] = 0.5f + 0.013f * static_cast<float>(i);
            ho[static_cast<size_t>(i)] = 0.01f + 0.0003f * static_cast<float>(i);
        }
        if (upload(&amax, ha) || upload(&den, hd) || upload(&outer, ho)) return 1;
        return 0;
    }
    void free_all() {
        cudaFree(codes); cudaFree(scales); cudaFree(lo2); cudaFree(hi1); cudaFree(amax); cudaFree(den); cudaFree(outer);
        codes = scales = nullptr; lo2 = hi1 = nullptr; amax = den = outer = nullptr;
    }
    int bit() const { return nf3 ? (w13 ? kBitNf3W13 : kBitNf3W2) : (w13 ? kBitNvW13 : kBitNvW2); }
    // verify launcher (rows 1..15 through the plan)
    void verify(const __nv_bfloat16* in, const int32_t* items, const int32_t* icnt, const int32_t* members, __nv_bfloat16* out,
                int max_items, cudaStream_t stream) const {
        if (!nf3 && w13) launch_moe_nvfp4_w13_swiglu_verify(in, items, icnt, members, codes, scales, amax, den, out, max_items, kTopK, N, K, kGateCap, kUpCap, stream);
        else if (!nf3) launch_moe_nvfp4_w2_verify(in, items, icnt, members, codes, scales, amax, den, out, max_items, N, K, stream);
        else if (w13) launch_moe_nf3_w13_swiglu_verify(in, items, icnt, members, lo2, hi1, scales, outer, out, max_items, kTopK, N, K, kGateCap, kUpCap, stream);
        else launch_moe_nf3_w2_verify(in, items, icnt, members, lo2, hi1, scales, outer, out, max_items, N, K, stream);
    }
    // 1-row decode launcher; W2: scratch = out, combined = comb
    void decode(const __nv_bfloat16* in, const int32_t* pick, const float* wts, __nv_bfloat16* out, __nv_bfloat16* comb, cudaStream_t stream) const {
        if (!nf3 && w13) launch_moe_nvfp4_w13_swiglu_decode(in, pick, codes, scales, amax, den, out, kTopK, N, K, kGateCap, kUpCap, stream);
        else if (!nf3) launch_moe_nvfp4_w2_combine_decode(in, pick, wts, codes, scales, amax, den, out, comb, kTopK, N, K, stream);
        else if (w13) launch_moe_nf3_w13_swiglu_decode(in, pick, lo2, hi1, scales, outer, out, kTopK, N, K, kGateCap, kUpCap, stream);
        else launch_moe_nf3_w2_combine_decode(in, pick, wts, lo2, hi1, scales, outer, out, comb, kTopK, N, K, stream);
    }
};

// rows x 8 picks out of E experts, each row 8 different experts
std::vector<int32_t> make_picks(Rng& rng, int rows, int E) {
    std::vector<int32_t> pick(static_cast<size_t>(rows) * kTopK);
    std::vector<int> ids(static_cast<size_t>(E));
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < E; ++i) ids[static_cast<size_t>(i)] = i;
        for (int k = 0; k < kTopK; ++k) {
            const int j = k + static_cast<int>(rng.next_u32() % static_cast<uint32_t>(E - k));
            std::swap(ids[static_cast<size_t>(k)], ids[static_cast<size_t>(j)]);
            pick[static_cast<size_t>(r) * kTopK + k] = ids[static_cast<size_t>(k)];
        }
    }
    return pick;
}

struct Totals { int cases = 0, comparisons = 0; uint64_t launches = 0; };

// One stage configuration: rows 1..15 through the verify launcher and 1 row through the decode launcher.
int run_stage(Rng& rng, bool nf3, bool w13, int E, int N, int K, Data wild, cudaStream_t stream, Totals& tot) {
    constexpr int kMaxRows = 32;
    Stage st;
    if (st.init(rng, nf3, w13, E, N, K, wild)) return 1;
    const size_t pairs = static_cast<size_t>(kMaxRows) * kTopK;
    const size_t in_n = (w13 ? static_cast<size_t>(kMaxRows) : pairs) * K;   // W13: x [rows, K]; W2: act [pairs, K]
    const size_t out_n = pairs * N;
    int32_t *d_pick = nullptr, *d_items = nullptr, *d_members = nullptr, *d_icnt = nullptr;
    float* d_wts = nullptr;
    __nv_bfloat16 *d_in = nullptr, *d_out = nullptr, *d_comb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pick, pairs * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_items, 3 * (pairs + 64) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_members, pairs * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_icnt, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_in, in_n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, out_n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_comb, static_cast<size_t>(N) * sizeof(__nv_bfloat16)));
    if (put(d_in, rand_act(rng, in_n, wild))) return 1;
    std::vector<float> wts(pairs);
    for (auto& w : wts) w = rng.next_f32(0.0f, 0.25f);
    if (upload(&d_wts, wts)) return 1;

    std::vector<uint8_t> ref(out_n * 2), got(out_n * 2), cref(static_cast<size_t>(N) * 2), cgot(static_cast<size_t>(N) * 2);
    auto run = [&](int mask, int rows, bool decode, std::vector<uint8_t>& o, std::vector<uint8_t>& c) -> int {
        set_kmoe_override(mask);
        CUDA_CHECK(cudaMemset(d_out, 0x5a, out_n * 2));
        CUDA_CHECK(cudaMemset(d_comb, 0x5a, static_cast<size_t>(N) * 2));
        if (decode) st.decode(d_in, d_pick, d_wts, d_out, d_comb, stream);
        else st.verify(d_in, d_items, d_icnt, d_members, d_out, std::min(rows * kTopK, E + (rows * kTopK + 15) / 16), stream);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(o.data(), d_out, out_n * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c.data(), d_comb, static_cast<size_t>(N) * 2, cudaMemcpyDeviceToHost));
        return 0;
    };
    // 1..15 rows: the production shapes. 16, 20, 32 rows: the verify launchers get them with INK4060_MOE16=verify
    // (items of exactly 16 rows, several items for one expert).
    for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 32}) {
        if (put(d_pick, make_picks(rng, rows, E))) return 1;
        launch_moe_plan(d_pick, d_items, d_members, d_icnt, rows, kTopK, E, 16, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (run(0, rows, false, ref, cref)) return 1;
        const uint64_t c0 = kmoe_launches();
        if (run(st.bit(), rows, false, got, cgot)) return 1;
        CHECK(kmoe_launches() == c0 + 1);
        CHECK(ref == got);
        // the result must not be all preset bytes (the launch wrote the pairs)
        CHECK(std::count(got.begin(), got.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(rows) * kTopK * N * 2), static_cast<uint8_t>(0x5a)) <
              static_cast<ptrdiff_t>(static_cast<size_t>(rows) * kTopK * N));
        ++tot.comparisons;
        ++tot.launches;
    }
    // 1-row decode launchers (pick list, no plan)
    for (int rep = 0; rep < 2; ++rep) {
        if (put(d_pick, make_picks(rng, 1, E))) return 1;
        if (run(0, 1, true, ref, cref)) return 1;
        const uint64_t c0 = kmoe_launches();
        if (run(st.bit() | kBitDecode, 1, true, got, cgot)) return 1;
        CHECK(kmoe_launches() == c0 + 1);
        CHECK(ref == got);
        CHECK(cref == cgot);
        ++tot.comparisons;
        ++tot.launches;
        // the decode bit alone and the stage bit alone: reference kernels for a 1-row decode launch
        const uint64_t c1 = kmoe_launches();
        if (run(kBitDecode, 1, true, got, cgot)) return 1;
        CHECK(ref == got && cref == cgot);
        if (run(st.bit(), 1, true, got, cgot)) return 1;
        CHECK(ref == got && cref == cgot);
        CHECK(kmoe_launches() == c1);
    }
    set_kmoe_override(-1);
    ++tot.cases;
    cudaFree(d_pick); cudaFree(d_items); cudaFree(d_members); cudaFree(d_icnt); cudaFree(d_wts);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_comb);
    st.free_all();
    return 0;
}

int test_bits(cudaStream_t stream) {
    Rng rng;
    Totals tot;
    for (int f = 0; f < 2; ++f) {
        const bool nf3 = f == 1;
        // production dimensions: W13 M 1152, K 2304; W2 N 2304, K 1152. Few experts: items of up to 16 rows.
        if (run_stage(rng, nf3, true, 9, 1152, 2304, kNormal, stream, tot)) return 1;
        if (run_stage(rng, nf3, false, 9, 2304, 1152, kNormal, stream, tot)) return 1;
        // many experts: items of 1..3 rows; wide finite data
        if (run_stage(rng, nf3, true, 40, 1152, 2304, kWide, stream, tot)) return 1;
        if (run_stage(rng, nf3, false, 40, 2304, 1152, kWide, stream, tot)) return 1;
        // N tails (last block partial), K tails (lanes with different group counts): wide finite data, and wild data
        if (run_stage(rng, nf3, true, 11, 1146, 2272, kWide, stream, tot)) return 1;
        if (run_stage(rng, nf3, false, 11, 2290, 1120, kWide, stream, tot)) return 1;
        if (run_stage(rng, nf3, true, 10, 250, 2272, kWild, stream, tot)) return 1;
        if (run_stage(rng, nf3, false, 10, 330, 1120, kWild, stream, tot)) return 1;
        // K below one lane set (lanes without a group)
        if (run_stage(rng, nf3, true, 12, 40, 96, kWide, stream, tot)) return 1;
        if (run_stage(rng, nf3, false, 12, 70, 64, kWide, stream, tot)) return 1;
    }
    std::printf("[PASS] kmoe kernels bit-identical to the FP32 verify and decode kernels | NVFP4 + NF3, W13 + W2, rows 1..15, "
                "16, 20, 32 and the 1-row decode launchers, N and K tails, normal / wide finite / wild data: %d configurations, %d comparisons\n",
                tot.cases, tot.comparisons);
    return 0;
}

// Items of exactly c rows for c = 1..16, written by hand (not by the planner): each row count of the first pass
// (1..8) and each remainder of the second pass (cnt 9..16) runs. The grid has more item slots than items (blocks
// that return at once). Then the same launch in a captured CUDA graph: same bytes, one count at the capture.
int test_items(cudaStream_t stream) {
    Rng rng;
    const int E = 17, kItems = 16, kPairs = 136;   // 1 + 2 + ... + 16
    int comparisons = 0;
    for (int f = 0; f < 4; ++f) {
        const bool nf3 = (f & 1) != 0, w13 = (f & 2) != 0;
        const int N = w13 ? 1152 : 2304, K = w13 ? 2304 : 1152;
        Stage st;
        if (st.init(rng, nf3, w13, E, N, K, kWide)) return 1;
        std::vector<int32_t> items, members(static_cast<size_t>(kPairs));
        for (int i = 0; i < kPairs; ++i) members[static_cast<size_t>(i)] = i;
        for (int i = kPairs - 1; i > 0; --i) std::swap(members[static_cast<size_t>(i)], members[rng.next_u32() % static_cast<uint32_t>(i + 1)]);
        int first = 0;
        for (int c = 1; c <= kItems; ++c) {
            items.push_back(c % E);   // expert
            items.push_back(first);
            items.push_back(c);
            first += c;
        }
        items.resize(3 * (kItems + 8), 0);
        int32_t *d_items = nullptr, *d_members = nullptr, *d_icnt = nullptr;
        __nv_bfloat16 *d_in = nullptr, *d_out = nullptr;
        if (upload(&d_items, items) || upload(&d_members, members) || upload(&d_icnt, std::vector<int32_t>(1, kItems))) return 1;
        // W13: x [rows, K] with row = pair / top_k (17 rows); W2: act [pairs, K]
        const size_t in_n = static_cast<size_t>(w13 ? (kPairs + kTopK - 1) / kTopK : kPairs) * K, out_n = static_cast<size_t>(kPairs) * N;
        if (upload(&d_in, rand_act(rng, in_n, kWide))) return 1;
        CUDA_CHECK(cudaMalloc(&d_out, out_n * sizeof(__nv_bfloat16)));
        std::vector<uint8_t> ref(out_n * 2), got(out_n * 2);
        auto run = [&](int mask, std::vector<uint8_t>& o, bool graph) -> int {
            set_kmoe_override(mask);
            CUDA_CHECK(cudaMemset(d_out, 0x5a, out_n * 2));
            if (!graph) {
                st.verify(d_in, d_items, d_icnt, d_members, d_out, kItems + 5, stream);
            } else {
                cudaGraph_t g = nullptr;
                cudaGraphExec_t ge = nullptr;
                const uint64_t c0 = kmoe_launches();
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                st.verify(d_in, d_items, d_icnt, d_members, d_out, kItems + 5, stream);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
                CHECK(kmoe_launches() == c0 + 1);
                CUDA_CHECK(cudaGraphLaunch(ge, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemset(d_out, 0x5a, out_n * 2));
                CUDA_CHECK(cudaGraphLaunch(ge, stream));   // replay: same bytes, no count
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CHECK(kmoe_launches() == c0 + 1);
                CUDA_CHECK(cudaGraphExecDestroy(ge));
                CUDA_CHECK(cudaGraphDestroy(g));
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(o.data(), d_out, out_n * 2, cudaMemcpyDeviceToHost));
            return 0;
        };
        if (run(0, ref, false)) return 1;
        if (run(st.bit(), got, false)) return 1;
        CHECK(ref == got);
        // every pair was written with finite values (the wide class keeps the outputs finite)
        size_t preset = 0, nonfinite = 0;
        for (size_t i = 0; i < out_n; ++i) {
            const uint16_t v = static_cast<uint16_t>(got[2 * i] | (got[2 * i + 1] << 8));
            preset += v == 0x5a5au;
            nonfinite += (v & 0x7f80u) == 0x7f80u;
        }
        CHECK(preset < out_n / 1000 && nonfinite == 0);
        if (run(st.bit(), got, true)) return 1;
        CHECK(ref == got);
        comparisons += 2;
        set_kmoe_override(-1);
        cudaFree(d_items); cudaFree(d_members); cudaFree(d_icnt); cudaFree(d_in); cudaFree(d_out);
        st.free_all();
    }
    std::printf("[PASS] kmoe items of exactly 1..16 rows (each first-pass row count, each second-pass remainder), empty item slots, "
                "finite outputs, captured CUDA graph: %d comparisons\n", comparisons);
    return 0;
}

// Selection: each bit selects its kernel only; the master switch and mask 0 select the reference kernels.
int test_switch(cudaStream_t stream) {
    Rng rng;
    const int E = 10, rows = 5;
    Stage st[4];
    if (st[0].init(rng, false, true, E, 48, 128, kNormal) || st[1].init(rng, false, false, E, 64, 96, kNormal) ||
        st[2].init(rng, true, true, E, 48, 128, kNormal) || st[3].init(rng, true, false, E, 64, 96, kNormal)) return 1;
    const size_t pairs = static_cast<size_t>(rows) * kTopK;
    int32_t *d_pick = nullptr, *d_items = nullptr, *d_members = nullptr, *d_icnt = nullptr;
    __nv_bfloat16 *d_in = nullptr, *d_out = nullptr;
    if (upload(&d_pick, make_picks(rng, rows, E))) return 1;
    CUDA_CHECK(cudaMalloc(&d_items, 3 * (pairs + 16) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_members, pairs * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_icnt, sizeof(int32_t)));
    if (upload(&d_in, rand_act(rng, pairs * 128, kNormal))) return 1;
    CUDA_CHECK(cudaMalloc(&d_out, pairs * 64 * sizeof(__nv_bfloat16)));
    launch_moe_plan(d_pick, d_items, d_members, d_icnt, rows, kTopK, E, 16, stream);
    auto count = [&](int mask, int which) -> long long {
        set_kmoe_override(mask);
        const uint64_t c0 = kmoe_launches();
        st[which].verify(d_in, d_items, d_icnt, d_members, d_out, std::min(rows * kTopK, E), stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
        return static_cast<long long>(kmoe_launches() - c0);
    };
    for (int which = 0; which < 4; ++which) {
        for (int b = 0; b < 5; ++b) CHECK(count(1 << b, which) == ((1 << b) == st[which].bit() ? 1 : 0));
        CHECK(count(0, which) == 0);
        CHECK(count(kAll, which) == 1);
        set_reference_kernels_override(1);
        CHECK(count(kAll, which) == 0);
        set_reference_kernels_override(0);
        // guards of the launcher: no launch and no count
        set_kmoe_override(kAll);
        const uint64_t c0 = kmoe_launches();
        st[which].verify(d_in, d_items, d_icnt, d_members, d_out, 0, stream);
        CHECK(kmoe_launches() == c0);
    }
    // default selection (environment not set in CTest): all kernels
    if (!std::getenv("INK4060_KMOE")) CHECK(count(-1, 0) == 1);
    // 1-row decode launchers: direct mode needs the decode bit, the stage bit, a 16-byte aligned activation row and
    // K % 8 == 0; else the reference decode kernel runs (no count)
    float* d_wts = nullptr;
    __nv_bfloat16* d_comb = nullptr;
    if (upload(&d_wts, std::vector<float>(pairs, 0.125f))) return 1;
    CUDA_CHECK(cudaMalloc(&d_comb, 64 * sizeof(__nv_bfloat16)));
    auto dcount = [&](int mask, const Stage& s, const __nv_bfloat16* in) -> long long {
        set_kmoe_override(mask);
        const uint64_t c0 = kmoe_launches();
        s.decode(in, d_pick, d_wts, d_out, d_comb, stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
        return static_cast<long long>(kmoe_launches() - c0);
    };
    for (int which = 0; which < 4; ++which) {
        CHECK(dcount(kAll, st[which], d_in) == 1);
        CHECK(dcount(kAll, st[which], d_in + 1) == 0);
        CHECK(dcount(kAll & ~kBitDecode, st[which], d_in) == 0);
        CHECK(dcount(kAll & ~st[which].bit(), st[which], d_in) == 0);
        set_reference_kernels_override(1);
        CHECK(dcount(kAll, st[which], d_in) == 0);
        set_reference_kernels_override(0);
        if (st[which].nf3) {   // K % 8 != 0 (one group of 32 and 4 more inputs; NVFP4 rows need K % 16 == 0)
            Stage odd;
            if (odd.init(rng, true, st[which].w13, E, 32, 36, kNormal)) return 1;
            CHECK(dcount(kAll, odd, d_in) == 0);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            odd.free_all();
        }
    }
    set_kmoe_override(-1);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGetLastError());
    cudaFree(d_pick); cudaFree(d_items); cudaFree(d_members); cudaFree(d_icnt); cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_wts); cudaFree(d_comb);
    for (auto& s : st) s.free_all();
    std::printf("[PASS] kmoe selection: each mask bit, mask 0, master switch, launcher guards, decode guards, default | counter\n");
    return 0;
}

// Isolated timings (--bench): one visit (W13 + W2 through the production launchers, plan and combine not timed) at
// the expert unions of the pick dump d250 s37 for S streams x d rows, reference kernels against kmoe kernels in the
// same run, alternating. 48 experts for each format: no weight line of a launch is in the L2 cache at the next
// launch of the same stage (215 MiB NVFP4, 155 MiB NF3 for each pass over the experts).
// rows x 8 picks that use exactly `distinct` experts (8 <= distinct <= rows * 8): each expert one time in slot
// order, the other slots from the low expert ids (popular experts), each row 8 different experts.
std::vector<int32_t> make_union_picks(Rng& rng, int rows, int distinct) {
    std::vector<int32_t> pick(static_cast<size_t>(rows) * kTopK);
    for (int i = 0; i < rows * kTopK; ++i) {
        const int r0 = (i / kTopK) * kTopK;
        int e = i;
        while (e >= distinct || std::find(pick.begin() + r0, pick.begin() + i, e) != pick.begin() + i) {
            const float u = rng.next_f32(0.0f, 1.0f);
            e = std::min(distinct - 1, static_cast<int>(static_cast<float>(distinct) * u * u));
        }
        pick[static_cast<size_t>(i)] = e;
    }
    return pick;
}

int bench(cudaStream_t stream) {
    struct Pt { int streams, rows, u_nvfp4, u_nf3; };
    const Pt pts[] = {{1, 1, 8, 8}, {1, 4, 23, 21}, {1, 5, 25, 27}, {1, 8, 33, 36}, {2, 8, 37, 39}, {3, 12, 46, 48}};
    const int E = 48, M = 1152, C = 2304, kMaxRows = 12;
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int f = 0; f < 2; ++f) {
        const bool nf3 = f == 1;
        Rng rng;
        Stage s13, s2;
        if (s13.init(rng, nf3, true, E, M, C, kNormal) || s2.init(rng, nf3, false, E, C, M, kNormal)) return 1;
        const size_t pairs = static_cast<size_t>(kMaxRows) * kTopK;
        int32_t *d_pick = nullptr, *d_items = nullptr, *d_members = nullptr, *d_icnt = nullptr;
        __nv_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_w2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_pick, pairs * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_items, 3 * (pairs + 16) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_members, pairs * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_icnt, sizeof(int32_t)));
        if (upload(&d_x, rand_act(rng, static_cast<size_t>(kMaxRows) * C, kNormal))) return 1;
        CUDA_CHECK(cudaMalloc(&d_act, pairs * M * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_w2, pairs * C * sizeof(__nv_bfloat16)));
        const double mb = nf3 ? (2.0 * M * C + 1.0 * C * M) * 13.0 / 32.0 / 1e6 : (2.0 * M * C + 1.0 * C * M) * 9.0 / 16.0 / 1e6;
        for (const Pt& p : pts) {
            const int u = nf3 ? p.u_nf3 : p.u_nvfp4;
            if (put(d_pick, make_union_picks(rng, p.rows, u))) return 1;
            launch_moe_plan(d_pick, d_items, d_members, d_icnt, p.rows, kTopK, E, 16, stream);
            const int max_items = std::min(p.rows * kTopK, E);
            auto visit = [&] {
                // 1 row: the decode launcher for W13 (W2 of the decode launcher has its combine in it: verify form)
                if (p.rows == 1) s13.decode(d_x, d_pick, nullptr, d_act, nullptr, stream);
                else s13.verify(d_x, d_items, d_icnt, d_members, d_act, max_items, stream);
                s2.verify(d_act, d_items, d_icnt, d_members, d_w2, max_items, stream);
            };
            double t[2] = {0.0, 0.0};
            for (int rep = 0; rep < 4; ++rep) {
                for (int side = 0; side < 2; ++side) {
                    set_kmoe_override(side ? kAll : 0);
                    for (int i = 0; i < 4; ++i) visit();
                    CUDA_CHECK(cudaEventRecord(e0, stream));
                    for (int i = 0; i < 30; ++i) visit();
                    CUDA_CHECK(cudaEventRecord(e1, stream));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                    t[side] += static_cast<double>(ms) * 1000.0 / 30.0 / 4.0;
                }
            }
            std::printf("[BENCH] MoE %-5s streams=%d rows=%2d experts=%2d (%6.1f MB) | reference %7.1f us = %5.1f GB/s | kmoe %7.1f us = %5.1f "
                        "GB/s (%+5.1f %%)\n", nf3 ? "NF3" : "NVFP4", p.streams, p.rows, u, u * mb, t[0], u * mb / t[0] * 1e3, t[1],
                        u * mb / t[1] * 1e3, 100.0 * (t[1] / t[0] - 1.0));
        }
        set_kmoe_override(-1);
        cudaFree(d_pick); cudaFree(d_items); cudaFree(d_members); cudaFree(d_icnt); cudaFree(d_x); cudaFree(d_act); cudaFree(d_w2);
        s13.free_all();
        s2.free_all();
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 0, major = 0, minor = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    if (!(major == 8 && minor == 9)) {
        std::printf("[SKIP] kmoe kernels are selected on compute capability 8.9 only (device %d.%d)\n", major, minor);
        return 0;
    }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    // the test selects the kernels itself: INK4060_REFERENCE_KERNELS of the environment must not decide
    set_reference_kernels_override(0);
    if (test_switch(stream)) return 1;
    if (test_items(stream)) return 1;
    if (test_bits(stream)) return 1;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench" && bench(stream)) return 1;
    set_reference_kernels_override(-1);
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("ALL KMOE TESTS PASSED\n");
    return 0;
}
