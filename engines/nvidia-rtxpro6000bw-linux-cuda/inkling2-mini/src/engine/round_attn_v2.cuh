// Attention of a round with version 2 of the attention numerics (node D5): launch code. Include in a CUDA
// translation unit. Kernels: kernels/decode_attn_v2.cuh. Plan, conditions and counters: src/engine/round_attn_v2.hpp.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/round_attn_v2.hpp"
#include "kernels/decode_attn_v2.cuh"

namespace mx {

// The launches of one layer application. run_t0, run_len: [runs]. segmax: [round rows * H * g.ns1]; d_m, d_S:
// [round rows * H]. Returns the number of launches.
inline int attn_v2_launch(const mxk::AttnArgs& a, int runs, const int64_t* d_pos, const int64_t* d_off, const int32_t* run_t0, const int32_t* run_len,
                          float* segmax, float* d_m, float* d_S, const AttnV2Plan& g) {
    const unsigned kh = static_cast<unsigned>(a.KH), nr = static_cast<unsigned>(runs);
    mxv2::k_v2_logits<0><<<dim3(kh * g.ns1, nr), 32u * g.nw1>>>(a, d_pos, d_off, run_t0, run_len, segmax, g.ns1);
    mxv2::k_v2_max<<<dim3(kh, nr), 32>>>(a, d_pos, run_t0, run_len, segmax, g.ns1, d_m);
    mxv2::k_v2_bsum<<<dim3(kh * g.ns2, nr), static_cast<unsigned>(g.nt2)>>>(a, d_pos, run_t0, run_len, d_m, g.ns2);
    mxv2::k_v2_sum<<<dim3(kh, nr), 32>>>(a, d_pos, run_t0, run_len, d_m, d_S);
    if (g.ntw == -1) {
        mxv2::k_v2_values_st<1, 0><<<dim3(kh, nr), static_cast<unsigned>(mxv2::kV2StPfThreads)>>>(a, d_pos, d_off, run_t0, run_len, d_m, d_S);
        return 5;
    }
    mxv2::k_v2_prob<<<dim3(kh * g.ns3, nr), static_cast<unsigned>(g.nt3)>>>(a, d_pos, run_t0, run_len, d_m, d_S, g.ns3);
    if (g.ntw == 0) mxv2::k_v2_values_st<0, 0><<<dim3(kh, nr), static_cast<unsigned>(mxv2::kV2StThreads)>>>(a, d_pos, d_off, run_t0, run_len, d_m, d_S);
    else if (g.ntw == 2) mxv2::k_v2_values<2, 0><<<dim3(kh, nr), 256>>>(a, d_pos, d_off, run_t0, run_len);
    else if (g.ntw == 1) mxv2::k_v2_values<1, 0><<<dim3(kh, nr), 512>>>(a, d_pos, d_off, run_t0, run_len);
    else mxv2::k_v2_values<4, 0><<<dim3(kh, nr), 128>>>(a, d_pos, d_off, run_t0, run_len);
    return 6;
}

// The engine side: buffers, conditions and counters. A BatchEngine with attn_def 2 calls init() one time and
// attn() for each layer application of a decode round or a verify round. With attn_def 1 no function of this
// struct runs and it holds no device memory.
struct RoundAttnV2 {
    AttnV2Counters cnt;
    float *segmax = nullptr, *d_m = nullptr, *d_S = nullptr;   // allocated one time (a launch graph keeps the addresses)
    int32_t* d_plain = nullptr;                                // [2][kAttnV2MaxRuns]: the runs of a plain round (t0 = row, 1 row)
    bool long_ctx = false;                                     // plain rounds: a row is at or above the long-context position of the engine

    RoundAttnV2() = default;
    RoundAttnV2(const RoundAttnV2&) = delete;
    RoundAttnV2& operator=(const RoundAttnV2&) = delete;
    ~RoundAttnV2() {
        for (void* p : {static_cast<void*>(segmax), static_cast<void*>(d_m), static_cast<void*>(d_S), static_cast<void*>(d_plain)})
            if (p) cudaFree(p);
        const char* e = std::getenv("MX_FAST_STATS");
        if (cnt.calls > 0 && e && e[0] == '1' && e[1] == 0) std::fprintf(stderr, "%s\n", attn_v2_counters_json(cnt).c_str());
    }

    void init() {
        if (segmax) return;
        auto get = [](size_t bytes) {
            void* p = nullptr;
            const cudaError_t e = cudaMalloc(&p, bytes);
            if (e != cudaSuccess) throw std::runtime_error(std::string("cudaMalloc (attention definition 2, round buffers): ") + cudaGetErrorString(e));
            return p;
        };
        const size_t rh = static_cast<size_t>(kAttnV2MaxRows) * kAttnV2MaxHeads;
        segmax = static_cast<float*>(get(rh * kAttnV2MaxNs * sizeof(float)));
        d_m = static_cast<float*>(get(rh * sizeof(float)));
        d_S = static_cast<float*>(get(rh * sizeof(float)));
        d_plain = static_cast<int32_t*>(get(2 * static_cast<size_t>(kAttnV2MaxRuns) * sizeof(int32_t)));
        std::vector<int32_t> h(2 * static_cast<size_t>(kAttnV2MaxRuns));
        for (int i = 0; i < kAttnV2MaxRuns; ++i) {
            h[static_cast<size_t>(i)] = i;
            h[static_cast<size_t>(kAttnV2MaxRuns + i)] = 1;
        }
        if (cudaMemcpy(d_plain, h.data(), h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("attention definition 2: copy of the plain runs failed");
    }
    // Sets the context class of the plain rounds. True: it changed (the caller drops its recorded launch graphs).
    bool set_long(bool v) {
        const bool changed = v != long_ctx;
        long_ctx = v;
        return changed;
    }

    // The attention of one layer application of a round of `rows` rows. global: a global layer. is_long: see
    // attn_v2_plan. max_pos: the largest position of a row. d_off: the cache offsets of the rows for this layer kind.
    // run_t0, run_len: first round row and row count (1..8) of each of the `runs` runs (the rows of a run are
    // adjacent round rows of one stream at successive positions); nullptr: each row is a run (plain round, runs = rows).
    // Returns the number of launches. A round that the kernels can not run is an error.
    int attn(const mxk::AttnArgs& a, int rows, bool global, bool is_long, int64_t max_pos, const int64_t* d_pos, const int64_t* d_off,
             const int32_t* run_t0, const int32_t* run_len, int runs) {
        if (!segmax) throw std::runtime_error("attention definition 2: the round buffers are not allocated");
        const int64_t nb = attn_v2_max_blocks(global, a.window, max_pos);
        bool fits = true;
        for (int len = 1; len <= kAttnV2RunRows; ++len) fits = fits && mxv2::v2_fits(static_cast<int>(nb), len, a.maxkeys);
        const bool aligned = ((reinterpret_cast<uintptr_t>(a.scratch) | reinterpret_cast<uintptr_t>(a.kc) | reinterpret_cast<uintptr_t>(a.vc) |
                               reinterpret_cast<uintptr_t>(a.kcache) | reinterpret_cast<uintptr_t>(a.vcache)) & 15u) == 0;
        const int why = attn_v2_decide(runs, rows, a.H, a.KH, global, a.window, max_pos, a.cap, fits, aligned);
        if (why != kV2Ok) throw std::runtime_error(std::string("attention definition 2, round: ") + attn_v2_why_text(why));
        const AttnV2Plan p = attn_v2_plan(runs, is_long);
        const int nl = attn_v2_launch(a, runs, d_pos, d_off, run_t0 ? run_t0 : d_plain, run_len ? run_len : d_plain + kAttnV2MaxRuns, segmax, d_m, d_S, p);
        ++cnt.calls;
        cnt.launches += static_cast<uint64_t>(nl);
        cnt.long_calls += is_long ? 1 : 0;
        return nl;
    }
};

}  // namespace mx
