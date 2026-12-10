// Attention of a decode round at long context (node D3): launch code. Include in a CUDA translation unit
// after kernels/decode_round.cuh. Switches, plan and counters: src/engine/round_attn_long.hpp.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "engine/round_attn_long.hpp"
#include "kernels/decode_attn_long.cuh"

namespace mx {

// The two launches for a plan. HG = mxd::kDecGroup.
inline void attn_long_logits(const mxk::AttnArgs& a, int T, const int64_t* d_pos, const int64_t* d_off, float* segmax, int ns, int aos) {
    constexpr int HG = mxd::kDecGroup;
    mxl::k_long_logits<HG><<<dim3(static_cast<unsigned>(a.KH * ns), static_cast<unsigned>(T)), static_cast<unsigned>(mxl::long_logits_threads(HG))>>>(a, d_pos, d_off, segmax, ns, aos);
}
inline void attn_long_values(const mxk::AttnArgs& a, int T, const int64_t* d_pos, const int64_t* d_off, const float* segmax, int ns, int aos, int ds) {
    constexpr int HG = mxd::kDecGroup;
    const dim3 grid(static_cast<unsigned>(a.KH * ds), static_cast<unsigned>(T));
    const unsigned th = static_cast<unsigned>(mxl::long_values_threads(HG, ds));
    if (ds == 1) mxl::k_long_values<HG, 1><<<grid, th>>>(a, d_pos, d_off, segmax, ns, aos);
    else if (ds == 2) mxl::k_long_values<HG, 2><<<grid, th>>>(a, d_pos, d_off, segmax, ns, aos);
    else mxl::k_long_values<HG, 4><<<grid, th>>>(a, d_pos, d_off, segmax, ns, aos);
}

struct RoundAttnLong {
    AttnLongSwitches sw;
    AttnLongCounters cnt;
    float* segmax = nullptr;   // [kAttnLongMaxRows * kAttnLongMaxHeads * kAttnLongMaxNs]; allocated one time (a launch graph keeps the address)

    RoundAttnLong() : sw(read_attn_long_switches([](const char* n) { return static_cast<const char*>(std::getenv(n)); })) {}
    explicit RoundAttnLong(const AttnLongSwitches& s) : sw(s) {}
    RoundAttnLong(const RoundAttnLong&) = delete;
    RoundAttnLong& operator=(const RoundAttnLong&) = delete;
    ~RoundAttnLong() {
        if (segmax) cudaFree(segmax);
        if (sw.stats) std::fprintf(stderr, "%s\n", attn_long_counters_json(sw, cnt).c_str());
    }

    // The attention of a round of T rows in place of mxd::k_dec_attn_blk<3>. present_is_blk: the engine would
    // run k_dec_attn_blk for this call (its conditions hold). max_pos: the largest position of a row.
    // Returns the number of launches (2), or 0: the present kernel must run.
    // The grid depends on the row count only (a recorded launch graph of a row count stays valid when the
    // positions grow).
    int attn(const mxk::AttnArgs& a, int T, bool global, int64_t max_pos, const int64_t* d_pos, const int64_t* d_off, bool present_is_blk) {
        const int why = attn_long_decide(sw, present_is_blk, global, T, a.H, a.KH, max_pos);
        if (why != 0) {
            ++cnt.fallback[why - 1];
            return 0;
        }
        if (!segmax) {
            void* p = nullptr;
            const size_t bytes = static_cast<size_t>(kAttnLongMaxRows) * kAttnLongMaxHeads * kAttnLongMaxNs * sizeof(float);
            const cudaError_t e = cudaMalloc(&p, bytes);
            if (e != cudaSuccess) throw std::runtime_error(std::string("cudaMalloc stripe maxima: ") + cudaGetErrorString(e));
            segmax = static_cast<float*>(p);
        }
        const AttnLongPlan p = attn_long_plan(T, a.KH, sw);
        const int aos = sw.aos ? 1 : 0;
        attn_long_logits(a, T, d_pos, d_off, segmax, p.ns, aos);
        attn_long_values(a, T, d_pos, d_off, segmax, p.ns, aos, p.ds);
        ++cnt.calls;
        cnt.launches += 2;
        return 2;
    }
};

}  // namespace mx
