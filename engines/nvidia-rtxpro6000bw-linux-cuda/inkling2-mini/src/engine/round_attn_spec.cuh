// Attention of a verify round at long context (node D4): launch code. Include in a CUDA translation unit
// after kernels/decode_round.cuh. Switches, plan and counters: src/engine/round_attn_spec.hpp.
#pragma once
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "engine/round_attn_spec.hpp"
#include "kernels/decode_attn_spec.cuh"

namespace mx {

// The two launches for a plan. HG = mxd::kDecGroup. run_t0, run_len: [runs].
// glob: the instance of the kernels for a global layer (GLOB = 1 of kernels/decode_attn_spec.cuh; a.window == 0).
template <int GLOB>
inline void attn_spec_logits_inst(const mxk::AttnArgs& a, int runs, const int64_t* d_pos, const int64_t* d_off, const int32_t* run_t0,
                                  const int32_t* run_len, float* segmax, int ns) {
    constexpr int HG = mxd::kDecGroup;
    mxsl::k_spec_long_logits<HG, 0, GLOB><<<dim3(static_cast<unsigned>(a.KH * ns), static_cast<unsigned>(runs)), static_cast<unsigned>(mxsl::kSpecThreads)>>>(
        a, d_pos, d_off, run_t0, run_len, segmax, ns);
}
template <int GLOB>
inline void attn_spec_values_inst(const mxk::AttnArgs& a, int runs, const int64_t* d_pos, const int64_t* d_off, const int32_t* run_t0,
                                  const int32_t* run_len, const float* segmax, int ns, int ds) {
    constexpr int HG = mxd::kDecGroup;
    const dim3 grid(static_cast<unsigned>(a.KH * ds), static_cast<unsigned>(runs));
    const unsigned th = static_cast<unsigned>(mxsl::kSpecThreads);
    if (ds == 1) mxsl::k_spec_long_values<HG, 1, 0, GLOB><<<grid, th>>>(a, d_pos, d_off, run_t0, run_len, segmax, ns);
    else if (ds == 2) mxsl::k_spec_long_values<HG, 2, 0, GLOB><<<grid, th>>>(a, d_pos, d_off, run_t0, run_len, segmax, ns);
    else mxsl::k_spec_long_values<HG, 4, 0, GLOB><<<grid, th>>>(a, d_pos, d_off, run_t0, run_len, segmax, ns);
}
inline void attn_spec_logits(const mxk::AttnArgs& a, int runs, const int64_t* d_pos, const int64_t* d_off, const int32_t* run_t0, const int32_t* run_len,
                             float* segmax, int ns, bool glob = false) {
    if (glob) attn_spec_logits_inst<1>(a, runs, d_pos, d_off, run_t0, run_len, segmax, ns);
    else attn_spec_logits_inst<0>(a, runs, d_pos, d_off, run_t0, run_len, segmax, ns);
}
inline void attn_spec_values(const mxk::AttnArgs& a, int runs, const int64_t* d_pos, const int64_t* d_off, const int32_t* run_t0, const int32_t* run_len,
                             const float* segmax, int ns, int ds, bool glob = false) {
    if (glob) attn_spec_values_inst<1>(a, runs, d_pos, d_off, run_t0, run_len, segmax, ns, ds);
    else attn_spec_values_inst<0>(a, runs, d_pos, d_off, run_t0, run_len, segmax, ns, ds);
}

struct RoundAttnSpec {
    AttnSpecSwitches sw;
    AttnSpecCounters cnt;
    float* segmax = nullptr;   // [runs * 8 rows * heads * stripes]; allocated one time (a launch graph keeps the address)
    // MX_ATTN_SPEC_GLOBAL=2 (measurement aid of node D7): calls for a global layer, and the start of the present group.
    uint64_t alt_calls = 0;
    std::chrono::steady_clock::time_point alt_t0{};

    RoundAttnSpec() : sw(read_attn_spec_switches([](const char* n) { return static_cast<const char*>(std::getenv(n)); })) { alloc_segmax(); }
    explicit RoundAttnSpec(const AttnSpecSwitches& s) : sw(s) { alloc_segmax(); }
    RoundAttnSpec(const RoundAttnSpec&) = delete;
    RoundAttnSpec& operator=(const RoundAttnSpec&) = delete;
    // The stripe-maximum buffer (fixed size, the largest plan) is allocated when the engine is set up (review
    // R4 F2): a cudaMalloc at the first call could fall into a launch-graph recording (cudaStreamBeginCapture
    // with cudaStreamCaptureModeThreadLocal refuses it and the round fails). Nothing is allocated when the
    // switch is off (MX_REF=1 or MX_ATTN_SPEC=0).
    void alloc_segmax() {
        if (segmax || !sw.on) return;
        void* p = nullptr;
        const size_t bytes = static_cast<size_t>(kAttnSpecMaxRuns) * kAttnSpecRunRows * kAttnSpecMaxHeads * kAttnSpecMaxNs * sizeof(float);
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) throw std::runtime_error(std::string("cudaMalloc stripe maxima: ") + cudaGetErrorString(e));
        segmax = static_cast<float*>(p);
    }
    ~RoundAttnSpec() {
        if (segmax) cudaFree(segmax);
        if (sw.stats) std::fprintf(stderr, "%s\n", attn_spec_counters_json(sw, cnt).c_str());
    }

    // The attention of a layer of a verify round in place of the present verify kernels.
    // global, is_long, present_ok: see attn_spec_decide. max_pos: the largest position of a row. d_off: the
    // cache offsets of the rows for this layer kind. run_t0, run_len: first round row and row count (1..8) of
    // each of the `runs` runs (the rows of a run are adjacent round rows of one stream).
    // Returns the number of launches (2), or 0: the present kernel must run.
    // The grid depends on the run count, the layer kind and is_long only (a recorded launch graph of a run count
    // stays valid when the positions grow; the engine drops its graphs when is_long changes). The instance of the
    // kernels depends on the layer kind only (attn_spec_global_inst).
    int attn(const mxk::AttnArgs& a, bool global, bool is_long, bool present_ok, int64_t max_pos, const int64_t* d_pos, const int64_t* d_off,
             const int32_t* run_t0, const int32_t* run_len, int runs) {
        const int why = attn_spec_decide(sw, global, is_long, present_ok, runs, a.H, a.KH, a.window, max_pos, a.cap, a.maxkeys);
        if (why != 0) {
            ++cnt.fallback[why - 1];
            return 0;
        }
        if (!segmax) alloc_segmax();   // only when sw.on was set after the construction (tests); never in the engine
        const AttnSpecPlan p = attn_spec_plan(runs, a.KH, global && is_long, sw);
        bool glob = attn_spec_global_inst(sw, global);
        if (sw.glob == 2 && global) {
            const uint64_t group = alt_calls / static_cast<uint64_t>(sw.alt);
            if (alt_calls % static_cast<uint64_t>(sw.alt) == 0) {
                const auto now = std::chrono::steady_clock::now();
                if (group > 0) cnt.alt_ms[(group - 1) & 1].push_back(std::chrono::duration<double, std::milli>(now - alt_t0).count());
                alt_t0 = now;
            }
            ++alt_calls;
            if ((group & 1) == 0) glob = false;
        }
        attn_spec_logits(a, runs, d_pos, d_off, run_t0, run_len, segmax, p.ns, glob);
        attn_spec_values(a, runs, d_pos, d_off, run_t0, run_len, segmax, p.ns, p.ds, glob);
        ++cnt.calls;
        if (glob) ++cnt.calls_global;
        cnt.launches += 2;
        return 2;
    }
    // The call of the first hook block (global layers at long context only): present_ok is false for the other layers.
    int attn(const mxk::AttnArgs& a, bool present_ok, int64_t max_pos, const int64_t* d_pos, const int64_t* d_off, const int32_t* run_t0,
             const int32_t* run_len, int runs) {
        return attn(a, true, true, present_ok, max_pos, d_pos, d_off, run_t0, run_len, runs);
    }
};

}  // namespace mx
