// Launch code of node Q1: the stacked dense GEMM for the attention projections of a prefill chunk.
// Include this file in a CUDA translation unit after kernels/ref_kernels.cuh. Rules: engine/attn_proj_stack.hpp.
// The engine (the hook in src/engine/ref_engine.cu, src/engine/attn_proj_stack_hooks.cuh) and the card test
// (tests/cpp/test_attn_proj_stack_card.cpp) use the same launch code.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "engine/attn_proj_stack.hpp"
#include "kernels/fast_gemm_stack.cuh"

namespace mx {

static_assert(kQ1MaxParts == mxf::kStackMaxParts, "attn_proj_stack: part count of the kernel");
// The template arguments of the launch are the dense variant "big2h" (launch_dense2, case 18).
using Q1Layout = mxf::Gemm2Layout<mxf::kFmtBf16, 2, 4, 4, 4, 32, 2, 2>;
static_assert(Q1Layout::MR == kQ1Rows && Q1Layout::NC == kQ1Cols && Q1Layout::bytes <= 48 * 1024, "attn_proj_stack: tile of the kernel");

// One launch of the stacked kernel for a plan that has no fallback reason. abl: 0 in the engine (4: the ablation
// variant of the card test with no tensor-core instruction; its output is not valid).
// Registers for each thread (compiler of the card, CUDA 13.0.88): 128 for the product kernel, as the dense
// variant big2h, so 2 CTAs of 256 threads run on one SM (65,536 registers).
inline void q1_launch(const mxf::StackArgs& a, const Q1Plan& p, int abl = 0) {
    const dim3 grid(static_cast<unsigned>(p.col_tiles), static_cast<unsigned>(p.row_tiles));
    if (abl == 4) mxf::k_gemm_stack<2, 4, 4, 4, 32, 2, 4><<<grid, Q1Layout::NT, Q1Layout::bytes>>>(a);
    else mxf::k_gemm_stack<2, 4, 4, 4, 32, 2, 0><<<grid, Q1Layout::NT, Q1Layout::bytes>>>(a);
}

// The host view of the parts of `a` (for mx::q1_plan).
inline void q1_host_parts(const mxf::StackArgs& a, Q1Part* hp) {
    for (int i = 0; i < a.parts && i < kQ1MaxParts; ++i) {
        const mxf::StackPart& s = a.part[i];
        hp[i] = Q1Part{reinterpret_cast<uintptr_t>(s.A), reinterpret_cast<uintptr_t>(s.W), reinterpret_cast<uintptr_t>(s.C), s.a_stride, s.c_stride, s.N};
    }
}

class AttnProjStack {
public:
    Q1Switches sw;
    Q1Counters cnt;

    AttnProjStack() : sw(read_q1_switches([](const char* n) { return static_cast<const char*>(std::getenv(n)); })) {}
    explicit AttnProjStack(const Q1Switches& s) : sw(s) {}
    AttnProjStack(const AttnProjStack&) = delete;
    AttnProjStack& operator=(const AttnProjStack&) = delete;
    ~AttnProjStack() {
        if (sw.stats) std::fprintf(stderr, "%s\n", q1_counters_json(sw, cnt, check_diffs()).c_str());
        if (d_save_) cudaFree(d_save_);
        if (d_diffs_) cudaFree(d_diffs_);
    }

    bool enabled() const { return q1_enabled(sw.on, sw.ref, q1_force()); }

    // All parts of `a` (a.parts, a.M, a.K and each part without tile0) in one launch. Returns 1, or 0 when the
    // present launches must run (the reason is counted). Sets the tile0 values of `a`.
    int run(mxf::StackArgs& a) {
        if (!enabled()) return fallback(kQ1FbSwitch);
        if (a.parts < 1 || a.parts > kQ1MaxParts) return fallback(kQ1FbShape);
        Q1Part hp[kQ1MaxParts];
        q1_host_parts(a, hp);
        const Q1Plan p = q1_plan(hp, a.parts, a.M, a.K, sw.min_rows);
        if (p.reason >= 0) return fallback(p.reason);
        for (int i = 0; i < a.parts; ++i) a.part[i].tile0 = p.tile0[i];
        q1_launch(a, p);
        cnt.calls++;
        cnt.launches++;
        cnt.parts += static_cast<uint64_t>(a.parts);
        cnt.ctas += static_cast<uint64_t>(p.col_tiles * p.row_tiles);
        return 1;
    }

    // Compare mode, step 1 (after run() returned 1): keeps a copy of the outputs of the stacked launch.
    void check_save(const mxf::StackArgs& a) {
        size_t need = 0;
        for (int i = 0; i < a.parts; ++i) need += static_cast<size_t>(a.M) * static_cast<size_t>(a.part[i].N);
        if (need > save_cap_) {
            if (d_save_) cudaFree(d_save_);
            d_save_ = nullptr;
            save_cap_ = 0;
            void* p = nullptr;
            if (cudaMalloc(&p, need * 2) != cudaSuccess) throw std::runtime_error("AttnProjStack: cudaMalloc of the compare buffer failed");
            d_save_ = static_cast<uint16_t*>(p);
            save_cap_ = need;
        }
        if (!d_diffs_) {
            void* p = nullptr;
            if (cudaMalloc(&p, sizeof(unsigned)) != cudaSuccess || cudaMemset(p, 0, sizeof(unsigned)) != cudaSuccess)
                throw std::runtime_error("AttnProjStack: cudaMalloc of the compare counter failed");
            d_diffs_ = static_cast<unsigned*>(p);
        }
        size_t off = 0;
        for (int i = 0; i < a.parts; ++i) {
            const mxf::StackPart& s = a.part[i];
            const size_t w = static_cast<size_t>(s.N) * 2;
            if (cudaMemcpy2DAsync(d_save_ + off, w, s.C, static_cast<size_t>(s.c_stride) * 2, w, static_cast<size_t>(a.M), cudaMemcpyDeviceToDevice, 0) !=
                cudaSuccess)
                throw std::runtime_error("AttnProjStack: copy to the compare buffer failed");
            off += static_cast<size_t>(a.M) * static_cast<size_t>(s.N);
        }
    }
    // Compare mode, step 2 (after the present launches wrote the same outputs): counts the values that are
    // different on the device. The outputs must be contiguous (c_stride == N); the hook of the engine has such
    // outputs. Returns the number of compare launches.
    int check_compare(const mxf::StackArgs& a) {
        size_t off = 0;
        int launches = 0;
        for (int i = 0; i < a.parts; ++i) {
            const mxf::StackPart& s = a.part[i];
            const int64_t n = static_cast<int64_t>(a.M) * s.N;
            if (s.c_stride != s.N) throw std::runtime_error("AttnProjStack: the compare mode needs contiguous outputs");
            mxf::k_stack_diff<<<static_cast<unsigned>((n + 256 * 64 - 1) / (256 * 64)), 256>>>(d_save_ + off, s.C, n, d_diffs_);
            off += static_cast<size_t>(n);
            cnt.check_runs++;
            ++launches;
        }
        return launches;
    }
    // Values that were different in all compare runs (one blocking copy from the device).
    uint64_t check_diffs() const {
        if (!d_diffs_) return 0;
        unsigned v = 0;
        if (cudaMemcpy(&v, d_diffs_, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) return ~0ull;
        return v;
    }

private:
    int fallback(int reason) {
        cnt.fallback[reason]++;
        return 0;
    }
    uint16_t* d_save_ = nullptr;
    size_t save_cap_ = 0;
    unsigned* d_diffs_ = nullptr;
};

}  // namespace mx
