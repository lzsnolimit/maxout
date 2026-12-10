// Launch code of the kernels of node D1 for a decode round: switches, conditions, counters.
// Include this file in a CUDA translation unit after kernels/ref_kernels.cuh.
// Each function returns the number of kernel launches that it made. 0: the kernel did not run and the caller
// must run the present path (the reason is counted).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "engine/round_fused.hpp"
#include "kernels/decode_fused.cuh"

namespace mx {

class RoundFused {
public:
    FusedSwitches sw;
    FusedCounters cnt;
    // Most columns of a GEMM that dense() takes (the unembedding stays on its own kernel).
    static constexpr int kMaxN = 16384;

    RoundFused() : sw(read_fused_switches([](const char* n) { return static_cast<const char*>(std::getenv(n)); })) {}
    explicit RoundFused(const FusedSwitches& s) : sw(s) {}
    RoundFused(const RoundFused&) = delete;
    RoundFused& operator=(const RoundFused&) = delete;
    ~RoundFused() {
        if (sw.stats) std::fprintf(stderr, "%s\n", fused_counters_json(sw, cnt).c_str());
        if (d_zero_) cudaFree(d_zero_);
    }

    // kFuMaxK BF16 zeros on the device (made at the first use): the operand of the tile lanes without a row or a column.
    const uint16_t* zeros() {
        if (!d_zero_) {
            void* p = nullptr;
            const size_t bytes = static_cast<size_t>(mxu::kFuMaxK) * 2 + 64;
            if (cudaMalloc(&p, bytes) != cudaSuccess || cudaMemset(p, 0, bytes) != cudaSuccess) throw std::runtime_error("RoundFused: no device memory for the zero operand");
            d_zero_ = static_cast<uint16_t*>(p);
        }
        return d_zero_;
    }

    // Adds one GEMM to the job list of a launch. False: the list is full or the shape is not possible.
    static bool add_job(mxu::FuGemmArgs& q, int* tiles, const uint16_t* A, int64_t a_stride, const uint16_t* W, int N, int K, void* C, int64_t c_stride,
                        bool out_bf16) {
        if (q.jobs >= mxu::kFuMaxJobs || !mxu::fu_gemm_ok(q.M, N, K)) return false;
        const mxu::FuTile ts = mxu::fu_tile_shape(q.M, N, K);
        mxu::FuGemmJob& b = q.job[q.jobs++];
        b = mxu::FuGemmJob{A, W, C, a_stride, c_stride, N, K, out_bf16 ? 1 : 0, ts.rows, ts.cols, *tiles, mxu::fu_div_up(N, ts.cols)};
        *tiles += mxu::fu_gemm_tiles(q.M, N, ts.rows, ts.cols);
        return true;
    }
    static bool aligned4(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 3u) == 0; }

    // One dense BF16 GEMM of a round in place of the fast dense kernel. p: the arguments of the reference call. 1 launch.
    int dense(const mxk::GemmArgs& p) {
        const int k = kFuDense;
        if (!sw.on[k]) return fallback(k, kFfSwitch);
        if (p.rowidx || p.use_scale || p.N > kMaxN || !mxu::fu_gemm_ok(p.M, p.N, p.K)) return fallback(k, kFfShape);
        if (!aligned4(p.A) || !aligned4(p.W) || (p.a_stride & 1) != 0) return fallback(k, kFfAlign);
        mxu::FuGemmArgs q{};
        q.zero = zeros();
        q.M = p.M;
        int tiles = 0;
        add_job(q, &tiles, p.A, p.a_stride, p.W, p.N, p.K, p.C, p.c_stride, p.out_bf16 != 0);
        mxu::k_fu_mgemm<<<static_cast<unsigned>(tiles), 32>>>(q);
        return ran(k);
    }

    // The job list q (made with add_job; `tiles` tiles) in one launch, for the kernel switch k (kFuCtrl3).
    int mgemm(int k, mxu::FuGemmArgs& q, int tiles) {
        if (!sw.on[k]) return fallback(k, kFfSwitch);
        if (q.jobs < 1 || tiles < 1 || q.M < 1 || q.M > 16) return fallback(k, kFfShape);
        for (int j = 0; j < q.jobs; ++j)
            if (!aligned4(q.job[j].A) || !aligned4(q.job[j].W) || (q.job[j].a_stride & 1) != 0) return fallback(k, kFfAlign);
        q.zero = zeros();
        mxu::k_fu_mgemm<<<static_cast<unsigned>(tiles), 32>>>(q);
        return ran(k);
    }

    // Top-8 experts and their weights for T rows in place of mxk::k_route. 1 launch.
    int route(const float* logits, const float* bias, int32_t* ids, float* gamma, int T, int E, float route_scale) {
        const int k = kFuRoute;
        if (!sw.on[k]) return fallback(k, kFfSwitch);
        if (T < 1 || E < 8 || E > mxu::kFuRouteThreads) return fallback(k, kFfShape);
        mxu::k_fu_route<<<static_cast<unsigned>(T), mxu::kFuRouteThreads>>>(logits, bias, ids, gamma, E, route_scale);
        return ran(k);
    }

    // Block mix: idea 4 of docs/idea-log-D1.md was slower than the present kernel and its kernel is removed.
    // This function stays only until the hook block that calls it is removed from src/engine/ref_engine.cu
    // (hook request of node D1); it runs nothing, so the present kernel runs.
    int mix(const mxk::MixArgs&, int, int) { return 0; }

    // q clip, r clip and relative logits of T rows in place of the 3 launches of FastNodes::qr. 1 launch.
    int qr(const uint16_t* q, const uint16_t* q_scale, const uint16_t* r, const uint16_t* r_scale, const float* tau, uint16_t* qc, uint16_t* rc,
           const uint16_t* proj, uint16_t* rel, int T, int H, int HD, int DR, int E, float q_clip, float r_clip, float eps) {
        const int k = kFuQr;
        if (!sw.on[k]) return fallback(k, kFfSwitch);
        if (!mxu::fu_qr_ok(T, H, HD, DR, E)) return fallback(k, kFfShape);
        const mxu::FuQrArgs a{q, q_scale, r, r_scale, tau, qc, rc, proj, rel, H, HD, DR, E, q_clip, r_clip, eps};
        mxu::k_fu_qr<<<static_cast<unsigned>(T * H), mxu::kFuQrThreads>>>(a);
        return ran(k);
    }

private:
    int fallback(int k, int why) {
        cnt.fallback[k][why]++;
        return 0;
    }
    int ran(int k) {
        cnt.calls[k]++;
        cnt.launches[k]++;
        return 1;
    }
    uint16_t* d_zero_ = nullptr;
};

}  // namespace mx
