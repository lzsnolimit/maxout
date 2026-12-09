// Launch code of the fast kernels (stage 1 of the product path): switches, conditions, counters.
// Include this file in a CUDA translation unit after kernels/ref_kernels.cuh. The engine (ref_engine.cu) and
// the kernel benchmark (tools/mx_bench_kernels.cpp) use the same launch code.
// Each function returns the number of kernel launches that it made. 0: the fast path did not run and the
// caller must use the reference kernels (the reason is counted).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/expert_plan.hpp"
#include "engine/fast_plan.hpp"
#include "kernels/fast_gemm_v2.cuh"
#include "kernels/fast_kernels.cuh"
#include "kernels/ref_kernels.cuh"

namespace mx {

// The template arguments below are the shapes kFastWide and kFastSquare.
static_assert(kFastWide.rows == 16 * 1 * 1 && kFastWide.cols == 8 * 4 * 8 && kFastWide.kc == 32, "wide shape");
static_assert(kFastSquare.rows == 16 * 2 * 2 && kFastSquare.cols == 8 * 2 * 4 && kFastSquare.kc == 64, "square shape");

// abl: 0 in the engine. With MX_BENCH_ABL (kernel benchmark only) other values start an ablation variant of
// the kernel (kernels/fast_kernels.cuh, kernels/fast_gemm_v2.cuh: template argument ABL); the square shape of
// version 1 and the big shape of version 2 have these variants.
template <int FMT, int ABL>
inline void launch_fast_gemm_abl(int shape_id, dim3 grid, const mxf::FastGemmArgs& p, const GemmTile* tiles) {
    if (shape_id == kShapeWide) mxf::k_fast_gemm<FMT, 1, 8, 1, 4, 32><<<grid, 32 * kFastWarps>>>(p, tiles);
    else mxf::k_fast_gemm<FMT, 2, 4, 2, 2, 64, ABL><<<grid, 32 * kFastWarps>>>(p, tiles);
}
template <int FMT>
inline void launch_fast_gemm(int shape_id, dim3 grid, const mxf::FastGemmArgs& p, const GemmTile* tiles, int abl = 0) {
#ifdef MX_BENCH_ABL
    switch (abl) {
        case 1: return launch_fast_gemm_abl<FMT, 1>(shape_id, grid, p, tiles);
        case 2: return launch_fast_gemm_abl<FMT, 2>(shape_id, grid, p, tiles);
        case 4: return launch_fast_gemm_abl<FMT, 4>(shape_id, grid, p, tiles);
        case 6: return launch_fast_gemm_abl<FMT, 6>(shape_id, grid, p, tiles);
        case 8: return launch_fast_gemm_abl<FMT, 8>(shape_id, grid, p, tiles);
        default: break;
    }
#else
    (void)abl;
#endif
    launch_fast_gemm_abl<FMT, 0>(shape_id, grid, p, tiles);
}

// Version 2 (kernels/fast_gemm_v2.cuh). One launch of one set of template arguments. Returns false when the
// device does not permit the shared memory of the variant or K is not a multiple of the K step of the variant
// (nothing is launched).
template <int FMT, int WR, int WC, int RT, int CT, int KC, int ST, int OPT, int ABL = 0>
inline bool launch_k2(dim3 grid, const mxf::Gemm2Args& a, const GemmTile* tiles) {
    using L = mxf::Gemm2Layout<FMT, WR, WC, RT, CT, KC, ST, mxf::gemm2_raw_stages(ST, OPT)>;
    static int state = 0;   // per set of template arguments: 0 = not set, 1 = ready, 2 = not possible
    if (a.g.K % KC != 0) return false;
    if (state == 0) {
        state = 1;
        if (L::bytes > 48 * 1024 &&
            cudaFuncSetAttribute(mxf::k_gemm2<FMT, WR, WC, RT, CT, KC, ST, OPT, ABL>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            state = 2;
        }
    }
    if (state != 1) return false;
    mxf::k_gemm2<FMT, WR, WC, RT, CT, KC, ST, OPT, ABL><<<grid, L::NT, L::bytes>>>(a, tiles);
    return true;
}
// abl: 0 in the engine. With MX_BENCH_ABL (kernel benchmark only) the listed values start an ablation variant.
#ifdef MX_BENCH_ABL
#define MX_K2(...)                                                                       \
    (abl == 2 ? launch_k2<__VA_ARGS__, 2>(grid, a, tiles) : abl == 4 ? launch_k2<__VA_ARGS__, 4>(grid, a, tiles) \
     : abl == 8 ? launch_k2<__VA_ARGS__, 8>(grid, a, tiles) : abl == 16 ? launch_k2<__VA_ARGS__, 16>(grid, a, tiles) \
     : abl == 18 ? launch_k2<__VA_ARGS__, 18>(grid, a, tiles) : abl == 22 ? launch_k2<__VA_ARGS__, 22>(grid, a, tiles) \
     : abl == 1 ? launch_k2<__VA_ARGS__, 1>(grid, a, tiles) : launch_k2<__VA_ARGS__, 0>(grid, a, tiles))
#else
#define MX_K2(...) launch_k2<__VA_ARGS__, 0>(grid, a, tiles)
#endif
// True when the variant has ablation builds (the others ignore abl).
inline constexpr bool dense2_has_abl(int v) { return v == 1 || v == 2 || v == 5 || v == 8 || v == 18 || v == 20 || v == 21 || v == 28 || v == 30; }
inline constexpr bool expert2_has_abl(int v) { return v == 1 || v == 3 || v == 13 || v == 16 || v == 18 || v == 20; }
// Dense variant v of kDense2. Template arguments: FMT, WR, WC, RT, CT, KC, ST, OPT.
inline bool launch_dense2(int v, dim3 grid, const mxf::Gemm2Args& a, int abl = 0) {
    constexpr int F = mxf::kFmtBf16;
    const GemmTile* tiles = nullptr;
    (void)abl;
    switch (v) {
        case 0: return launch_k2<F, 1, 8, 1, 2, 32, 4, 0>(grid, a, tiles);
        case 1: return MX_K2(F, 2, 4, 2, 2, 32, 4, 0);
        case 2: return MX_K2(F, 2, 4, 4, 4, 32, 2, 0);
        case 3: return launch_k2<F, 2, 4, 4, 4, 32, 2, 1>(grid, a, tiles);
        case 4: return launch_k2<F, 2, 4, 4, 4, 32, 3, 1>(grid, a, tiles);
        case 5: return MX_K2(F, 2, 4, 4, 4, 32, 4, 1);
        case 6: return launch_k2<F, 2, 4, 2, 2, 32, 8, 1>(grid, a, tiles);
        case 7: return launch_k2<F, 2, 4, 2, 2, 32, 16, 1>(grid, a, tiles);
        case 8: return MX_K2(F, 1, 1, 1, 2, 32, 16, 1);
        case 9: return launch_k2<F, 1, 1, 1, 2, 32, 32, 1>(grid, a, tiles);
        case 10: return launch_k2<F, 1, 8, 1, 2, 32, 12, 1>(grid, a, tiles);
        case 11: return launch_k2<F, 2, 4, 4, 2, 32, 4, 1>(grid, a, tiles);
        case 12: return launch_k2<F, 4, 4, 2, 4, 32, 3, 1>(grid, a, tiles);
        case 13: return launch_k2<F, 4, 4, 4, 2, 32, 3, 1>(grid, a, tiles);
        case 14: return launch_k2<F, 2, 4, 1, 2, 32, 8, 1>(grid, a, tiles);
        case 15: return launch_k2<F, 2, 4, 2, 2, 64, 4, 1>(grid, a, tiles);
        case 16: return launch_k2<F, 2, 4, 4, 8, 32, 3, 1>(grid, a, tiles);
        case 17: return launch_k2<F, 2, 4, 4, 8, 32, 2, 1>(grid, a, tiles);
        case 18: return MX_K2(F, 2, 4, 4, 4, 32, 2, 5);
        case 19: return launch_k2<F, 2, 4, 2, 2, 32, 4, 5>(grid, a, tiles);
        case 20: return MX_K2(F, 2, 4, 2, 2, 32, 2, 5);
        case 21: return MX_K2(F, 1, 8, 1, 2, 32, 4, 5);
        case 22: return launch_k2<F, 1, 1, 1, 2, 32, 16, 5>(grid, a, tiles);
        case 23: return launch_k2<F, 2, 4, 2, 2, 64, 2, 5>(grid, a, tiles);
        case 24: return launch_k2<F, 1, 8, 1, 2, 64, 2, 5>(grid, a, tiles);
        case 25: return launch_k2<F, 2, 4, 4, 8, 32, 2, 5>(grid, a, tiles);
        case 26: return launch_k2<F, 2, 4, 1, 2, 32, 4, 5>(grid, a, tiles);
        case 27: return launch_k2<F, 1, 2, 1, 2, 32, 8, 5>(grid, a, tiles);
        case 28: return MX_K2(F, 2, 4, 4, 4, 32, 1, 13);
        case 29: return launch_k2<F, 2, 4, 4, 2, 32, 1, 13>(grid, a, tiles);
        case 30: return MX_K2(F, 2, 4, 2, 2, 32, 1, 13);
        case 31: return launch_k2<F, 2, 4, 2, 2, 64, 1, 13>(grid, a, tiles);
        case 32: return launch_k2<F, 2, 4, 4, 4, 64, 1, 13>(grid, a, tiles);
        case 33: return launch_k2<F, 2, 4, 1, 2, 32, 1, 13>(grid, a, tiles);
        default: return false;
    }
}
static_assert(kDense2Count == 34 && kExpert2Count == 25, "launch_dense2 and launch_expert2 list each variant");
// Expert variant v of kExpert2.
template <int F>
inline bool launch_expert2(int v, dim3 grid, const mxf::Gemm2Args& a, const GemmTile* tiles, int abl = 0) {
    (void)abl;
    switch (v) {
        case 0: return launch_k2<F, 2, 4, 4, 4, 32, 2, 0>(grid, a, tiles);
        case 1: return MX_K2(F, 2, 4, 4, 4, 32, 2, 2);
        case 2: return launch_k2<F, 2, 4, 4, 4, 32, 2, 3>(grid, a, tiles);
        case 3: return MX_K2(F, 2, 4, 4, 4, 32, 4, 3);
        case 4: return launch_k2<F, 2, 4, 4, 2, 32, 4, 3>(grid, a, tiles);
        case 5: return launch_k2<F, 4, 4, 4, 2, 32, 3, 3>(grid, a, tiles);
        case 6: return launch_k2<F, 2, 4, 2, 2, 32, 4, 3>(grid, a, tiles);
        case 7: return launch_k2<F, 2, 4, 4, 4, 64, 3, 3>(grid, a, tiles);
        case 8: return launch_k2<F, 2, 4, 4, 4, 32, 2, 3 | (6 << 4)>(grid, a, tiles);
        case 9: return launch_k2<F, 2, 4, 4, 2, 32, 2, 3 | (8 << 4)>(grid, a, tiles);
        case 10: return launch_k2<F, 2, 4, 2, 2, 32, 2, 3 | (8 << 4)>(grid, a, tiles);
        case 11: return launch_k2<F, 2, 4, 4, 8, 32, 2, 3 | (4 << 4)>(grid, a, tiles);
        case 12: return launch_k2<F, 2, 4, 4, 4, 32, 2, 3 | (4 << 4)>(grid, a, tiles);
        case 13: return MX_K2(F, 2, 4, 4, 4, 32, 2, 7);
        case 14: return launch_k2<F, 2, 4, 4, 2, 32, 2, 7 | (8 << 4)>(grid, a, tiles);
        case 15: return launch_k2<F, 2, 4, 4, 4, 64, 2, 7>(grid, a, tiles);
        case 16: return MX_K2(F, 2, 4, 2, 2, 32, 2, 7 | (4 << 4));
        case 17: return launch_k2<F, 2, 4, 4, 4, 32, 2, 7 | (4 << 4)>(grid, a, tiles);
        case 18: return MX_K2(F, 2, 4, 4, 4, 32, 1, 15);
        case 19: return launch_k2<F, 2, 4, 4, 2, 32, 1, 15>(grid, a, tiles);
        case 20: return MX_K2(F, 2, 4, 2, 2, 32, 1, 15);
        case 21: return launch_k2<F, 2, 4, 4, 4, 64, 1, 15>(grid, a, tiles);
        case 22: return launch_k2<F, 2, 4, 2, 2, 128, 1, 15>(grid, a, tiles);
        case 23: return launch_k2<F, 2, 4, 4, 4, 128, 1, 15>(grid, a, tiles);
        case 24: return launch_k2<F, 2, 4, 2, 2, 64, 2, 7 | (4 << 4)>(grid, a, tiles);
        default: return false;
    }
}
#undef MX_K2

class FastPath {
public:
    FastSwitches sw;
    FastCounters cnt;
    // For the kernel benchmark only: ablation variant (0 = the product kernel), and a fixed variant of version 2
    // (index of kDense2 or kExpert2; -1 = the rule of the engine).
    int abl = 0;
    int force_dense2 = -1;
    int force_expert2 = -1;

    FastPath() : sw(read_fast_switches([](const char* n) { return static_cast<const char*>(std::getenv(n)); })) {}
    explicit FastPath(const FastSwitches& s) : sw(s) {}
    FastPath(const FastPath&) = delete;
    FastPath& operator=(const FastPath&) = delete;
    ~FastPath() {
        if (sw.stats) std::fprintf(stderr, "%s\n", fast_counters_json(sw, cnt).c_str());
        for (auto& d : d_tiles_)
            if (d) cudaFree(d);
        if (d_tiles2_) cudaFree(d_tiles2_);
        if (d_dec_nv_) cudaFree(d_dec_nv_);
        if (d_dec_m8_) cudaFree(d_dec_m8_);
        if (d_dec_nv4_) cudaFree(d_dec_nv4_);
    }

    // Device buffers for the tile lists of a grouped GEMM with up to max_rows sorted rows of `experts` experts.
    void init(int64_t max_rows, int experts) {
        cap_[kShapeWide] = max_wide_tiles(max_rows, experts);
        cap_[kShapeSquare] = max_square_tiles(max_rows);
        for (int s = 0; s < kShapeCount; ++s) {
            if (d_tiles_[s]) cudaFree(d_tiles_[s]);
            d_tiles_[s] = nullptr;
            void* ptr = nullptr;
            const size_t bytes = static_cast<size_t>(cap_[s] > 0 ? cap_[s] : 1) * sizeof(GemmTile);
            if (cudaMalloc(&ptr, bytes) != cudaSuccess) throw std::runtime_error("FastPath: cudaMalloc of the tile list failed");
            d_tiles_[s] = static_cast<GemmTile*>(ptr);
        }
        cap2_ = max_row_tiles(max_rows, experts, kExpert2MinTileRows);
        if (d_tiles2_) cudaFree(d_tiles2_);
        d_tiles2_ = nullptr;
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, static_cast<size_t>(cap2_ > 0 ? cap2_ : 1) * sizeof(GemmTile)) != cudaSuccess)
            throw std::runtime_error("FastPath: cudaMalloc of the tile list failed");
        d_tiles2_ = static_cast<GemmTile*>(ptr);
        make_dec_tables();
    }

    // The decode tables of the version 2 kernel (392 KiB of device memory), made one time on the device.
    void make_dec_tables() {
        if (d_dec_nv_) return;
        void* a = nullptr;
        void* b = nullptr;
        void* c = nullptr;
        if (cudaMalloc(&a, mxf::kDecTableEntries * sizeof(uint32_t)) != cudaSuccess || cudaMalloc(&b, mxf::kDecTableEntries * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&c, mxf::kDecNibbleEntries * sizeof(uint16_t)) != cudaSuccess)
            throw std::runtime_error("FastPath: cudaMalloc of the decode tables failed");
        d_dec_nv_ = static_cast<uint32_t*>(a);
        d_dec_m8_ = static_cast<uint16_t*>(b);
        d_dec_nv4_ = static_cast<uint16_t*>(c);
        mxf::k_make_dec_tables<<<mxf::kDecTableEntries / 256, 256>>>(d_dec_nv_, d_dec_m8_, d_dec_nv4_);
    }

    // Dense BF16 GEMM in place of k_gemm_mma. p: the arguments of the reference call (p.use_scale is 0 in all
    // calls of the engine; a call with a scale goes to the reference kernel).
    int dense(const mxk::GemmArgs& p) {
        const int k = kFastDense;
        if (!sw.on[k]) return fallback(k, kFallbackSwitch);
        if (p.use_scale || !fast_shape_ok(p.M, p.N, p.K)) return fallback(k, kFallbackShape);
        if (!fast_align_ok(reinterpret_cast<uintptr_t>(p.A), p.a_stride, reinterpret_cast<uintptr_t>(p.W), static_cast<int64_t>(p.K) * 2))
            return fallback(k, kFallbackAlign);
        const mxf::FastGemmArgs a{p.A, p.a_stride, p.rowidx, p.W, nullptr, p.M, p.N, p.K, p.C, p.c_stride, p.out_bf16, 0};
        if (sw.impl == 2) {
            const int v = force_dense2 >= 0 ? force_dense2 : dense_shape2_id(p.M, p.N, p.K);
            const dim3 grid2(static_cast<unsigned>((p.N + kDense2[v].cols - 1) / kDense2[v].cols),
                             static_cast<unsigned>((p.M + kDense2[v].rows - 1) / kDense2[v].rows));
            if (launch_dense2(v, grid2, mxf::Gemm2Args{a, nullptr, nullptr, nullptr}, abl)) {
                cnt.calls[k]++;
                cnt.launches2[k][fast2_class(kDense2[v])]++;
                return 1;
            }
            cnt.v2_to_v1[k]++;
        }
        const int sid = dense_shape_id(p.M);
        const FastShape sh = fast_shape(sid);
        const dim3 grid(static_cast<unsigned>((p.N + sh.cols - 1) / sh.cols), static_cast<unsigned>((p.M + sh.rows - 1) / sh.rows));
        launch_fast_gemm<mxf::kFmtBf16>(sid, grid, a, nullptr, abl);
        cnt.calls[k]++;
        cnt.launches[k][sid]++;
        return 1;
    }

    // Grouped expert GEMM in place of the dequantisation kernel and k_gemm_group.
    //   A, a_stride, rowidx: activations of the sorted rows (as in the reference call)
    //   w, sc: stored weights and block scales of all experts of the layer ([E, N, ...])
    //   offs: [experts + 1] row ranges of the sorted rows; scale: NVFP4 outer scale per expert, or nullptr (MXFP8)
    //   C: BF16 output [rows, c_stride]
    int expert(bool mxfp8, const uint16_t* A, int64_t a_stride, const int32_t* rowidx, const uint8_t* w, const uint8_t* sc,
               const std::vector<int32_t>& offs, const float* scale, int N, int K, uint16_t* C, int64_t c_stride) {
        const int k = mxfp8 ? kFastExpertMxfp8 : kFastExpertNvfp4;
        if (!sw.on[k]) return fallback(k, kFallbackSwitch);
        const int64_t rows = offs.empty() ? 0 : offs.back();
        if (!fast_shape_ok(rows, N, K) || !d_tiles_[kShapeWide]) return fallback(k, kFallbackShape);
        if (!fast_align_ok(reinterpret_cast<uintptr_t>(A), a_stride, reinterpret_cast<uintptr_t>(w), mxfp8 ? K : K / 2))
            return fallback(k, kFallbackAlign);
        const mxf::FastGemmArgs a{A, a_stride, rowidx, w, sc, 0, N, K, C, c_stride, 1, scale ? 1 : 0};
        if (sw.impl == 2) {
            int used = 0;
            for (size_t e = 0; e + 1 < offs.size(); ++e) used += offs[e + 1] > offs[e] ? 1 : 0;
            const int v = force_expert2 >= 0 ? force_expert2 : expert_shape2_id(rows, used, mxfp8);
            if (d_tiles2_ && d_dec_nv_ && fast2_scale_ok(reinterpret_cast<uintptr_t>(sc), mxfp8 ? K / 32 : K / 16)) {
                make_row_tiles(offs, scale, kExpert2[v].rows, h_tiles2_);
                if (static_cast<int64_t>(h_tiles2_.size()) <= cap2_) {
                    if (cudaMemcpy(d_tiles2_, h_tiles2_.data(), h_tiles2_.size() * sizeof(GemmTile), cudaMemcpyHostToDevice) != cudaSuccess)
                        throw std::runtime_error("FastPath: copy of the tile list failed");
                    const dim3 grid2(static_cast<unsigned>((N + kExpert2[v].cols - 1) / kExpert2[v].cols), static_cast<unsigned>(h_tiles2_.size()));
                    const mxf::Gemm2Args a2{a, d_dec_nv_, d_dec_m8_, d_dec_nv4_};
                    const bool ok = mxfp8 ? launch_expert2<mxf::kFmtMxfp8>(v, grid2, a2, d_tiles2_, abl) : launch_expert2<mxf::kFmtNvfp4>(v, grid2, a2, d_tiles2_, abl);
                    if (ok) {
                        cnt.calls[k]++;
                        cnt.launches2[k][fast2_class(kExpert2[v])]++;
                        return 1;
                    }
                }
            }
            cnt.v2_to_v1[k]++;
        }
        make_fast_tiles(offs, scale, h_tiles_);
        for (int s = 0; s < kShapeCount; ++s)
            if (static_cast<int64_t>(h_tiles_.shape[s].size()) > cap_[s]) return fallback(k, kFallbackShape);
        int launches = 0;
        for (int s = 0; s < kShapeCount; ++s) {
            const std::vector<GemmTile>& t = h_tiles_.shape[s];
            if (t.empty()) continue;
            if (cudaMemcpy(d_tiles_[s], t.data(), t.size() * sizeof(GemmTile), cudaMemcpyHostToDevice) != cudaSuccess)
                throw std::runtime_error("FastPath: copy of the tile list failed");
            const FastShape sh = fast_shape(s);
            const dim3 grid(static_cast<unsigned>((N + sh.cols - 1) / sh.cols), static_cast<unsigned>(t.size()));
            if (mxfp8) launch_fast_gemm<mxf::kFmtMxfp8>(s, grid, a, d_tiles_[s], abl);
            else launch_fast_gemm<mxf::kFmtNvfp4>(s, grid, a, d_tiles_[s], abl);
            cnt.launches[k][s]++;
            ++launches;
        }
        cnt.calls[k]++;
        return launches;
    }

private:
    int fallback(int kernel, int reason) {
        cnt.fallback[kernel][reason]++;
        return 0;
    }
    GemmTile* d_tiles_[kShapeCount] = {nullptr, nullptr};
    int64_t cap_[kShapeCount] = {0, 0};
    FastTiles h_tiles_;
    GemmTile* d_tiles2_ = nullptr;
    int64_t cap2_ = 0;
    std::vector<GemmTile> h_tiles2_;
    uint32_t* d_dec_nv_ = nullptr;
    uint16_t* d_dec_m8_ = nullptr;
    uint16_t* d_dec_nv4_ = nullptr;
};

}  // namespace mx
