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
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/expert_plan.hpp"
#include "engine/fast_plan.hpp"
#include "engine/e2_path.cuh"   // E2 hook
#include "kernels/fast_gemm_cw.cuh"
#include "kernels/fast_gemm_rows16.cuh"
#include "kernels/fast_gemm_rowsl.cuh"
#include "kernels/fast_gemm_rowsn.cuh"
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
     : abl == 1 ? launch_k2<__VA_ARGS__, 1>(grid, a, tiles) : abl == 32 ? launch_k2<__VA_ARGS__, 32>(grid, a, tiles) \
     : abl == 48 ? launch_k2<__VA_ARGS__, 48>(grid, a, tiles) : launch_k2<__VA_ARGS__, 0>(grid, a, tiles))
#else
#define MX_K2(...) launch_k2<__VA_ARGS__, 0>(grid, a, tiles)
#endif
// True when the variant has ablation builds (the others ignore abl).
inline constexpr bool dense2_has_abl(int v) { return v == 1 || v == 2 || v == 5 || v == 8 || v == 18 || v == 20 || v == 21 || v == 28 || v == 30; }
inline constexpr bool expert2_has_abl(int v) { return v == 1 || v == 3 || v == 13 || v == 16 || v == 18 || v == 20 || v == 22 || v == 24 || v == 26; }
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
static_assert(kDense2Count == 34 && kExpert2Count == 37, "launch_dense2 and launch_expert2 list each variant");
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
        case 22: return MX_K2(F, 2, 4, 2, 2, 128, 1, 15);
        case 23: return launch_k2<F, 2, 4, 4, 4, 128, 1, 15>(grid, a, tiles);
        case 24: return MX_K2(F, 2, 4, 2, 2, 64, 2, 7 | (4 << 4));
        case 25: return launch_k2<F, 1, 8, 1, 2, 64, 2, 7 | (4 << 4)>(grid, a, tiles);
        case 26: return MX_K2(F, 1, 8, 1, 2, 128, 1, 15);
        case 27: return launch_k2<F, 1, 4, 1, 2, 128, 1, 15>(grid, a, tiles);
        case 28: return launch_k2<F, 2, 4, 1, 2, 128, 1, 15>(grid, a, tiles);
        case 29: return launch_k2<F, 2, 4, 4, 4, 32, 2, 5>(grid, a, tiles);
        case 30: return launch_k2<F, 2, 4, 2, 2, 64, 2, 5 | (4 << 4)>(grid, a, tiles);
        case 31: return launch_k2<F, 2, 4, 2, 2, 128, 1, 13>(grid, a, tiles);
        case 32: return launch_k2<F, 2, 4, 4, 4, 128, 1, 13>(grid, a, tiles);
        case 33: return launch_k2<F, 2, 4, 4, 4, 32, 2, 5 | 256>(grid, a, tiles);
        case 34: return launch_k2<F, 2, 4, 2, 2, 64, 2, 5 | (4 << 4) | 256>(grid, a, tiles);
        case 35: return launch_k2<F, 2, 4, 4, 4, 32, 2, 7 | 256>(grid, a, tiles);
        case 36: return launch_k2<F, 2, 4, 2, 2, 128, 1, 15 | 256>(grid, a, tiles);
        default: return false;
    }
}
#undef MX_K2

// The 16-row NVFP4 kernel, variant v of kNv16. Template arguments: WC, CT, KC. Returns false when K is not a
// multiple of the K step (nothing is launched).
template <int WC, int CT, int KC, int OPT = 0>
inline bool launch_nv16_k(dim3 grid, const mxf::Nv16Args& a, const GemmTile* tiles, int abl) {
    if (a.g.K % KC != 0) return false;
#ifdef MX_BENCH_ABL
    if (abl == 1) {
        mxf::k_nv16<WC, CT, KC, OPT, 1><<<grid, 32 * WC>>>(a, tiles);
        return true;
    }
#else
    (void)abl;
#endif
    mxf::k_nv16<WC, CT, KC, OPT, 0><<<grid, 32 * WC>>>(a, tiles);
    return true;
}
inline bool launch_nv16(int v, dim3 grid, const mxf::Nv16Args& a, const GemmTile* tiles, int abl = 0) {
    switch (v) {
        case 0: return launch_nv16_k<8, 2, 128>(grid, a, tiles, abl);
        case 1: return launch_nv16_k<4, 2, 128>(grid, a, tiles, abl);
        case 2: return launch_nv16_k<8, 4, 128>(grid, a, tiles, abl);
        case 3: return launch_nv16_k<4, 4, 128>(grid, a, tiles, abl);
        case 4: return launch_nv16_k<2, 4, 128>(grid, a, tiles, abl);
        case 5: return launch_nv16_k<8, 2, 64>(grid, a, tiles, abl);
        case 6: return launch_nv16_k<1, 4, 128>(grid, a, tiles, abl);
        case 7: return launch_nv16_k<8, 1, 128>(grid, a, tiles, abl);
        case 8: return launch_nv16_k<8, 2, 128, 1>(grid, a, tiles, abl);
        case 9: return launch_nv16_k<8, 2, 128, 2>(grid, a, tiles, abl);
        case 10: return launch_nv16_k<8, 2, 128, 3>(grid, a, tiles, abl);
        case 11: return launch_nv16_k<8, 4, 128, 3>(grid, a, tiles, abl);
        case 12: return launch_nv16_k<4, 2, 128, 3>(grid, a, tiles, abl);
        case 13: return launch_nv16_k<8, 1, 128, 3>(grid, a, tiles, abl);
        case 14: return launch_nv16_k<8, 2, 128, 4>(grid, a, tiles, abl);
        case 15: return launch_nv16_k<8, 2, 128, 5>(grid, a, tiles, abl);
        case 16: return launch_nv16_k<4, 2, 128, 4>(grid, a, tiles, abl);
        case 17: return launch_nv16_k<8, 4, 128, 4>(grid, a, tiles, abl);
        case 18: return launch_nv16_k<4, 4, 128, 4>(grid, a, tiles, abl);
        case 19: return launch_nv16_k<8, 1, 128, 4>(grid, a, tiles, abl);
        case 20: return launch_nv16_k<8, 1, 128, 5>(grid, a, tiles, abl);
        case 21: return launch_nv16_k<8, 4, 128, 5>(grid, a, tiles, abl);
        default: return false;
    }
}
static_assert(kNv16Count == 22, "launch_nv16 lists each variant");

// The NVFP4 kernel with row tiles of 16 RT rows (kernels/fast_gemm_rowsn.cuh), variant v of kNvr. Template
// arguments: RT, WC, CT, KC, OPT. HA: the variant has ablation builds (kernel benchmark only). Returns false when
// K is not a multiple of the K step (nothing is launched).
template <int RT, int WC, int CT, int KC, int OPT = 0, bool HA = false>
inline bool launch_nvr_k(dim3 grid, const mxf::Nv16Args& a, const GemmTile* tiles, int abl) {
    if (a.g.K % KC != 0) return false;
#ifdef MX_BENCH_ABL
    if constexpr (HA) {
        switch (abl) {
            case 1: mxf::k_nvr<RT, WC, CT, KC, OPT, 1><<<grid, 32 * WC>>>(a, tiles); return true;
            case 2: mxf::k_nvr<RT, WC, CT, KC, OPT, 2><<<grid, 32 * WC>>>(a, tiles); return true;
            case 4: mxf::k_nvr<RT, WC, CT, KC, OPT, 4><<<grid, 32 * WC>>>(a, tiles); return true;
            case 5: mxf::k_nvr<RT, WC, CT, KC, OPT, 5><<<grid, 32 * WC>>>(a, tiles); return true;
            case 8: mxf::k_nvr<RT, WC, CT, KC, OPT, 8><<<grid, 32 * WC>>>(a, tiles); return true;
            case 16: mxf::k_nvr<RT, WC, CT, KC, OPT, 16><<<grid, 32 * WC>>>(a, tiles); return true;
            case 17: mxf::k_nvr<RT, WC, CT, KC, OPT, 17><<<grid, 32 * WC>>>(a, tiles); return true;
            case 21: mxf::k_nvr<RT, WC, CT, KC, OPT, 21><<<grid, 32 * WC>>>(a, tiles); return true;
            case 29: mxf::k_nvr<RT, WC, CT, KC, OPT, 29><<<grid, 32 * WC>>>(a, tiles); return true;
            case 32: mxf::k_nvr<RT, WC, CT, KC, OPT, 32><<<grid, 32 * WC>>>(a, tiles); return true;
            case 33: mxf::k_nvr<RT, WC, CT, KC, OPT, 33><<<grid, 32 * WC>>>(a, tiles); return true;
            default: break;
        }
    }
#else
    (void)abl;
#endif
    mxf::k_nvr<RT, WC, CT, KC, OPT, 0><<<grid, 32 * WC>>>(a, tiles);
    return true;
}
inline bool launch_nvr(int v, dim3 grid, const mxf::Nv16Args& a, const GemmTile* tiles, int abl = 0) {
    switch (v) {
        case 0: return launch_nvr_k<1, 8, 2, 128, 0, true>(grid, a, tiles, abl);
        case 1: return launch_nvr_k<1, 8, 2, 128, 1>(grid, a, tiles, abl);
        case 2: return launch_nvr_k<1, 8, 2, 128, 2>(grid, a, tiles, abl);
        case 3: return launch_nvr_k<1, 8, 2, 128, 3>(grid, a, tiles, abl);
        case 4: return launch_nvr_k<2, 8, 2, 128, 0>(grid, a, tiles, abl);
        case 5: return launch_nvr_k<4, 8, 2, 128, 0, true>(grid, a, tiles, abl);
        case 6: return launch_nvr_k<4, 8, 1, 128, 0>(grid, a, tiles, abl);
        case 7: return launch_nvr_k<8, 8, 1, 128, 0>(grid, a, tiles, abl);
        case 8: return launch_nvr_k<4, 8, 2, 64, 0, true>(grid, a, tiles, abl);
        case 9: return launch_nvr_k<8, 8, 2, 64, 0>(grid, a, tiles, abl);
        case 10: return launch_nvr_k<2, 8, 2, 128, 1>(grid, a, tiles, abl);
        case 11: return launch_nvr_k<4, 8, 2, 128, 1>(grid, a, tiles, abl);
        case 12: return launch_nvr_k<2, 4, 2, 128, 0>(grid, a, tiles, abl);
        case 13: return launch_nvr_k<4, 4, 2, 128, 0>(grid, a, tiles, abl);
        case 14: return launch_nvr_k<8, 8, 2, 128, 0>(grid, a, tiles, abl);
        case 15: return launch_nvr_k<2, 8, 2, 128, 2>(grid, a, tiles, abl);
        case 16: return launch_nvr_k<8, 8, 1, 64, 0>(grid, a, tiles, abl);
        case 17: return launch_nvr_k<4, 8, 1, 64, 0>(grid, a, tiles, abl);
        case 18: return launch_nvr_k<4, 8, 2, 128, 4>(grid, a, tiles, abl);
        case 19: return launch_nvr_k<8, 8, 2, 128, 4>(grid, a, tiles, abl);
        case 20: return launch_nvr_k<8, 8, 2, 64, 4>(grid, a, tiles, abl);
        case 21: return launch_nvr_k<2, 8, 2, 128, 4>(grid, a, tiles, abl);
        case 22: return launch_nvr_k<1, 8, 2, 128, 8>(grid, a, tiles, abl);
        case 23: return launch_nvr_k<1, 8, 2, 128, 9>(grid, a, tiles, abl);
        case 24: return launch_nvr_k<1, 8, 2, 128, 16>(grid, a, tiles, abl);
        case 25: return launch_nvr_k<1, 8, 2, 128, 32>(grid, a, tiles, abl);
        case 26: return launch_nvr_k<2, 4, 2, 128, 8>(grid, a, tiles, abl);
        case 27: return launch_nvr_k<4, 8, 2, 64, 8>(grid, a, tiles, abl);
        case 28: return launch_nvr_k<4, 8, 2, 128, 8, true>(grid, a, tiles, abl);
        case 29: return launch_nvr_k<8, 8, 2, 64, 8>(grid, a, tiles, abl);
        case 30: return launch_nvr_k<4, 4, 2, 128, 8>(grid, a, tiles, abl);
        case 31: return launch_nvr_k<2, 8, 2, 128, 8>(grid, a, tiles, abl);
        case 32: return launch_nvr_k<8, 8, 2, 128, 8>(grid, a, tiles, abl);
        case 33: return launch_nvr_k<4, 8, 2, 64, 9>(grid, a, tiles, abl);
        case 34: return launch_nvr_k<4, 8, 2, 64, 1>(grid, a, tiles, abl);
        case 35: return launch_nvr_k<4, 8, 2, 64, 4>(grid, a, tiles, abl);
        case 36: return launch_nvr_k<4, 8, 2, 64, 5>(grid, a, tiles, abl);
        case 37: return launch_nvr_k<2, 8, 2, 128, 5>(grid, a, tiles, abl);
        case 38: return launch_nvr_k<4, 8, 2, 64, 64, true>(grid, a, tiles, abl);
        case 39: return launch_nvr_k<4, 8, 2, 64, 69>(grid, a, tiles, abl);
        case 40: return launch_nvr_k<4, 8, 2, 128, 68>(grid, a, tiles, abl);
        case 41: return launch_nvr_k<8, 8, 2, 128, 68>(grid, a, tiles, abl);
        case 42: return launch_nvr_k<2, 8, 2, 128, 68>(grid, a, tiles, abl);
        case 43: return launch_nvr_k<1, 8, 2, 128, 65>(grid, a, tiles, abl);
        case 44: return launch_nvr_k<4, 8, 4, 64, 5>(grid, a, tiles, abl);
        case 45: return launch_nvr_k<2, 8, 4, 64, 5>(grid, a, tiles, abl);
        case 46: return launch_nvr_k<2, 8, 4, 128, 5>(grid, a, tiles, abl);
        default: return false;
    }
}
static_assert(kNvrCount == 47, "launch_nvr lists each variant");

// The 16-row NVFP4 kernel with line loads (kernels/fast_gemm_rowsl.cuh, node N6), variant v of kNvl. Template
// arguments: WC, CT, LB, LF. HA: the variant has ablation builds (kernel benchmark only). Returns false when K
// is not a multiple of the K step (nothing is launched).
template <int WC, int CT, int LB, int LF, bool HA = false>
inline bool launch_nvl_k(dim3 grid, const mxf::Nv16Args& a, const GemmTile* tiles, int abl) {
    if (a.g.K % kNvlKc != 0) return false;
#ifdef MX_BENCH_ABL
    if constexpr (HA) {
        switch (abl) {
            case 1: mxf::k_nvl<WC, CT, LB, LF, 1><<<grid, 32 * WC>>>(a, tiles); return true;
            case 4: mxf::k_nvl<WC, CT, LB, LF, 4><<<grid, 32 * WC>>>(a, tiles); return true;
            case 5: mxf::k_nvl<WC, CT, LB, LF, 5><<<grid, 32 * WC>>>(a, tiles); return true;
            default: break;
        }
    }
#else
    (void)abl;
#endif
    mxf::k_nvl<WC, CT, LB, LF, 0><<<grid, 32 * WC>>>(a, tiles);
    return true;
}
inline bool launch_nvl(int v, dim3 grid, const mxf::Nv16Args& a, const GemmTile* tiles, int abl = 0) {
    switch (v) {
        case 0: return launch_nvl_k<8, 2, 1, 0, true>(grid, a, tiles, abl);
        case 1: return launch_nvl_k<8, 2, 2, 0>(grid, a, tiles, abl);
        case 2: return launch_nvl_k<8, 2, 1, 1>(grid, a, tiles, abl);
        case 3: return launch_nvl_k<8, 2, 2, 1, true>(grid, a, tiles, abl);
        case 4: return launch_nvl_k<8, 2, 2, 2, true>(grid, a, tiles, abl);
        case 5: return launch_nvl_k<8, 1, 2, 1>(grid, a, tiles, abl);
        case 6: return launch_nvl_k<8, 1, 2, 2>(grid, a, tiles, abl);
        case 7: return launch_nvl_k<4, 2, 2, 1>(grid, a, tiles, abl);
        case 8: return launch_nvl_k<4, 2, 2, 2>(grid, a, tiles, abl);
        case 9: return launch_nvl_k<4, 4, 2, 2>(grid, a, tiles, abl);
        case 10: return launch_nvl_k<8, 2, 2, 3, true>(grid, a, tiles, abl);
        case 11: return launch_nvl_k<8, 1, 2, 3>(grid, a, tiles, abl);
        case 12: return launch_nvl_k<4, 2, 2, 3>(grid, a, tiles, abl);
        case 13: return launch_nvl_k<4, 4, 2, 3>(grid, a, tiles, abl);
        default: return false;
    }
}
static_assert(kNvlCount == 14, "launch_nvl lists each variant");

// The dense kernel with copy warps (kernels/fast_gemm_cw.cuh), variant v of kDenseCw. Template arguments: WR, WC,
// RT, CT, KC, ST, CW. Returns false when the device does not permit the shared memory of the variant or K is not
// a multiple of the K step (nothing is launched).
template <int WR, int WC, int RT, int CT, int KC, int ST, int CW, bool HA = false>
inline bool launch_cw_k(dim3 grid, const mxf::Gemm2Args& a, int abl) {
    using L = mxf::GemmCwLayout<WR, WC, RT, CT, KC, ST, CW>;
    static int state = 0;   // per set of template arguments: 0 = not set, 1 = ready, 2 = not possible
    if (a.g.K % KC != 0) return false;
    if (state == 0) {
        state = 1;
        if (L::bytes > 48 * 1024 &&
            cudaFuncSetAttribute(mxf::k_gemm2cw<WR, WC, RT, CT, KC, ST, CW, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            state = 2;
        }
    }
    if (state != 1) return false;
#ifdef MX_BENCH_ABL
    if constexpr (HA && L::bytes <= 48 * 1024) {
        if (abl == 2) {
            mxf::k_gemm2cw<WR, WC, RT, CT, KC, ST, CW, 2><<<grid, L::NT, L::bytes>>>(a);
            return true;
        }
    }
#else
    (void)abl;
#endif
    mxf::k_gemm2cw<WR, WC, RT, CT, KC, ST, CW, 0><<<grid, L::NT, L::bytes>>>(a);
    return true;
}
inline bool launch_cw(int v, dim3 grid, const mxf::Gemm2Args& a, int abl = 0) {
    switch (v) {
        case 0: return launch_cw_k<2, 3, 4, 4, 32, 2, 2, true>(grid, a, abl);
        case 1: return launch_cw_k<2, 4, 4, 4, 32, 2, 2, true>(grid, a, abl);
        case 2: return launch_cw_k<2, 4, 4, 4, 32, 2, 1>(grid, a, abl);
        case 3: return launch_cw_k<2, 3, 4, 4, 32, 2, 1>(grid, a, abl);
        case 4: return launch_cw_k<2, 4, 4, 4, 32, 2, 4>(grid, a, abl);
        case 5: return launch_cw_k<2, 2, 4, 4, 32, 2, 2>(grid, a, abl);
        default: return false;
    }
}
static_assert(kDenseCwCount == 6, "launch_cw lists each variant");

class FastPath {
    friend class G1Path;   // G1 hook: the launch code of node G1 reads the decode tables (src/engine/g1_path.cuh)
public:
    FastSwitches sw;
    FastCounters cnt;
    // For the kernel benchmark only: ablation variant (0 = the product kernel), and a fixed variant of version 2
    // (index of kDense2 or kExpert2; -1 = the rule of the engine).
    int abl = 0;
    int force_dense2 = -1;
    int force_expert2 = -1;
    // 16-row NVFP4 kernel: -1 = the rule of the engine, -2 = never, 0.. = this variant of kNv16 for each NVFP4 call.
    int force_nv16 = -1;
    // Node N5. force_nvr: the NVFP4 kernel with row tiles of 16 RT rows: -1 = the rule of the engine (the map of
    // MX_FAST_NVR, for the calls that the 16-row kernel does not run and when force_expert2 is not set), -2 = never,
    // 0.. = this variant of kNvr for each NVFP4 call. force_cw: the dense kernel with copy warps: -1 = the rule
    // (MX_FAST_CW, when force_dense2 is not set), -2 = never, 0.. = this variant of kDenseCw for each dense call.
    int force_nvr = -1;
    int force_cw = -1;
    // Node N6. force_nvl: the 16-row NVFP4 kernel with line bursts: -1 = the rule of the engine (MX_FAST_NVL, for
    // the calls that the rule gives to the 16-row kernel), -2 = never, 0.. = this variant of kNvl for each NVFP4
    // call whose K is a multiple of its K step.
    int force_nvl = -1;
    const char* last_shape = "";   // name of the variant of the last version 2 or 16-row launch
    E2Path e2;   // E2 hook: the NVFP4 expert GEMM of a prefill chunk with the byte-permute decode (MX_E2=0: off)

    FastPath() : sw(read_fast_switches([](const char* n) { return static_cast<const char*>(std::getenv(n)); })) {
        check_switches();
        open_route_dump();
    }
    explicit FastPath(const FastSwitches& s) : sw(s) { check_switches(); }
    // Node N6, measurement tool: MX_FAST_ROUTE_DUMP=FILE appends one text line for each expert call to FILE:
    // "route FORMAT N K ROWS USED TILES16" and then "EXPERT:ROWS" for each expert with rows (FORMAT: nvfp4 or
    // mxfp8). Not set: nothing is opened and no statement of a call changes.
    void open_route_dump() {
        const char* f = std::getenv("MX_FAST_ROUTE_DUMP");
        if (f && *f && !route_dump_) route_dump_ = std::fopen(f, "a");
    }
    void dump_route(bool mxfp8, int N, int K, const std::vector<int32_t>& offs) {
        int used = 0;
        for (size_t e = 0; e + 1 < offs.size(); ++e) used += offs[e + 1] > offs[e] ? 1 : 0;
        std::fprintf(route_dump_, "route %s %d %d %d %d %lld", mxfp8 ? "mxfp8" : "nvfp4", N, K, offs.empty() ? 0 : static_cast<int>(offs.back()), used,
                     static_cast<long long>(count_row_tiles(offs, 16)));
        for (size_t e = 0; e + 1 < offs.size(); ++e)
            if (offs[e + 1] > offs[e]) std::fprintf(route_dump_, " %d:%d", static_cast<int>(e), static_cast<int>(offs[e + 1] - offs[e]));
        std::fputc('\n', route_dump_);
    }
    void check_switches() const {
        if (!fast_nvr_map_ok(sw)) throw std::invalid_argument("MX_FAST_NVR: no such variant of kNvr");
        if (sw.cw < -1 || sw.cw >= kDenseCwCount) throw std::invalid_argument("MX_FAST_CW: no such variant of kDenseCw");
        if (sw.nvl < -1 || sw.nvl >= kNvlCount) throw std::invalid_argument("MX_FAST_NVL: no such variant of kNvl");
    }
    FastPath(const FastPath&) = delete;
    FastPath& operator=(const FastPath&) = delete;
    ~FastPath() {
        if (sw.stats) std::fprintf(stderr, "%s\n", fast_counters_json(sw, cnt).c_str());
        if (route_dump_) std::fclose(route_dump_);
        for (auto& d : d_tiles_)
            if (d) cudaFree(d);
        if (d_tiles2_) cudaFree(d_tiles2_);
        if (d_dec_nv_) cudaFree(d_dec_nv_);
        if (d_dec_m8_) cudaFree(d_dec_m8_);
        if (d_dec_nv4_) cudaFree(d_dec_nv4_);
        for (auto& kv : scaled_) {
            if (kv.second.d_tab) cudaFree(kv.second.d_tab);
            if (kv.second.d_outer) cudaFree(kv.second.d_outer);
            if (kv.second.d_pairs) cudaFree(kv.second.d_pairs);
            if (kv.second.d_bias) cudaFree(kv.second.d_bias);
        }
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

    // The per-expert NVFP4 value tables of the expert matrices at `w` for the outer scales `outer` ([experts]):
    // made on the device at the first call for these weights (8 KiB for each expert), then kept. A later call
    // with other scale values for the same weights makes the tables again. The engine can call this at load time,
    // so that no round makes a table.
    const uint16_t* scaled_tables(const uint8_t* w, const float* outer, int experts) {
        ScaledTab& t = scaled_[w];
        const size_t n = static_cast<size_t>(experts);
        if (t.d_tab && t.outer.size() == n && std::memcmp(t.outer.data(), outer, n * sizeof(float)) == 0) return t.d_tab;
        if (t.d_tab) cudaFree(t.d_tab);
        if (t.d_outer) cudaFree(t.d_outer);
        if (t.d_pairs) cudaFree(t.d_pairs);
        if (t.d_bias) cudaFree(t.d_bias);
        t.d_tab = nullptr;
        t.d_outer = nullptr;
        t.d_pairs = nullptr;
        t.d_bias = nullptr;
        void* a = nullptr;
        void* b = nullptr;
        if (cudaMalloc(&a, n * mxf::kDecNibbleEntries * sizeof(uint16_t)) != cudaSuccess || cudaMalloc(&b, n * sizeof(float)) != cudaSuccess)
            throw std::runtime_error("FastPath: cudaMalloc of the scaled NVFP4 tables failed");
        t.d_tab = static_cast<uint16_t*>(a);
        t.d_outer = static_cast<float*>(b);
        t.outer.assign(outer, outer + n);
        if (cudaMemcpy(t.d_outer, outer, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("FastPath: copy of the outer scales failed");
        mxf::k_make_scaled_nv4<<<dim3(mxf::kDecNibbleEntries / 256, static_cast<unsigned>(experts)), 256>>>(t.d_outer, t.d_tab);
        cnt.scaled_tables++;
        return t.d_tab;
    }

    // The per-expert NVFP4 pair tables of the expert matrices at `w` (16-row kernel, outer scale inside the
    // weight): the table of expert e has 256 entries for each scale code from the lowest to the highest code of
    // its block scales `sc` ([experts, scales_per_expert] on the device). Made at the first call for these
    // weights: one copy of the scale codes to the host (to find the code ranges), one kernel. Sets *bias to the
    // device array [experts] of Nv16Args::bias. The engine can call this at load time.
    const uint32_t* scaled_pairs(const uint8_t* w, const uint8_t* sc, const float* outer, int experts, int64_t scales_per_expert, const int32_t** bias) {
        scaled_tables(w, outer, experts);   // makes or refreshes the entry and its d_outer
        ScaledTab& t = scaled_[w];
        if (!t.d_pairs) {
            const size_t n = static_cast<size_t>(experts);
            std::vector<uint8_t> h(n * static_cast<size_t>(scales_per_expert));
            if (cudaMemcpy(h.data(), sc, h.size(), cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("FastPath: copy of the scale codes failed");
            std::vector<int32_t> lo_off(2 * n), codes(n), h_bias(n);
            int64_t total = 0;
            int max_codes = 1;
            for (size_t e = 0; e < n; ++e) {
                int lo = 255, hi = 0;
                const uint8_t* b = h.data() + e * static_cast<size_t>(scales_per_expert);
                for (int64_t i = 0; i < scales_per_expert; ++i) {
                    lo = b[i] < lo ? b[i] : lo;
                    hi = b[i] > hi ? b[i] : hi;
                }
                if (hi < lo) lo = hi = 0;
                codes[e] = hi - lo + 1;
                lo_off[2 * e] = lo;
                lo_off[2 * e + 1] = static_cast<int32_t>(total);
                h_bias[e] = static_cast<int32_t>(total) - (lo << 8);
                total += static_cast<int64_t>(codes[e]) * 256;
                max_codes = codes[e] > max_codes ? codes[e] : max_codes;
            }
            void* a = nullptr;
            void* b = nullptr;
            void* c = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&a, static_cast<size_t>(total) * 4) != cudaSuccess || cudaMalloc(&b, n * 4) != cudaSuccess ||
                cudaMalloc(&c, n * 8) != cudaSuccess || cudaMalloc(&d, n * 4) != cudaSuccess)
                throw std::runtime_error("FastPath: cudaMalloc of the NVFP4 pair tables failed");
            t.d_pairs = static_cast<uint32_t*>(a);
            t.d_bias = static_cast<int32_t*>(b);
            if (cudaMemcpy(t.d_bias, h_bias.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(c, lo_off.data(), n * 8, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d, codes.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                throw std::runtime_error("FastPath: copy of the pair table plan failed");
            mxf::k_make_scaled_pairs<<<dim3(static_cast<unsigned>(max_codes), static_cast<unsigned>(experts)), 256>>>(
                t.d_outer, static_cast<const int32_t*>(c), static_cast<const int32_t*>(d), t.d_pairs);
            if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("FastPath: the pair table kernel failed");
            cudaFree(c);
            cudaFree(d);
            cnt.pair_table_bytes += static_cast<uint64_t>(total) * 4;
        }
        *bias = t.d_bias;
        return t.d_pairs;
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
            // The kernel with copy warps for the calls of the big tile (node N5).
            const int cw = force_cw >= 0 ? force_cw : ((force_cw == -1 && force_dense2 < 0) ? dense_cw_rule_id(sw.cw, p.M, p.N, p.K) : -1);
            if (cw >= 0) {
                const dim3 gridc(static_cast<unsigned>((p.N + cw_cols(kDenseCw[cw]) - 1) / cw_cols(kDenseCw[cw])),
                                 static_cast<unsigned>((p.M + cw_rows(kDenseCw[cw]) - 1) / cw_rows(kDenseCw[cw])));
                if (launch_cw(cw, gridc, mxf::Gemm2Args{a, nullptr, nullptr, nullptr}, abl)) {
                    cnt.calls[k]++;
                    cnt.cw_calls++;
                    cnt.launches2[k][kS2Big]++;
                    last_shape = kDenseCw[cw].name;
                    return 1;
                }
            }
            const int v = force_dense2 >= 0 ? force_dense2 : dense_shape2_id(p.M, p.N, p.K);
            const dim3 grid2(static_cast<unsigned>((p.N + kDense2[v].cols - 1) / kDense2[v].cols),
                             static_cast<unsigned>((p.M + kDense2[v].rows - 1) / kDense2[v].rows));
            if (launch_dense2(v, grid2, mxf::Gemm2Args{a, nullptr, nullptr, nullptr}, abl)) {
                cnt.calls[k]++;
                cnt.launches2[k][fast2_class(kDense2[v])]++;
                last_shape = kDense2[v].name;
                return 1;
            }
            cnt.v2_to_v1[k]++;
        }
        const int sid = dense_shape_id(p.M);
        const FastShape sh = fast_shape(sid);
        const dim3 grid(static_cast<unsigned>((p.N + sh.cols - 1) / sh.cols), static_cast<unsigned>((p.M + sh.rows - 1) / sh.rows));
        launch_fast_gemm<mxf::kFmtBf16>(sid, grid, a, nullptr, abl);
        last_shape = sid == kShapeWide ? "wide" : "square";
        cnt.calls[k]++;
        cnt.launches[k][sid]++;
        return 1;
    }

    // Grouped expert GEMM in place of the dequantisation kernel and k_gemm_group.
    //   A, a_stride, rowidx: activations of the sorted rows (as in the reference call)
    //   w, sc: stored weights and block scales of all experts of the layer ([E, N, ...])
    //   offs: [experts + 1] row ranges of the sorted rows; scale: NVFP4 outer scale per expert, or nullptr (MXFP8)
    //   C: BF16 output [rows, c_stride]
    //   scale_in_weight (NVFP4 only): false: weight = bf16(inner value), output = sum * scale[e] (definition
    //   `exact`). true: weight = bf16(inner value * scale[e]), no output scale (definitions `hf` and `bf16`; the
    //   caller gives the scale array of the definition). The version 2 kernel reads per-expert value tables for
    //   this (scaled_tables); version 1 has no such path and the call goes to the reference kernels (wdef).
    int expert(bool mxfp8, const uint16_t* A, int64_t a_stride, const int32_t* rowidx, const uint8_t* w, const uint8_t* sc,
               const std::vector<int32_t>& offs, const float* scale, int N, int K, uint16_t* C, int64_t c_stride, bool scale_in_weight = false) {
        const int k = mxfp8 ? kFastExpertMxfp8 : kFastExpertNvfp4;
        if (route_dump_) dump_route(mxfp8, N, K, offs);
        if (!sw.on[k]) return fallback(k, kFallbackSwitch);
        const bool inw = scale_in_weight && !mxfp8 && scale != nullptr;
        if (inw && sw.impl != 2) return fallback(k, kFallbackWdef);
        const int64_t rows = offs.empty() ? 0 : offs.back();
        if (!fast_shape_ok(rows, N, K) || !d_tiles_[kShapeWide]) return fallback(k, kFallbackShape);
        if (!fast_align_ok(reinterpret_cast<uintptr_t>(A), a_stride, reinterpret_cast<uintptr_t>(w), mxfp8 ? K : K / 2))
            return fallback(k, kFallbackAlign);
        const mxf::FastGemmArgs a{A, a_stride, rowidx, w, sc, 0, N, K, C, c_stride, 1, (scale && !inw) ? 1 : 0};
        if (sw.impl == 2) {
            int used = 0;
            for (size_t e = 0; e + 1 < offs.size(); ++e) used += offs[e + 1] > offs[e] ? 1 : 0;
            // NVFP4, few rows for each expert: the 16-row kernel (weights decoded to the operand registers).
            const int64_t tiles16 = count_row_tiles(offs, 16);
            const int n16 = mxfp8 ? -1 : (force_nv16 >= 0 ? force_nv16 : (force_nv16 == -1 && sw.nv16 && force_expert2 < 0 && force_nvr < 0 ? nv16_rule_id(tiles16, used, K, sw.nv16_tiles_pct) : -1));
            // The same calls with line bursts of the stored bytes (node N6): k_nvl in place of k_nv16.
            const int nl = mxfp8 ? -1 : (force_nvl >= 0 ? (K % kNvlKc == 0 ? force_nvl : -1) : ((force_nvl == -1 && force_nv16 == -1 && n16 >= 0) ? nvl_rule_id(sw.nvl, K, tiles16, used, sw.nvl_tiles_pct) : -1));
            if ((n16 >= 0 || nl >= 0) && d_tiles2_ && d_dec_nv_ && fast2_scale_ok(reinterpret_cast<uintptr_t>(sc), K / 16)) {
                make_row_tiles(offs, inw ? nullptr : scale, 16, h_tiles2_);
                if (static_cast<int64_t>(h_tiles2_.size()) <= cap2_) {
                    const bool single = nl >= 0 || (kNv16[n16].opt & 4) != 0;   // tables of single values
                    const int32_t* bias = nullptr;
                    const uint32_t* pairs = single ? nullptr
                                            : (inw ? scaled_pairs(w, sc, scale, static_cast<int>(offs.size()) - 1, static_cast<int64_t>(N) * (K / 16), &bias) : d_dec_nv_);
                    const uint16_t* nvs = (single && inw) ? scaled_tables(w, scale, static_cast<int>(offs.size()) - 1) : nullptr;
                    if (cudaMemcpy(d_tiles2_, h_tiles2_.data(), h_tiles2_.size() * sizeof(GemmTile), cudaMemcpyHostToDevice) != cudaSuccess)
                        throw std::runtime_error("FastPath: copy of the tile list failed");
                    if (nl >= 0) {
                        const dim3 gridl(static_cast<unsigned>((N + nvl_cols(kNvl[nl]) - 1) / nvl_cols(kNvl[nl])), static_cast<unsigned>(h_tiles2_.size()));
                        if (launch_nvl(nl, gridl, mxf::Nv16Args{a, nullptr, nullptr, d_dec_nv4_, nvs}, d_tiles2_, abl)) {
                            cnt.calls[k]++;
                            cnt.nvl_calls++;
                            cnt.launches2[k][kS2Wide]++;
                            last_shape = kNvl[nl].name;
                            return 1;
                        }
                    }
                    const int cols = n16 >= 0 ? nv16_cols(kNv16[n16]) : 1;
                    const dim3 grid16(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>(h_tiles2_.size()));
                    if (n16 >= 0 && launch_nv16(n16, grid16, mxf::Nv16Args{a, pairs, bias, d_dec_nv4_, nvs}, d_tiles2_, abl)) {
                        cnt.calls[k]++;
                        cnt.nv16_calls++;
                        cnt.launches2[k][kS2Wide]++;
                        last_shape = kNv16[n16].name;
                        return 1;
                    }
                }
            }
            // NVFP4, 17 rows and more for each expert: row tiles of 16 RT rows, weights decoded to the operand
            // registers one time for the RT instruction tiles (node N5).
            const int nr = mxfp8 ? -1 : (force_nvr >= 0 ? force_nvr : ((force_nvr == -1 && force_expert2 < 0 && force_nv16 < 0) ? nvr_rule_id(sw, rows, used, K) : -1));
            if (nr >= 0 && d_tiles2_ && d_dec_nv4_ && fast2_scale_ok(reinterpret_cast<uintptr_t>(sc), K / 16)) {
                // E2 hook (node H1b): the form of k_nvq for the call, asked before the tiles are made (0: the tiles of the variant).
                const uint16_t* nvs = inw ? scaled_tables(w, scale, static_cast<int>(offs.size()) - 1) : nullptr;
                const int e2q = (abl == 0 && force_nvr == -1)
                                    ? e2.form(nr, inw, a, rows, used, w, sc, scale, static_cast<int>(offs.size()) - 1, static_cast<int64_t>(N) * (K / 16), nvs) : 0;
                const int e2rows = e2q > 0 ? e2_form_rows(e2q) : nvr_rows(kNvr[nr]);   // E2 hook end
                make_row_tiles(offs, inw ? nullptr : scale, e2rows, h_tiles2_);
                if (static_cast<int64_t>(h_tiles2_.size()) <= cap2_) {
                    if (cudaMemcpy(d_tiles2_, h_tiles2_.data(), h_tiles2_.size() * sizeof(GemmTile), cudaMemcpyHostToDevice) != cudaSuccess)
                        throw std::runtime_error("FastPath: copy of the tile list failed");
                    const int cols = nvr_cols(kNvr[nr]);
                    const dim3 gridr(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>(h_tiles2_.size()));
                    // E2 hook: the same tiles and grid with the decode of kernels/fast_gemm_rowsp.cuh; false = k_nvr runs the call.
                    if (abl == 0 && force_nvr == -1 &&
                        e2.run(nr, inw, gridr, a, d_tiles2_, w, sc, scale, static_cast<int>(offs.size()) - 1, static_cast<int64_t>(N) * (K / 16), nvs, e2q)) {
                        cnt.calls[k]++;
                        cnt.launches2[k][e2rows <= 64 ? kS2Mid : kS2Big]++;
                        last_shape = e2.last_name;
                        return 1;
                    }   // E2 hook end
                    if (launch_nvr(nr, gridr, mxf::Nv16Args{a, nullptr, nullptr, d_dec_nv4_, nvs}, d_tiles2_, abl)) {
                        cnt.calls[k]++;
                        cnt.nvr_calls++;
                        cnt.launches2[k][nvr_rows(kNvr[nr]) <= 16 ? kS2Wide : (nvr_rows(kNvr[nr]) <= 64 ? kS2Mid : kS2Big)]++;
                        last_shape = kNvr[nr].name;
                        return 1;
                    }
                }
            }
            const int v = force_expert2 >= 0 ? force_expert2 : expert_shape2_rule(rows, used, tiles16, mxfp8);
            if (d_tiles2_ && d_dec_nv_ && fast2_scale_ok(reinterpret_cast<uintptr_t>(sc), mxfp8 ? K / 32 : K / 16) && (!inw || expert2_scaled_ok(v))) {
                make_row_tiles(offs, inw ? nullptr : scale, kExpert2[v].rows, h_tiles2_);
                if (static_cast<int64_t>(h_tiles2_.size()) <= cap2_) {
                    if (cudaMemcpy(d_tiles2_, h_tiles2_.data(), h_tiles2_.size() * sizeof(GemmTile), cudaMemcpyHostToDevice) != cudaSuccess)
                        throw std::runtime_error("FastPath: copy of the tile list failed");
                    const dim3 grid2(static_cast<unsigned>((N + kExpert2[v].cols - 1) / kExpert2[v].cols), static_cast<unsigned>(h_tiles2_.size()));
                    const bool pairs2 = inw && expert2_uses_pairs(v);
                    const int32_t* bias2 = nullptr;
                    const uint32_t* nvp = pairs2 ? scaled_pairs(w, sc, scale, static_cast<int>(offs.size()) - 1, static_cast<int64_t>(N) * (K / 16), &bias2) : d_dec_nv_;
                    const mxf::Gemm2Args a2{a, nvp, d_dec_m8_, d_dec_nv4_, (inw && !pairs2) ? scaled_tables(w, scale, static_cast<int>(offs.size()) - 1) : nullptr, bias2};
                    const bool ok = mxfp8 ? launch_expert2<mxf::kFmtMxfp8>(v, grid2, a2, d_tiles2_, abl) : launch_expert2<mxf::kFmtNvfp4>(v, grid2, a2, d_tiles2_, abl);
                    if (ok) {
                        cnt.calls[k]++;
                        cnt.launches2[k][fast2_class(kExpert2[v])]++;
                        last_shape = kExpert2[v].name;
                        return 1;
                    }
                }
            }
            if (inw) return fallback(k, kFallbackWdef);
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
        last_shape = "wide+square";
        return launches;
    }

private:
    int fallback(int kernel, int reason) {
        cnt.fallback[kernel][reason]++;
        return 0;
    }
    std::FILE* route_dump_ = nullptr;
    GemmTile* d_tiles_[kShapeCount] = {nullptr, nullptr};
    int64_t cap_[kShapeCount] = {0, 0};
    FastTiles h_tiles_;
    GemmTile* d_tiles2_ = nullptr;
    int64_t cap2_ = 0;
    std::vector<GemmTile> h_tiles2_;
    uint32_t* d_dec_nv_ = nullptr;
    uint16_t* d_dec_m8_ = nullptr;
    uint16_t* d_dec_nv4_ = nullptr;
    struct ScaledTab {
        uint16_t* d_tab = nullptr;   // [experts][4096]
        float* d_outer = nullptr;    // [experts]
        std::vector<float> outer;    // the scale values of the tables
        uint32_t* d_pairs = nullptr; // pair tables of the 16-row kernel (scaled_pairs), all experts
        int32_t* d_bias = nullptr;   // [experts]
    };
    std::unordered_map<const uint8_t*, ScaledTab> scaled_;
};

}  // namespace mx
