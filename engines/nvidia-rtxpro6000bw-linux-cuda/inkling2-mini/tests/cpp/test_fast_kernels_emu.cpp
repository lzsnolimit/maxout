// Host test of the GEMM kernels with a CUDA emulation (tests/cpp/cuda_emu.hpp): the fast kernel
// (kernels/fast_kernels.cuh) against the reference kernels (kernels/ref_kernels.cuh) and against a plain host sum,
// for dense BF16 weights and for grouped NVFP4 and MXFP8 expert weights, in both CTA shapes.
// What this test can show: the index maps, the staging, the decode, the tile plan and the output map of the
// kernels are correct, and each output value gets the same instruction groups in the same order as in the
// reference kernel. What it cannot show: the bits of the real tensor-core instruction, shared-memory and
// compiler behaviour of the device. The card check is tools/mx_bench_kernels.
#include <cuda_runtime.h>   // tests/cpp/emu/cuda_runtime.h: the emulation

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "cache/kv_ring.hpp"
#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "engine/fast_plan.hpp"
#include "mini_test.hpp"

// The kernel headers hold one PTX statement, in mxk::mma_bf16:
//     asm volatile("mma.sync..." : "=f"(d0), ... : "r"(a0), ..., "f"(c[3]));
// These two macros turn it into a call of the emulated instruction with the local names of that function.
// All standard headers that the kernel headers include are included above.
// MX_EMU: kernels/fast_gemm_v2.cuh then uses host functions with the meaning of cp.async and ldmatrix.
#define MX_EMU 1
#define asm
#define volatile(...) mx_emu::mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c)
#include "kernels/ref_kernels.cuh"
#include "kernels/fast_kernels.cuh"
#include "kernels/fast_gemm_v2.cuh"
#include "kernels/fast_gemm_rows16.cuh"
#include "kernels/fast_gemm_rowsl.cuh"
#include "kernels/fast_gemm_rowsn.cuh"
#include "kernels/fast_gemm_cw.cuh"
#undef volatile
#undef asm

using namespace mx;

namespace {

uint64_t g_seed = 0x2545F4914F6CDD1Dull;
uint32_t rnd32() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(g_seed >> 32);
}
// A BF16 value in about [-2, 2], with some exact zeros and negative zeros.
uint16_t rnd_bf16() {
    const uint32_t r = rnd32();
    if (r % 37 == 0) return 0x0000u;
    if (r % 41 == 0) return 0x8000u;
    return f32_to_bf16((static_cast<float>(r >> 8) / 8388608.0f - 1.0f) * 2.0f);
}

// The model sum of one output value: one accumulator, k ascending (the order that the emulated instruction
// uses inside a group, and the groups in ascending order).
float model_dot(const uint16_t* a, const uint16_t* w, int K) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc = mx_emu::dot_step(acc, bf16_to_f32(a[k]), bf16_to_f32(w[k]));
    return acc;
}

template <int FMT>
void launch_fast(int shape_id, dim3 grid, const mxf::FastGemmArgs& a, const GemmTile* tiles) {
    if (shape_id == kShapeWide) mx_emu::launch(grid, 32 * kFastWarps, [&] { mxf::k_fast_gemm<FMT, 1, 8, 1, 4, 32>(a, tiles); });
    else mx_emu::launch(grid, 32 * kFastWarps, [&] { mxf::k_fast_gemm<FMT, 2, 4, 2, 2, 64>(a, tiles); });
}

int g_v2_dense_runs = 0, g_v2_expert_runs = 0, g_v2_scaled_runs = 0, g_nv16_runs = 0;

// The 16-row NVFP4 kernel, the variants of mx::kNv16 (launch_nv16 of src/engine/fast_path.cuh).
template <int WC, int CT, int KC, int OPT = 0>
bool run_nv16(dim3 grid, const mxf::Nv16Args& a, const GemmTile* tiles) {
    if (a.g.K % KC != 0) return false;
    mx_emu::launch(grid, 32 * WC, [&] { mxf::k_nv16<WC, CT, KC, OPT>(a, tiles); });
    return true;
}
bool launch_nv16_emu(int v, dim3 grid, const mxf::Nv16Args& a, const GemmTile* tiles) {
    switch (v) {
        case 0: return run_nv16<8, 2, 128>(grid, a, tiles);
        case 1: return run_nv16<4, 2, 128>(grid, a, tiles);
        case 2: return run_nv16<8, 4, 128>(grid, a, tiles);
        case 3: return run_nv16<4, 4, 128>(grid, a, tiles);
        case 4: return run_nv16<2, 4, 128>(grid, a, tiles);
        case 5: return run_nv16<8, 2, 64>(grid, a, tiles);
        case 6: return run_nv16<1, 4, 128>(grid, a, tiles);
        case 7: return run_nv16<8, 1, 128>(grid, a, tiles);
        case 8: return run_nv16<8, 2, 128, 1>(grid, a, tiles);
        case 9: return run_nv16<8, 2, 128, 2>(grid, a, tiles);
        case 10: return run_nv16<8, 2, 128, 3>(grid, a, tiles);
        case 11: return run_nv16<8, 4, 128, 3>(grid, a, tiles);
        case 12: return run_nv16<4, 2, 128, 3>(grid, a, tiles);
        case 13: return run_nv16<8, 1, 128, 3>(grid, a, tiles);
        case 14: return run_nv16<8, 2, 128, 4>(grid, a, tiles);
        case 15: return run_nv16<8, 2, 128, 5>(grid, a, tiles);
        case 16: return run_nv16<4, 2, 128, 4>(grid, a, tiles);
        case 17: return run_nv16<8, 4, 128, 4>(grid, a, tiles);
        case 18: return run_nv16<4, 4, 128, 4>(grid, a, tiles);
        case 19: return run_nv16<8, 1, 128, 4>(grid, a, tiles);
        case 20: return run_nv16<8, 1, 128, 5>(grid, a, tiles);
        case 21: return run_nv16<8, 4, 128, 5>(grid, a, tiles);
        default: return false;
    }
}

// Node N6: the 16-row NVFP4 kernel with line bursts, the variants of mx::kNvl (launch_nvl of
// src/engine/fast_path.cuh).
int g_nvl_runs = 0;
bool g_nvl_only = false;   // expert_case: only the reference kernels, version 1 and k_nvl (the cases with many K steps)
template <int WC, int CT, int LB, int LF>
bool run_nvl(dim3 grid, const mxf::Nv16Args& a, const GemmTile* tiles) {
    if (a.g.K % kNvlKc != 0) return false;
    mx_emu::launch(grid, 32 * WC, [&] { mxf::k_nvl<WC, CT, LB, LF>(a, tiles); });
    return true;
}
bool launch_nvl_emu(int v, dim3 grid, const mxf::Nv16Args& a, const GemmTile* tiles) {
    switch (v) {
        case 0: return run_nvl<8, 2, 1, 0>(grid, a, tiles);
        case 1: return run_nvl<8, 2, 2, 0>(grid, a, tiles);
        case 2: return run_nvl<8, 2, 1, 1>(grid, a, tiles);
        case 3: return run_nvl<8, 2, 2, 1>(grid, a, tiles);
        case 4: return run_nvl<8, 2, 2, 2>(grid, a, tiles);
        case 5: return run_nvl<8, 1, 2, 1>(grid, a, tiles);
        case 6: return run_nvl<8, 1, 2, 2>(grid, a, tiles);
        case 7: return run_nvl<4, 2, 2, 1>(grid, a, tiles);
        case 8: return run_nvl<4, 2, 2, 2>(grid, a, tiles);
        case 9: return run_nvl<4, 4, 2, 2>(grid, a, tiles);
        case 10: return run_nvl<8, 2, 2, 3>(grid, a, tiles);
        case 11: return run_nvl<8, 1, 2, 3>(grid, a, tiles);
        case 12: return run_nvl<4, 2, 2, 3>(grid, a, tiles);
        case 13: return run_nvl<4, 4, 2, 3>(grid, a, tiles);
        default: return false;
    }
}

// Node N5: the NVFP4 kernel with row tiles of 16 RT rows, the variants of mx::kNvr (launch_nvr of
// src/engine/fast_path.cuh), and the dense kernel with copy warps, the variants of mx::kDenseCw (launch_cw).
int g_nvr_runs = 0, g_cw_runs = 0;
template <int RT, int WC, int CT, int KC, int OPT = 0>
bool run_nvr(dim3 grid, const mxf::Nv16Args& a, const GemmTile* tiles) {
    if (a.g.K % KC != 0) return false;
    mx_emu::launch(grid, 32 * WC, [&] { mxf::k_nvr<RT, WC, CT, KC, OPT>(a, tiles); });
    return true;
}
bool launch_nvr_emu(int v, dim3 grid, const mxf::Nv16Args& a, const GemmTile* tiles) {
    switch (v) {
        case 0: return run_nvr<1, 8, 2, 128, 0>(grid, a, tiles);
        case 1: return run_nvr<1, 8, 2, 128, 1>(grid, a, tiles);
        case 2: return run_nvr<1, 8, 2, 128, 2>(grid, a, tiles);
        case 3: return run_nvr<1, 8, 2, 128, 3>(grid, a, tiles);
        case 4: return run_nvr<2, 8, 2, 128, 0>(grid, a, tiles);
        case 5: return run_nvr<4, 8, 2, 128, 0>(grid, a, tiles);
        case 6: return run_nvr<4, 8, 1, 128, 0>(grid, a, tiles);
        case 7: return run_nvr<8, 8, 1, 128, 0>(grid, a, tiles);
        case 8: return run_nvr<4, 8, 2, 64, 0>(grid, a, tiles);
        case 9: return run_nvr<8, 8, 2, 64, 0>(grid, a, tiles);
        case 10: return run_nvr<2, 8, 2, 128, 1>(grid, a, tiles);
        case 11: return run_nvr<4, 8, 2, 128, 1>(grid, a, tiles);
        case 12: return run_nvr<2, 4, 2, 128, 0>(grid, a, tiles);
        case 13: return run_nvr<4, 4, 2, 128, 0>(grid, a, tiles);
        case 14: return run_nvr<8, 8, 2, 128, 0>(grid, a, tiles);
        case 15: return run_nvr<2, 8, 2, 128, 2>(grid, a, tiles);
        case 16: return run_nvr<8, 8, 1, 64, 0>(grid, a, tiles);
        case 17: return run_nvr<4, 8, 1, 64, 0>(grid, a, tiles);
        case 18: return run_nvr<4, 8, 2, 128, 4>(grid, a, tiles);
        case 19: return run_nvr<8, 8, 2, 128, 4>(grid, a, tiles);
        case 20: return run_nvr<8, 8, 2, 64, 4>(grid, a, tiles);
        case 21: return run_nvr<2, 8, 2, 128, 4>(grid, a, tiles);
        case 22: return run_nvr<1, 8, 2, 128, 8>(grid, a, tiles);
        case 23: return run_nvr<1, 8, 2, 128, 9>(grid, a, tiles);
        case 24: return run_nvr<1, 8, 2, 128, 16>(grid, a, tiles);
        case 25: return run_nvr<1, 8, 2, 128, 32>(grid, a, tiles);
        case 26: return run_nvr<2, 4, 2, 128, 8>(grid, a, tiles);
        case 27: return run_nvr<4, 8, 2, 64, 8>(grid, a, tiles);
        case 28: return run_nvr<4, 8, 2, 128, 8>(grid, a, tiles);
        case 29: return run_nvr<8, 8, 2, 64, 8>(grid, a, tiles);
        case 30: return run_nvr<4, 4, 2, 128, 8>(grid, a, tiles);
        case 31: return run_nvr<2, 8, 2, 128, 8>(grid, a, tiles);
        case 32: return run_nvr<8, 8, 2, 128, 8>(grid, a, tiles);
        case 33: return run_nvr<4, 8, 2, 64, 9>(grid, a, tiles);
        case 34: return run_nvr<4, 8, 2, 64, 1>(grid, a, tiles);
        case 35: return run_nvr<4, 8, 2, 64, 4>(grid, a, tiles);
        case 36: return run_nvr<4, 8, 2, 64, 5>(grid, a, tiles);
        case 37: return run_nvr<2, 8, 2, 128, 5>(grid, a, tiles);
        case 38: return run_nvr<4, 8, 2, 64, 64>(grid, a, tiles);
        case 39: return run_nvr<4, 8, 2, 64, 69>(grid, a, tiles);
        case 40: return run_nvr<4, 8, 2, 128, 68>(grid, a, tiles);
        case 41: return run_nvr<8, 8, 2, 128, 68>(grid, a, tiles);
        case 42: return run_nvr<2, 8, 2, 128, 68>(grid, a, tiles);
        case 43: return run_nvr<1, 8, 2, 128, 65>(grid, a, tiles);
        case 44: return run_nvr<4, 8, 4, 64, 5>(grid, a, tiles);
        case 45: return run_nvr<2, 8, 4, 64, 5>(grid, a, tiles);
        case 46: return run_nvr<2, 8, 4, 128, 5>(grid, a, tiles);
        default: return false;
    }
}
template <int WR, int WC, int RT, int CT, int KC, int ST, int CW>
bool run_cw(dim3 grid, const mxf::Gemm2Args& a) {
    if (a.g.K % KC != 0) return false;
    mx_emu::launch(grid, 32 * (WR * WC + CW), [&] { mxf::k_gemm2cw<WR, WC, RT, CT, KC, ST, CW>(a); });
    return true;
}
bool launch_cw_emu(int v, dim3 grid, const mxf::Gemm2Args& a) {
    switch (v) {
        case 0: return run_cw<2, 3, 4, 4, 32, 2, 2>(grid, a);
        case 1: return run_cw<2, 4, 4, 4, 32, 2, 2>(grid, a);
        case 2: return run_cw<2, 4, 4, 4, 32, 2, 1>(grid, a);
        case 3: return run_cw<2, 3, 4, 4, 32, 2, 1>(grid, a);
        case 4: return run_cw<2, 4, 4, 4, 32, 2, 4>(grid, a);
        case 5: return run_cw<2, 2, 4, 4, 32, 2, 2>(grid, a);
        default: return false;
    }
}

// Version 2 kernel, run one CTA after the other. Template arguments as in src/engine/fast_path.cuh.
template <int FMT, int WR, int WC, int RT, int CT, int KC, int ST, int OPT>
void run_k2(dim3 grid, const mxf::Gemm2Args& a, const GemmTile* tiles) {
    mx_emu::launch(grid, 32 * WR * WC, [&] { mxf::k_gemm2<FMT, WR, WC, RT, CT, KC, ST, OPT>(a, tiles); });
}
// The dense variants of mx::kDense2 that this test runs (v), and the expert variants of mx::kExpert2.
bool launch_dense2_emu(int v, dim3 grid, const mxf::Gemm2Args& a) {
    constexpr int F = mxf::kFmtBf16;
    switch (v) {
        case 0: run_k2<F, 1, 8, 1, 2, 32, 4, 0>(grid, a, nullptr); return true;
        case 1: run_k2<F, 2, 4, 2, 2, 32, 4, 0>(grid, a, nullptr); return true;
        case 2: run_k2<F, 2, 4, 4, 4, 32, 2, 0>(grid, a, nullptr); return true;
        case 5: run_k2<F, 2, 4, 4, 4, 32, 4, 1>(grid, a, nullptr); return true;
        case 8: run_k2<F, 1, 1, 1, 2, 32, 16, 1>(grid, a, nullptr); return true;
        case 12: run_k2<F, 4, 4, 2, 4, 32, 3, 1>(grid, a, nullptr); return true;
        case 15: run_k2<F, 2, 4, 2, 2, 64, 4, 1>(grid, a, nullptr); return true;
        case 18: run_k2<F, 2, 4, 4, 4, 32, 2, 5>(grid, a, nullptr); return true;
        case 20: run_k2<F, 2, 4, 2, 2, 32, 2, 5>(grid, a, nullptr); return true;
        case 21: run_k2<F, 1, 8, 1, 2, 32, 4, 5>(grid, a, nullptr); return true;
        case 22: run_k2<F, 1, 1, 1, 2, 32, 16, 5>(grid, a, nullptr); return true;
        case 23: run_k2<F, 2, 4, 2, 2, 64, 2, 5>(grid, a, nullptr); return true;
        case 24: run_k2<F, 1, 8, 1, 2, 64, 2, 5>(grid, a, nullptr); return true;
        case 26: run_k2<F, 2, 4, 1, 2, 32, 4, 5>(grid, a, nullptr); return true;
        case 27: run_k2<F, 1, 2, 1, 2, 32, 8, 5>(grid, a, nullptr); return true;
        case 28: run_k2<F, 2, 4, 4, 4, 32, 1, 13>(grid, a, nullptr); return true;
        case 31: run_k2<F, 2, 4, 2, 2, 64, 1, 13>(grid, a, nullptr); return true;
        case 33: run_k2<F, 2, 4, 1, 2, 32, 1, 13>(grid, a, nullptr); return true;
        default: return false;
    }
}
template <int F>
bool launch_expert2_emu(int v, dim3 grid, const mxf::Gemm2Args& a, const GemmTile* tiles) {
    switch (v) {
        case 0: run_k2<F, 2, 4, 4, 4, 32, 2, 0>(grid, a, tiles); return true;
        case 3: run_k2<F, 2, 4, 4, 4, 32, 4, 3>(grid, a, tiles); return true;
        case 5: run_k2<F, 4, 4, 4, 2, 32, 3, 3>(grid, a, tiles); return true;
        case 7: run_k2<F, 2, 4, 4, 4, 64, 3, 3>(grid, a, tiles); return true;
        case 9: run_k2<F, 2, 4, 4, 2, 32, 2, 3 | (8 << 4)>(grid, a, tiles); return true;
        case 13: run_k2<F, 2, 4, 4, 4, 32, 2, 7>(grid, a, tiles); return true;
        case 14: run_k2<F, 2, 4, 4, 2, 32, 2, 7 | (8 << 4)>(grid, a, tiles); return true;
        case 15: run_k2<F, 2, 4, 4, 4, 64, 2, 7>(grid, a, tiles); return true;
        case 16: run_k2<F, 2, 4, 2, 2, 32, 2, 7 | (4 << 4)>(grid, a, tiles); return true;
        case 18: run_k2<F, 2, 4, 4, 4, 32, 1, 15>(grid, a, tiles); return true;
        case 20: run_k2<F, 2, 4, 2, 2, 32, 1, 15>(grid, a, tiles); return true;
        case 21: run_k2<F, 2, 4, 4, 4, 64, 1, 15>(grid, a, tiles); return true;
        case 22: if (a.g.K % 128 != 0) return false; run_k2<F, 2, 4, 2, 2, 128, 1, 15>(grid, a, tiles); return true;
        case 23: if (a.g.K % 128 != 0) return false; run_k2<F, 2, 4, 4, 4, 128, 1, 15>(grid, a, tiles); return true;
        case 24: run_k2<F, 2, 4, 2, 2, 64, 2, 7 | (4 << 4)>(grid, a, tiles); return true;
        case 25: run_k2<F, 1, 8, 1, 2, 64, 2, 7 | (4 << 4)>(grid, a, tiles); return true;
        case 26: if (a.g.K % 128 != 0) return false; run_k2<F, 1, 8, 1, 2, 128, 1, 15>(grid, a, tiles); return true;
        case 27: if (a.g.K % 128 != 0) return false; run_k2<F, 1, 4, 1, 2, 128, 1, 15>(grid, a, tiles); return true;
        case 28: if (a.g.K % 128 != 0) return false; run_k2<F, 2, 4, 1, 2, 128, 1, 15>(grid, a, tiles); return true;
        case 29: run_k2<F, 2, 4, 4, 4, 32, 2, 5>(grid, a, tiles); return true;
        case 30: run_k2<F, 2, 4, 2, 2, 64, 2, 5 | (4 << 4)>(grid, a, tiles); return true;
        case 31: if (a.g.K % 128 != 0) return false; run_k2<F, 2, 4, 2, 2, 128, 1, 13>(grid, a, tiles); return true;
        case 32: if (a.g.K % 128 != 0) return false; run_k2<F, 2, 4, 4, 4, 128, 1, 13>(grid, a, tiles); return true;
        case 33: run_k2<F, 2, 4, 4, 4, 32, 2, 5 | 256>(grid, a, tiles); return true;
        case 34: run_k2<F, 2, 4, 2, 2, 64, 2, 5 | (4 << 4) | 256>(grid, a, tiles); return true;
        case 35: run_k2<F, 2, 4, 4, 4, 32, 2, 7 | 256>(grid, a, tiles); return true;
        case 36: if (a.g.K % 128 != 0) return false; run_k2<F, 2, 4, 2, 2, 128, 1, 15 | 256>(grid, a, tiles); return true;
        default: return false;
    }
}
dim3 fast2_grid(const Fast2Variant& v, int N, int row_tiles) {
    return dim3(static_cast<unsigned>((N + v.cols - 1) / v.cols), static_cast<unsigned>(row_tiles));
}

dim3 fast_grid(int shape_id, int N, int row_tiles) {
    const FastShape sh = fast_shape(shape_id);
    return dim3(static_cast<unsigned>((N + sh.cols - 1) / sh.cols), static_cast<unsigned>(row_tiles));
}

// Dense GEMM: reference kernel, fast kernel in the given shape, and the model, for BF16 and FP32 outputs.
void dense_case(int M, int N, int K, int a_stride, bool with_rowidx, int shape_id) {
    const int a_rows = M + 3;
    std::vector<uint16_t> A(static_cast<size_t>(a_rows) * a_stride), W(static_cast<size_t>(N) * K);
    for (auto& x : A) x = rnd_bf16();
    for (auto& x : W) x = rnd_bf16();
    std::vector<int32_t> idx(static_cast<size_t>(M));
    for (int r = 0; r < M; ++r) idx[static_cast<size_t>(r)] = static_cast<int32_t>((r * 7 + 2) % a_rows);
    const int32_t* rowidx = with_rowidx ? idx.data() : nullptr;
    CHECK(fast_shape_ok(M, N, K));
    CHECK(fast_align_ok(reinterpret_cast<uintptr_t>(A.data()), a_stride, reinterpret_cast<uintptr_t>(W.data()), static_cast<int64_t>(K) * 2));
    const int c_stride = N + 5;   // a wider output row: the kernels must not write the 5 more values
    for (int out_bf16 = 0; out_bf16 < 2; ++out_bf16) {
        const size_t elems = static_cast<size_t>(M) * c_stride;
        const size_t esize = out_bf16 ? 2 : 4;
        std::vector<uint8_t> c_ref(elems * esize, 0xAB), c_fast(elems * esize, 0xAB), c_model(elems * esize, 0xAB);
        // Reference launch, as RefEngine::Impl::gemm does it.
        const mxk::GemmArgs p{A.data(), a_stride, rowidx, W.data(), M, N, K, c_ref.data(), c_stride, out_bf16, 0, 1.0f};
        const int warps = 4, cols = MXK_GEMM_COLS * warps;
        mx_emu::launch(dim3(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>((M + 15) / 16)), 32 * warps,
                       [&] { mxk::k_gemm_mma(p); });
        // Fast launch, as FastPath::dense does it (the shape is forced here).
        const mxf::FastGemmArgs a{A.data(), a_stride, rowidx, W.data(), nullptr, M, N, K, c_fast.data(), c_stride, out_bf16, 0};
        const FastShape sh = fast_shape(shape_id);
        launch_fast<mxf::kFmtBf16>(shape_id, fast_grid(shape_id, N, (M + sh.rows - 1) / sh.rows), a, nullptr);
        for (int r = 0; r < M; ++r) {
            const uint16_t* arow = A.data() + static_cast<size_t>(rowidx ? rowidx[r] : r) * a_stride;
            for (int n = 0; n < N; ++n) {
                const float v = model_dot(arow, W.data() + static_cast<size_t>(n) * K, K);
                const size_t o = static_cast<size_t>(r) * c_stride + n;
                if (out_bf16) {
                    const uint16_t h = f32_to_bf16(v);
                    std::memcpy(&c_model[o * 2], &h, 2);
                } else {
                    std::memcpy(&c_model[o * 4], &v, 4);
                }
            }
        }
        CHECK(c_fast == c_ref);
        CHECK(c_ref == c_model);
        CHECK(c_fast == c_model);
        // Version 2, the variants of launch_dense2_emu (FastPath::dense with a fixed variant).
        for (int v2 = 0; v2 < kDense2Count; ++v2) {
            std::vector<uint8_t> c_v2(elems * esize, 0xAB);
            mxf::FastGemmArgs a2 = a;
            a2.C = c_v2.data();
            const dim3 grid = fast2_grid(kDense2[v2], N, (M + kDense2[v2].rows - 1) / kDense2[v2].rows);
            if (!launch_dense2_emu(v2, grid, mxf::Gemm2Args{a2, nullptr, nullptr, nullptr})) continue;
            CHECK(c_v2 == c_ref);
            ++g_v2_dense_runs;
        }
        // Node N5: the kernel with copy warps, each variant of mx::kDenseCw (FastPath::dense with force_cw).
        for (int v = 0; v < kDenseCwCount; ++v) {
            std::vector<uint8_t> c_cw(elems * esize, 0xAB);
            mxf::FastGemmArgs a2 = a;
            a2.C = c_cw.data();
            const dim3 grid(static_cast<unsigned>((N + cw_cols(kDenseCw[v]) - 1) / cw_cols(kDenseCw[v])),
                            static_cast<unsigned>((M + cw_rows(kDenseCw[v]) - 1) / cw_rows(kDenseCw[v])));
            CHECK(launch_cw_emu(v, grid, mxf::Gemm2Args{a2, nullptr, nullptr, nullptr}));
            CHECK(c_cw == c_ref);
            ++g_cw_runs;
        }
    }
}

// Flat rows (token * topk + slot) with the given number of rows per expert, in a mixed order.
std::vector<int32_t> ids_with_counts(const std::vector<int>& counts) {
    std::vector<int32_t> ids;
    for (size_t e = 0; e < counts.size(); ++e)
        for (int i = 0; i < counts[e]; ++i) ids.push_back(static_cast<int32_t>(e));
    for (size_t i = ids.size(); i > 1; --i) std::swap(ids[i - 1], ids[rnd32() % i]);
    return ids;
}

// Grouped expert GEMM: the reference kernels (dequantise to a scratch, k_gemm_group with 16-row tiles) against
// the fast kernel (decode in the kernel, wide and square tiles) and against the model.
// gate_up: the rows read the token rows through rowtok (as the gate and up projection); else row r reads A row r.
void expert_case(bool mxfp8, const std::vector<int>& counts, int topk, int N, int K, bool gate_up) {
    const int E = static_cast<int>(counts.size());
    const std::vector<int32_t> ids = ids_with_counts(counts);
    const int R = static_cast<int>(ids.size());
    CHECK(R % topk == 0);
    const int tokens = R / topk;
    ExpertRows rows;
    sort_rows_by_expert(ids.data(), tokens, topk, E, rows);
    // Stored weights and block scales of all experts.
    const int row_bytes = mxfp8 ? K : K / 2, scale_per_row = mxfp8 ? K / 32 : K / 16;
    std::vector<uint8_t> w(static_cast<size_t>(E) * N * row_bytes), sc(static_cast<size_t>(E) * N * scale_per_row);
    for (auto& b : w) {
        b = static_cast<uint8_t>(rnd32());
        if (mxfp8 && (b & 0x7f) == 0x7f) b = 0x3a;   // no NaN code
    }
    for (auto& b : sc) b = mxfp8 ? static_cast<uint8_t>(113 + rnd32() % 5) : static_cast<uint8_t>(0x08 + rnd32() % 0x68);
    std::vector<float> outer(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) outer[static_cast<size_t>(e)] = 0.001f * static_cast<float>(e + 3);
    const float* scale = mxfp8 ? nullptr : outer.data();   // the engine uses the outer scale for NVFP4 only
    // Activations.
    const int a_stride = K + (gate_up ? 8 : 0);
    const int a_rows = gate_up ? tokens : R;
    std::vector<uint16_t> A(static_cast<size_t>(a_rows) * a_stride);
    for (auto& x : A) x = rnd_bf16();
    const int32_t* rowidx = gate_up ? rows.rowtok.data() : nullptr;
    const int c_stride = N;
    std::vector<uint16_t> c_ref(static_cast<size_t>(R) * c_stride, 0xABCD), c_fast(c_ref), c_model(c_ref);

    // Reference: RefEngine::Impl::plan_tiles, dequant and gemm_group.
    std::vector<GemmTile> tiles;
    std::vector<int32_t> slot_expert;
    const int slots = make_tiles(rows.offs, scale, tiles, slot_expert);
    std::vector<uint16_t> wscratch(static_cast<size_t>(slots) * N * K);
    unsigned inexact = 0;
    if (mxfp8) {
        const int64_t per = static_cast<int64_t>(N) * K;
        mx_emu::launch_serial(dim3(static_cast<unsigned>((per + 255) / 256), static_cast<unsigned>(slots)), 256,
                              [&] { mxk::k_dequant_mxfp8(w.data(), sc.data(), slot_expert.data(), wscratch.data(), N, K, &inexact); });
    } else {
        const int64_t per = static_cast<int64_t>(N) * (K / 2);
        mx_emu::launch_serial(dim3(static_cast<unsigned>((per + 255) / 256), static_cast<unsigned>(slots)), 256,
                              [&] { mxk::k_dequant_nvfp4(w.data(), sc.data(), slot_expert.data(), wscratch.data(), N, K); });
    }
    CHECK(inexact == 0);
    {
        const mxk::GemmArgs p{A.data(), a_stride, rowidx, wscratch.data(), 0, N, K, c_ref.data(), c_stride, 1, scale ? 1 : 0, 1.0f};
        const int warps = 4, cols = MXK_GEMM_COLS * warps;
        mx_emu::launch(dim3(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>(tiles.size())), 32 * warps,
                       [&] { mxk::k_gemm_group(p, tiles.data()); });
    }
    // Fast: FastPath::expert.
    CHECK(fast_shape_ok(R, N, K));
    CHECK(fast_align_ok(reinterpret_cast<uintptr_t>(A.data()), a_stride, reinterpret_cast<uintptr_t>(w.data()), row_bytes));
    FastTiles ft;
    make_fast_tiles(rows.offs, scale, ft);
    const mxf::FastGemmArgs a{A.data(), a_stride, rowidx, w.data(), sc.data(), 0, N, K, c_fast.data(), c_stride, 1, scale ? 1 : 0};
    for (int s = 0; s < kShapeCount; ++s) {
        if (ft.shape[s].empty()) continue;
        const dim3 grid = fast_grid(s, N, static_cast<int>(ft.shape[s].size()));
        if (mxfp8) launch_fast<mxf::kFmtMxfp8>(s, grid, a, ft.shape[s].data());
        else launch_fast<mxf::kFmtNvfp4>(s, grid, a, ft.shape[s].data());
    }
    // Model: decoded weights of the expert of each sorted row.
    std::vector<uint16_t> wrow(static_cast<size_t>(K));
    for (int e = 0; e < E; ++e) {
        for (int n = 0; n < N; ++n) {
            const size_t wr = static_cast<size_t>(e) * N + n;
            for (int k = 0; k < K; ++k) {
                const float v = mxfp8 ? mxfp8_value(w[wr * row_bytes + k], sc[wr * scale_per_row + k / 32])
                                      : nvfp4_inner(w[wr * row_bytes + k / 2], static_cast<uint32_t>(k & 1), sc[wr * scale_per_row + k / 16]);
                wrow[static_cast<size_t>(k)] = f32_to_bf16(v);
            }
            for (int r = rows.offs[static_cast<size_t>(e)]; r < rows.offs[static_cast<size_t>(e) + 1]; ++r) {
                const uint16_t* arow = A.data() + static_cast<size_t>(rowidx ? rowidx[r] : r) * a_stride;
                float v = model_dot(arow, wrow.data(), K);
                if (scale) v = v * scale[e];
                c_model[static_cast<size_t>(r) * c_stride + n] = f32_to_bf16(v);
            }
        }
    }
    CHECK(c_fast == c_ref);
    CHECK(c_ref == c_model);
    CHECK(c_fast == c_model);
    // Version 2 (FastPath::expert with MX_FAST_IMPL=2): decode tables, row tiles of up to 128 rows, big shape.
    if (fast2_scale_ok(reinterpret_cast<uintptr_t>(sc.data()), scale_per_row)) {
        static std::vector<uint32_t> dec_nv;
        static std::vector<uint16_t> dec_m8, dec_nv4;
        if (dec_nv.empty()) {
            dec_nv.assign(mxf::kDecTableEntries, 0xdeadbeefu);
            dec_m8.assign(mxf::kDecTableEntries, 0xdeadu);
            dec_nv4.assign(mxf::kDecNibbleEntries, 0xdeadu);
            mx_emu::launch_serial(dim3(mxf::kDecTableEntries / 256), 256, [&] { mxf::k_make_dec_tables(dec_nv.data(), dec_m8.data(), dec_nv4.data()); });
        }
        for (int v2 = 0; v2 < kExpert2Count && !g_nvl_only; ++v2) {
            std::vector<GemmTile> t2;
            const int used = make_row_tiles(rows.offs, scale, kExpert2[v2].rows, t2);
            int want_used = 0;
            size_t want_tiles = 0;
            for (int c : counts) {
                want_used += c > 0 ? 1 : 0;
                want_tiles += static_cast<size_t>((c + kExpert2[v2].rows - 1) / kExpert2[v2].rows);
            }
            CHECK(used == want_used);
            CHECK(t2.size() == want_tiles);
            CHECK(static_cast<int64_t>(t2.size()) <= max_row_tiles(R, E, kExpert2MinTileRows));
            std::vector<uint16_t> c_v2(static_cast<size_t>(R) * c_stride, 0xABCD);
            mxf::FastGemmArgs a2 = a;
            a2.C = c_v2.data();
            const mxf::Gemm2Args g2{a2, dec_nv.data(), dec_m8.data(), dec_nv4.data()};
            const dim3 grid = fast2_grid(kExpert2[v2], N, static_cast<int>(t2.size()));
            const bool ran = mxfp8 ? launch_expert2_emu<mxf::kFmtMxfp8>(v2, grid, g2, t2.data()) : launch_expert2_emu<mxf::kFmtNvfp4>(v2, grid, g2, t2.data());
            if (!ran) continue;
            CHECK(c_v2 == c_ref);
            ++g_v2_expert_runs;
        }
        // NVFP4 with the outer scale inside the weight (FastPath::expert with scale_in_weight): the reference is
        // k_dequant_nvfp4_scaled and k_gemm_group without the output scale (RefEngine::Impl::plan_tiles, dequant
        // and gemm_group for the definitions hf and bf16); the model rounds inner value * scale to BF16.
        if (!mxfp8) {
            std::vector<float> slot_scale(static_cast<size_t>(slots));
            for (int s = 0; s < slots; ++s) slot_scale[static_cast<size_t>(s)] = outer[static_cast<size_t>(slot_expert[static_cast<size_t>(s)])];
            const int64_t per = static_cast<int64_t>(N) * (K / 2);
            mx_emu::launch_serial(dim3(static_cast<unsigned>((per + 255) / 256), static_cast<unsigned>(slots)), 256, [&] {
                mxk::k_dequant_nvfp4_scaled(w.data(), sc.data(), slot_expert.data(), slot_scale.data(), wscratch.data(), N, K);
            });
            std::vector<uint16_t> c_ref_s(static_cast<size_t>(R) * c_stride, 0xABCD), c_model_s(c_ref_s);
            const mxk::GemmArgs p{A.data(), a_stride, rowidx, wscratch.data(), 0, N, K, c_ref_s.data(), c_stride, 1, 0, 1.0f};
            const int warps = 4, cols = MXK_GEMM_COLS * warps;
            mx_emu::launch(dim3(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>(tiles.size())), 32 * warps,
                           [&] { mxk::k_gemm_group(p, tiles.data()); });
            for (int e = 0; e < E; ++e) {
                for (int n = 0; n < N; ++n) {
                    const size_t wr = static_cast<size_t>(e) * N + n;
                    for (int k = 0; k < K; ++k)
                        wrow[static_cast<size_t>(k)] = f32_to_bf16(
                            nvfp4_inner(w[wr * row_bytes + k / 2], static_cast<uint32_t>(k & 1), sc[wr * scale_per_row + k / 16]) * outer[static_cast<size_t>(e)]);
                    for (int r = rows.offs[static_cast<size_t>(e)]; r < rows.offs[static_cast<size_t>(e) + 1]; ++r) {
                        const uint16_t* arow = A.data() + static_cast<size_t>(rowidx ? rowidx[r] : r) * a_stride;
                        c_model_s[static_cast<size_t>(r) * c_stride + n] = f32_to_bf16(model_dot(arow, wrow.data(), K));
                    }
                }
            }
            CHECK(c_ref_s == c_model_s);
            CHECK(c_ref_s != c_ref);   // the two definitions give different bits in these cases
            std::vector<uint16_t> dec_nvs(static_cast<size_t>(E) * mxf::kDecNibbleEntries, 0xdeadu);
            mx_emu::launch_serial(dim3(mxf::kDecNibbleEntries / 256, static_cast<unsigned>(E)), 256,
                                  [&] { mxf::k_make_scaled_nv4(outer.data(), dec_nvs.data()); });
            for (int e = 0; e < E; ++e)
                for (int i = 0; i < mxf::kDecNibbleEntries; i += 37)
                    CHECK(dec_nvs[static_cast<size_t>(e) * mxf::kDecNibbleEntries + i] ==
                          f32_to_bf16(nvfp4_inner(static_cast<uint8_t>((i & 15) << 4), 1, static_cast<uint8_t>(i >> 4)) * outer[static_cast<size_t>(e)]));
            // The 16-row kernel (FastPath::expert, 16-row tiles): definition `exact` with the pair table of
            // k_make_dec_tables, and the outer scale inside the weight with the pair tables of the experts
            // (FastPath::scaled_pairs: code range of each expert, k_make_scaled_pairs).
            const size_t per_e = static_cast<size_t>(N) * scale_per_row;
            std::vector<int32_t> lo_off(2 * static_cast<size_t>(E)), codes(static_cast<size_t>(E)), bias(static_cast<size_t>(E));
            int32_t total = 0, max_codes = 1;
            for (int e = 0; e < E; ++e) {
                int lo = 255, hi = 0;
                for (size_t i = 0; i < per_e; ++i) {
                    lo = std::min<int>(lo, sc[static_cast<size_t>(e) * per_e + i]);
                    hi = std::max<int>(hi, sc[static_cast<size_t>(e) * per_e + i]);
                }
                codes[static_cast<size_t>(e)] = hi - lo + 1;
                lo_off[2 * static_cast<size_t>(e)] = lo;
                lo_off[2 * static_cast<size_t>(e) + 1] = total;
                bias[static_cast<size_t>(e)] = total - (lo << 8);
                total += codes[static_cast<size_t>(e)] * 256;
                max_codes = std::max(max_codes, codes[static_cast<size_t>(e)]);
            }
            std::vector<uint32_t> pairs(static_cast<size_t>(total), 0xdeadbeefu);
            mx_emu::launch_serial(dim3(static_cast<unsigned>(max_codes), static_cast<unsigned>(E)), 256,
                                  [&] { mxf::k_make_scaled_pairs(outer.data(), lo_off.data(), codes.data(), pairs.data()); });
            for (uint32_t x : pairs) CHECK(x != 0xdeadbeefu || total == 0);
            for (int v2 = 0; v2 < kExpert2Count && !g_nvl_only; ++v2) {
                if (!expert2_scaled_ok(v2)) continue;
                std::vector<GemmTile> t2;
                make_row_tiles(rows.offs, nullptr, kExpert2[v2].rows, t2);
                std::vector<uint16_t> c_v2(static_cast<size_t>(R) * c_stride, 0xABCD);
                mxf::FastGemmArgs a2 = a;
                a2.C = c_v2.data();
                a2.use_scale = 0;
                const bool up = expert2_uses_pairs(v2);
                const mxf::Gemm2Args g2{a2, up ? pairs.data() : dec_nv.data(), dec_m8.data(), dec_nv4.data(), up ? nullptr : dec_nvs.data(), up ? bias.data() : nullptr};
                if (!launch_expert2_emu<mxf::kFmtNvfp4>(v2, fast2_grid(kExpert2[v2], N, static_cast<int>(t2.size())), g2, t2.data())) continue;
                CHECK(c_v2 == c_ref_s);
                ++g_v2_scaled_runs;
            }
            std::vector<GemmTile> t16, t16s;
            make_row_tiles(rows.offs, scale, 16, t16);
            make_row_tiles(rows.offs, nullptr, 16, t16s);
            CHECK(static_cast<int64_t>(t16.size()) == count_row_tiles(rows.offs, 16));
            for (int v = 0; v < kNv16Count && !g_nvl_only; ++v) {
                const dim3 grid(static_cast<unsigned>((N + nv16_cols(kNv16[v]) - 1) / nv16_cols(kNv16[v])), static_cast<unsigned>(t16.size()));
                for (int inw = 0; inw < 2; ++inw) {
                    std::vector<uint16_t> c16(static_cast<size_t>(R) * c_stride, 0xABCD);
                    mxf::FastGemmArgs a2 = a;
                    a2.C = c16.data();
                    a2.use_scale = inw ? 0 : 1;
                    const mxf::Nv16Args q{a2, inw ? pairs.data() : dec_nv.data(), inw ? bias.data() : nullptr, dec_nv4.data(), inw ? dec_nvs.data() : nullptr};
                    if (!launch_nv16_emu(v, grid, q, inw ? t16s.data() : t16.data())) continue;
                    CHECK(c16 == (inw ? c_ref_s : c_ref));
                    ++g_nv16_runs;
                }
            }
            // Node N6: the 16-row kernel with line bursts (FastPath::expert with MX_FAST_NVL or force_nvl), each
            // variant of mx::kNvl, both weight definitions, the 16-row tiles of k_nv16.
            for (int v = 0; v < kNvlCount; ++v) {
                const dim3 grid(static_cast<unsigned>((N + nvl_cols(kNvl[v]) - 1) / nvl_cols(kNvl[v])), static_cast<unsigned>(t16.size()));
                for (int inw = 0; inw < 2; ++inw) {
                    std::vector<uint16_t> cl(static_cast<size_t>(R) * c_stride, 0xABCD);
                    mxf::FastGemmArgs a2 = a;
                    a2.C = cl.data();
                    a2.use_scale = inw ? 0 : 1;
                    const mxf::Nv16Args q{a2, nullptr, nullptr, dec_nv4.data(), inw ? dec_nvs.data() : nullptr};
                    if (!launch_nvl_emu(v, grid, q, inw ? t16s.data() : t16.data())) continue;
                    CHECK(cl == (inw ? c_ref_s : c_ref));
                    ++g_nvl_runs;
                }
            }
            // Node N5: the kernel with row tiles of 16 RT rows (FastPath::expert with the map of MX_FAST_NVR or
            // force_nvr), each variant of mx::kNvr, both weight definitions, tiles of up to 16 RT rows.
            for (int v = 0; v < kNvrCount && !g_nvl_only; ++v) {
                std::vector<GemmTile> tr, trs;
                make_row_tiles(rows.offs, scale, nvr_rows(kNvr[v]), tr);
                make_row_tiles(rows.offs, nullptr, nvr_rows(kNvr[v]), trs);
                CHECK(static_cast<int64_t>(tr.size()) == count_row_tiles(rows.offs, nvr_rows(kNvr[v])));
                CHECK(static_cast<int64_t>(tr.size()) <= max_row_tiles(R, E, kExpert2MinTileRows));
                const dim3 grid(static_cast<unsigned>((N + nvr_cols(kNvr[v]) - 1) / nvr_cols(kNvr[v])), static_cast<unsigned>(tr.size()));
                for (int inw = 0; inw < 2; ++inw) {
                    std::vector<uint16_t> cr(static_cast<size_t>(R) * c_stride, 0xABCD);
                    mxf::FastGemmArgs a2 = a;
                    a2.C = cr.data();
                    a2.use_scale = inw ? 0 : 1;
                    const mxf::Nv16Args q{a2, nullptr, nullptr, dec_nv4.data(), inw ? dec_nvs.data() : nullptr};
                    if (!launch_nvr_emu(v, grid, q, inw ? trs.data() : tr.data())) continue;
                    CHECK(cr == (inw ? c_ref_s : c_ref));
                    ++g_nvr_runs;
                }
            }
        }
    }
    // The plan used both shapes when the counts ask for it.
    bool want_square = false, want_wide = false;
    for (int c : counts) {
        want_square = want_square || c > kFastWide.rows;
        want_wide = want_wide || (c > 0 && (c <= kFastWide.rows || (c % kFastSquare.rows >= 1 && c % kFastSquare.rows <= kFastWide.rows)));
    }
    CHECK(want_square == !ft.shape[kShapeSquare].empty());
    CHECK(want_wide == !ft.shape[kShapeWide].empty());
}

}  // namespace

int main(int, char**) {
    // The emulated instruction against the model, through the reference kernel alone: a sum that is sensitive to
    // the order (dense_case checks c_ref == c_model).
    // Dense: one row, a partial tile, more than one tile in each direction, columns that are not a multiple of 8.
    for (int shape = 0; shape < kShapeCount; ++shape) {
        dense_case(1, 24, 64, 64, false, shape);
        dense_case(16, 40, 128, 128, false, shape);
        dense_case(17, 300, 128, 136, true, shape);
        dense_case(70, 67, 192, 192, false, shape);
    }
    dense_case(130, 130, 64, 64, true, kShapeSquare);
    // Experts: 0, 1, 16, 17, 70 and 81 rows per expert; N is not a multiple of the tile widths.
    for (int mxfp8 = 0; mxfp8 < 2; ++mxfp8) {
        expert_case(mxfp8 != 0, {0, 1, 16, 17, 70, 0, 16}, 2, 72, 128, true);
        expert_case(mxfp8 != 0, {81, 3, 0, 64}, 4, 264, 64, false);
        expert_case(mxfp8 != 0, {5, 2, 9}, 8, 40, 192, true);      // wide tiles only
        expert_case(mxfp8 != 0, {33, 47}, 8, 16, 64, false);       // square tiles only
        expert_case(mxfp8 != 0, {140, 3, 0, 129}, 4, 136, 256, true);   // version 2: more than one tile of 128 rows
        expert_case(mxfp8 != 0, {130, 30}, 8, 24, 128, false);
        expert_case(mxfp8 != 0, {300, 4, 0, 16}, 4, 40, 128, true);   // one expert with 300 rows: 19 tiles of 16 rows
    }
    // Version 2: 18 dense variants in each of the 9 dense cases and both output types; 12 expert variants for NVFP4
    // (all 6 cases) and for MXFP8 (the 3 cases where one scale row has a multiple of 4 bytes: K = 128 and 256);
    // one more variant in the same cases; 2 variants with a K step of 128 in the 3 cases with K = 128 and 256.
    CHECK(g_v2_dense_runs == 18 * 9 * 2);
    // Node N3: one more variant in all cases (25) and 3 more with a K step of 128 (26..28). With the outer scale
    // inside the weight (NVFP4 only): each of these variants.
    // Idea F: 5 more variants in all cases (29, 30, 33, 34, 35) and 3 more with a K step of 128 (31, 32, 36).
    CHECK(g_v2_expert_runs == 19 * (7 + 4) + 8 * (4 + 4));
    CHECK(g_v2_scaled_runs == 19 * 7 + 8 * 4);
    // The 16-row kernel: 21 variants with a K step of 128 in the 4 NVFP4 cases with K = 128 and 256, one variant
    // with a K step of 64 in all 7 cases; both weight definitions.
    CHECK(g_nv16_runs == 2 * (21 * 4 + 7));
    // Node N5. k_nvr: 31 variants with a K step of 128 in the 4 NVFP4 cases with K = 128 and 256, 13 variants with a
    // K step of 64 in all 7 cases; both weight definitions. The scale codes of the cases (8..111) are inside and
    // outside the code range of the table rows in shared memory (variants 22, 23, 26..33). k_gemm2cw: each of the 6 variants in the 9 dense cases
    // and both output types.
    // Node N6: 3 more variants (44..46, 4 column tiles for each warp): two with a K step of 64, one with 128.
    CHECK(g_nvr_runs == 2 * (32 * 4 + 15 * 7));
    static_assert(mxf::kNvrTabLo > 0x08 && mxf::kNvrTabLo + mxf::kNvrTabCodes > 0x6f && mxf::kNvrTabLo < 0x6f, "the cases have codes on both sides");
    CHECK(g_cw_runs == 6 * 9 * 2);
    // Node N6. k_nvl: each of the 14 variants in the 4 NVFP4 cases with K = 128 and 256, both weight definitions.
    CHECK(g_nvl_runs == 2 * 14 * 4);
    // More K steps than one burst, rows that start at each phase of a burst unit (K / 2 = 320, 576 and 1,152
    // stored bytes for each row), a last burst that is cut by the end of the row: NVFP4, K = 640, 1,152 and 2,304.
    g_nvl_only = true;
    expert_case(false, {3, 0, 17, 4}, 4, 40, 640, true);
    expert_case(false, {2, 16, 0, 6}, 2, 24, 1152, false);
    expert_case(false, {1, 3}, 2, 24, 2304, true);
    g_nvl_only = false;
    CHECK(g_nvl_runs == 2 * 14 * 7);
    // Review R1, finding N1: the copy ring of k_gemm2 holds 4 block scales for each K step. NVFP4 with a K step
    // of 128 in the ring is refused (static_assert with this function); the variants with plain loads are not.
    CHECK(mxf::gemm2_ring_scales_ok(mxf::kFmtNvfp4, 32, 7) && mxf::gemm2_ring_scales_ok(mxf::kFmtNvfp4, 64, 7));
    CHECK(!mxf::gemm2_ring_scales_ok(mxf::kFmtNvfp4, 128, 7) && !mxf::gemm2_ring_scales_ok(mxf::kFmtNvfp4, 128, 3 | (4 << 4)));
    CHECK(mxf::gemm2_ring_scales_ok(mxf::kFmtNvfp4, 128, 15) && mxf::gemm2_ring_scales_ok(mxf::kFmtNvfp4, 128, 13));
    CHECK(mxf::gemm2_ring_scales_ok(mxf::kFmtMxfp8, 128, 7) && mxf::gemm2_ring_scales_ok(mxf::kFmtMxfp8, 64, 7));
    CHECK(mxf::gemm2_ring_scales_ok(mxf::kFmtBf16, 128, 5));
    static_assert(!mxf::gemm2_ring_scales_ok(mxf::kFmtNvfp4, 128, 7), "the ring refuses NVFP4 with a K step of 128");
    std::printf("emulated warp instructions: %llu\n", static_cast<unsigned long long>(mx_emu::g_instructions));
    return test_result("test_fast_kernels_emu");
}
