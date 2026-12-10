// Launch code of the native path of the expert GEMMs (node X1; kernels/native_nvfp4.cuh, docs/NATIVE_PATH.md).
// The path changes the output against the BF16 path. The engine uses it only with MX_NATIVE=1 (default off).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "engine/native_path.hpp"
#include "kernels/native_nvfp4.cuh"

namespace mxn {

template <int WC, int CT, int MT, int U>
inline void launch_nvn_k(const NvnArgs& a, const mx::GemmTile* tiles, int ntiles) {
    const dim3 grid(static_cast<unsigned>((a.N + 8 * CT * WC - 1) / (8 * CT * WC)), static_cast<unsigned>(ntiles));
    k_nvn<WC, CT, MT, U><<<grid, 32 * WC>>>(a, tiles);
}
template <int WC, int CT, int MT>
inline void launch_nvs_k(const NvnArgs& a, const mx::GemmTile* tiles, int ntiles) {
    const dim3 grid(static_cast<unsigned>((a.N + 8 * CT * WC - 1) / (8 * CT * WC)), static_cast<unsigned>(ntiles));
    k_nvs<WC, CT, MT><<<grid, 32 * WC>>>(a, tiles);
}
template <int WC, int CT, int MT>
inline void launch_nvp_k(const NvnArgs& a, const mx::GemmTile* tiles, int ntiles) {
    const dim3 grid(static_cast<unsigned>((a.N + 8 * CT * WC - 1) / (8 * CT * WC)), static_cast<unsigned>(ntiles));
    k_nvp<WC, CT, MT><<<grid, 32 * WC>>>(a, tiles);
}
template <int WC, int CT, int MT>
inline void launch_nvsp_k(const NvnArgs& a, const mx::GemmTile* tiles, int ntiles) {
    const dim3 grid(static_cast<unsigned>((a.N + 8 * CT * WC - 1) / (8 * CT * WC)), static_cast<unsigned>(ntiles));
    k_nvsp<WC, CT, MT><<<grid, 32 * WC>>>(a, tiles);
}
// Returns false (nothing is launched) when the variant cannot run the shape (nvn_shape_ok).
inline bool launch_nvn(int v, const NvnArgs& a, const mx::GemmTile* tiles, int ntiles) {
    if (!nvn_shape_ok(v, a.N, a.K)) return false;
    switch (v) {
        case 0: launch_nvn_k<4, 4, 1, 2>(a, tiles, ntiles); return true;
        case 1: launch_nvn_k<8, 2, 1, 2>(a, tiles, ntiles); return true;
        case 2: launch_nvn_k<4, 2, 1, 3>(a, tiles, ntiles); return true;
        case 3: launch_nvn_k<8, 4, 1, 1>(a, tiles, ntiles); return true;
        case 4: launch_nvn_k<4, 2, 2, 2>(a, tiles, ntiles); return true;
        case 5: launch_nvn_k<4, 2, 4, 1>(a, tiles, ntiles); return true;
        case 6: launch_nvn_k<8, 2, 4, 1>(a, tiles, ntiles); return true;
        case 7: launch_nvn_k<4, 4, 2, 1>(a, tiles, ntiles); return true;
        case 8: launch_nvn_k<4, 1, 8, 1>(a, tiles, ntiles); return true;
        case 9: launch_nvn_k<8, 1, 4, 2>(a, tiles, ntiles); return true;
        case 10: launch_nvs_k<8, 2, 1>(a, tiles, ntiles); return true;
        case 11: launch_nvs_k<4, 4, 1>(a, tiles, ntiles); return true;
        case 12: launch_nvs_k<8, 2, 4>(a, tiles, ntiles); return true;
        case 13: launch_nvs_k<4, 2, 4>(a, tiles, ntiles); return true;
        case 14: launch_nvs_k<8, 1, 4>(a, tiles, ntiles); return true;
        case 15: launch_nvs_k<4, 2, 8>(a, tiles, ntiles); return true;
        case 16: launch_nvs_k<8, 2, 2>(a, tiles, ntiles); return true;
        case 17: launch_nvs_k<4, 4, 4>(a, tiles, ntiles); return true;
        case 18: launch_nvp_k<8, 2, 4>(a, tiles, ntiles); return true;
        case 19: launch_nvp_k<8, 2, 2>(a, tiles, ntiles); return true;
        case 20: launch_nvp_k<4, 4, 4>(a, tiles, ntiles); return true;
        case 21: launch_nvp_k<8, 4, 4>(a, tiles, ntiles); return true;
        case 22: launch_nvp_k<8, 2, 8>(a, tiles, ntiles); return true;
        case 23: launch_nvp_k<4, 2, 4>(a, tiles, ntiles); return true;
        case 24: launch_nvp_k<8, 4, 2>(a, tiles, ntiles); return true;
        case 25: launch_nvsp_k<8, 2, 1>(a, tiles, ntiles); return true;
        case 26: launch_nvsp_k<8, 2, 2>(a, tiles, ntiles); return true;
        case 27: launch_nvsp_k<8, 2, 4>(a, tiles, ntiles); return true;
        case 28: launch_nvsp_k<4, 4, 1>(a, tiles, ntiles); return true;
        default: return false;
    }
}
static_assert(kNvnCount == 29, "launch_nvn lists each variant");

// Scratch and launches of the native path for one engine. Not thread-safe.
struct NativePath {
    int force = -1;              // >= 0: variant of kNvn for each call; -1: rule[class of the call]
    int rule[kNvnClasses] = {kNvnRule[0], kNvnRule[1], kNvnRule[2], kNvnRule[3]};
    int last_variant = -1;
    uint64_t calls_nv = 0, calls_mx = 0, launches = 0;

    ~NativePath() { release(); }
    NativePath() = default;
    NativePath(const NativePath&) = delete;
    NativePath& operator=(const NativePath&) = delete;

    // max_rows: largest number of activation rows of one GEMM (token rows * 8); K <= max_k.
    void init(int64_t max_rows, int max_k) {
        if (max_rows <= cap_rows && max_k <= cap_k) return;
        release();
        cap_rows = max_rows;
        cap_k = max_k;
        q = static_cast<uint8_t*>(dev(static_cast<size_t>(max_rows) * (max_k / 2)));
        qs = static_cast<uint8_t*>(dev(static_cast<size_t>(max_rows) * (max_k / 16)));
        amax = static_cast<float*>(dev(static_cast<size_t>(max_rows) * 4));
        mxs = static_cast<uint16_t*>(dev(static_cast<size_t>(max_rows) * max_k * 2));
        d_tiles = static_cast<mx::GemmTile*>(dev(static_cast<size_t>(max_rows + 256) * sizeof(mx::GemmTile)));
    }

    // Quantises a_rows BF16 rows (launch 1) and runs the grouped GEMM on the row tiles of offs (launch 2).
    // rowidx: nullptr, or the activation row of each sorted output row. scale: outer scale of each expert
    // (amax / denominator). Returns the number of launches.
    int expert_nvfp4(const uint16_t* A, int64_t a_stride, int64_t a_rows, const int32_t* rowidx, const uint8_t* w, const uint8_t* sc,
                     const std::vector<int32_t>& offs, const float* scale, int N, int K, uint16_t* C, int64_t c_stride) {
        if (a_rows > cap_rows || K > cap_k || K % 64 != 0 || K / 16 > kNvqThreads || K > 2304) throw std::invalid_argument("NativePath::expert_nvfp4: shape");
        quantise(A, a_stride, a_rows, K);
        const int64_t R = offs.back();
        int used = 0;
        for (size_t e = 0; e + 1 < offs.size(); ++e) used += offs[e + 1] > offs[e] ? 1 : 0;
        int v = force >= 0 ? force : rule[nvn_class(R, used, K)];
        if (!nvn_shape_ok(v, N, K)) v = kNvnFallback;   // a variant for one K only: the direct kernel runs the call
        make_native_tiles(offs, scale, 16 * kNvn[v].mt, h_tiles);
        if (cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(mx::GemmTile), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("NativePath: copy of the tiles failed");
        const NvnArgs a{q, qs, amax, rowidx, w, sc, N, K, C, c_stride, kNvInvEncoder};
        launch_nvn(v, a, d_tiles, static_cast<int>(h_tiles.size()));
        last_variant = v;
        ++calls_nv;
        launches += 2;
        return 2;
    }
    // Only the quantisation launch (benchmark: the two parts are also timed alone).
    void quantise(const uint16_t* A, int64_t a_stride, int64_t a_rows, int K) {
        const NvqArgs qa{A, a_stride, K, q, qs, amax};
        k_nvq<<<static_cast<unsigned>(a_rows), kNvqThreads>>>(qa);
    }
    // Only the GEMM launch on the rows that quantise() made (benchmark).
    // Returns false when the variant cannot run the shape.
    bool gemm_only(int v, const int32_t* rowidx, const uint8_t* w, const uint8_t* sc, const std::vector<int32_t>& offs, const float* scale, int N,
                   int K, uint16_t* C, int64_t c_stride) {
        if (!nvn_shape_ok(v, N, K)) return false;
        make_native_tiles(offs, scale, 16 * kNvn[v].mt, h_tiles);
        if (cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(mx::GemmTile), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("NativePath: copy of the tiles failed");
        const NvnArgs a{q, qs, amax, rowidx, w, sc, N, K, C, c_stride, kNvInvEncoder};
        return launch_nvn(v, a, d_tiles, static_cast<int>(h_tiles.size()));
    }
    // MXFP8 layers: the activations with the MXFP8 quantisation as BF16 rows (stride K). One launch. The caller
    // runs the BF16 kernel on the returned rows.
    const uint16_t* quant_mxfp8(const uint16_t* A, int64_t a_stride, int64_t a_rows, int K) {
        if (a_rows > cap_rows || K > cap_k || K % 32 != 0) throw std::invalid_argument("NativePath::quant_mxfp8: shape");
        const int64_t blocks = a_rows * (K / 32);
        k_mxq<<<static_cast<unsigned>((blocks + 255) / 256), 256>>>(A, a_stride, mxs, K, a_rows, K);
        ++calls_mx;
        ++launches;
        return mxs;
    }

    uint8_t *q = nullptr, *qs = nullptr;
    float* amax = nullptr;
    uint16_t* mxs = nullptr;
    mx::GemmTile* d_tiles = nullptr;
    std::vector<mx::GemmTile> h_tiles;

private:
    int64_t cap_rows = 0;
    int cap_k = 0;
    static void* dev(size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes ? bytes : 1) != cudaSuccess) throw std::runtime_error("NativePath: cudaMalloc failed");
        return p;
    }
    void release() {
        for (void* p : {static_cast<void*>(q), static_cast<void*>(qs), static_cast<void*>(amax), static_cast<void*>(mxs), static_cast<void*>(d_tiles)})
            if (p) cudaFree(p);
        q = qs = nullptr;
        amax = nullptr;
        mxs = nullptr;
        d_tiles = nullptr;
        cap_rows = 0;
        cap_k = 0;
    }
};

}  // namespace mxn
