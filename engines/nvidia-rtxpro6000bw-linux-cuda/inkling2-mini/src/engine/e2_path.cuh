// Launch code of node E2 (kernels/fast_gemm_rowsp.cuh) and of node H1b (kernels/fast_gemm_rowsq.cuh): tables,
// switch, counters. Include this file in a CUDA translation unit; src/engine/fast_path.cuh includes it and
// FastPath::expert asks E2Path::form (before it makes the row tiles) and E2Path::run for each NVFP4 call that the
// engine rule gave to k_nvr (hook lines with the mark "E2 hook").
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "engine/e2_plan.hpp"
#include "kernels/fast_gemm_rowsp.cuh"
#include "kernels/fast_gemm_rowsq.cuh"

namespace mx {

class E2Path {
public:
    E2Switch sw;
    E2Counters cnt;
    bool stats = false;    // MX_FAST_STATS=1: print the counters when the object is destroyed
    // The engine sets this before each expert call: true for a call of a prefill chunk (not a round). The kernel
    // benchmark does not set it, so its calls run the present kernels.
    bool chunk = false;
    const char* last_name = "";

    E2Path() : sw(read_e2_switches([](const char* n) { return static_cast<const char*>(std::getenv(n)); })) {
        const char* s = std::getenv("MX_FAST_STATS");
        stats = s && s[0] == '1' && s[1] == 0;
    }
    explicit E2Path(const E2Switch& s) : sw(s) {}
    E2Path(const E2Path&) = delete;
    E2Path& operator=(const E2Path&) = delete;
    ~E2Path() {
        if (stats) std::fprintf(stderr, "%s\n", e2_counters_json(sw, cnt).c_str());
        for (auto& kv : tabs_)
            if (kv.second.d_mag) cudaFree(kv.second.d_mag);
    }

    // The table of the expert matrices at `w` (k_make_mag8), made at the first call for these weights and when the
    // outer scales changed: one launch for the list of the block scale codes in use (sc: [experts, scales_per_expert]
    // on the device), one launch for the table and its sign check, one copy of the count to the host. nvs: the
    // tables of single values of the same matrices and outer scales (FastPath::scaled_tables). Returns nullptr when
    // the table did not pass the check. The engine can call this at load time, so that no chunk makes a table.
    const uint8_t* table(const uint8_t* w, const uint8_t* sc, const float* outer, int experts, int64_t scales_per_expert, const uint16_t* nvs) {
        Tab& t = tabs_[w];
        const size_t n = static_cast<size_t>(experts);
        if (t.d_mag && t.outer.size() == n && std::memcmp(t.outer.data(), outer, n * sizeof(float)) == 0) return t.ok ? t.d_mag : nullptr;
        if (t.d_mag) cudaFree(t.d_mag);
        t.d_mag = nullptr;
        t.ok = false;
        void* a = nullptr;
        void* b = nullptr;
        const size_t used_bytes = n * mxf::kE2CodeWords * sizeof(uint32_t) + sizeof(unsigned);   // the lists, then the count
        if (cudaMalloc(&a, n * mxf::kMag8ExpertBytes) != cudaSuccess || cudaMalloc(&b, used_bytes) != cudaSuccess)
            throw std::runtime_error("E2Path: cudaMalloc of the table failed");
        t.d_mag = static_cast<uint8_t*>(a);
        uint32_t* const d_used = static_cast<uint32_t*>(b);
        unsigned* const d_bad = static_cast<unsigned*>(d_used + n * mxf::kE2CodeWords);
        unsigned bad = 1;
        if (cudaMemset(b, 0, used_bytes) != cudaSuccess) throw std::runtime_error("E2Path: cudaMemset failed");
        mxf::k_e2_codes<<<dim3(static_cast<unsigned>(e2_code_blocks(scales_per_expert, mxf::kE2CodeStrip)), static_cast<unsigned>(experts)), 256>>>(
            sc, scales_per_expert, d_used);
        mxf::k_make_mag8<<<dim3(1, static_cast<unsigned>(experts)), 256>>>(nvs, d_used, t.d_mag, d_bad);
        if (cudaMemcpy(&bad, d_bad, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("E2Path: the table kernels failed");
        cudaFree(b);
        t.outer.assign(outer, outer + n);
        t.ok = bad == 0;
        cnt.tables++;
        cnt.table_bytes += n * mxf::kMag8ExpertBytes;
        if (!t.ok) cnt.tables_bad++;
        return t.ok ? t.d_mag : nullptr;
    }

    // Node H1b. The form of k_nvq (1..3) for one NVFP4 expert call with `rows` sorted rows of `experts_used` experts
    // that the engine rule gave to the k_nvr variant `nvr`, or 0. The caller asks BEFORE it makes the row tiles:
    // for a form it makes row tiles of e2_form_rows(form) rows (the grid columns are those of the variant) and gives
    // the form to run(). 0: the caller makes the tiles of the variant, as without this node. A form is given only
    // when each condition of run() holds and the table passed its check, so run() then launches the kernel of the
    // form; the reason of a 0 is counted (q_skip_*, or by run()).
    int form(int nvr, bool scale_in_weight, const mxf::FastGemmArgs& a, int64_t rows, int64_t experts_used, const uint8_t* w, const uint8_t* sc,
             const float* outer, int experts, int64_t scales_per_expert, const uint16_t* nvs) {
        const bool inw = scale_in_weight && a.use_scale == 0 && nvs != nullptr;
        q_mag_ = nullptr;
        const int f = e2_q_count(cnt, e2_q_form(sw, chunk, nvr, inw, a.N, a.K, rows, experts_used));
        if (f == 0) return 0;
        q_mag_ = table(w, sc, outer, experts, scales_per_expert, nvs);
        return q_mag_ ? f : 0;   // no table: run() counts skip_table and the present kernel runs the call
    }

    // One NVFP4 expert call that the engine rule gave to the k_nvr variant `nvr` with the grid `grid` and the tile
    // list `tiles` (row tiles of nvr_rows(kNvr[nvr]) rows; the tile scale is 1). Returns true when a kernel of this
    // node was launched; false: the caller launches k_nvr (the reason is counted).
    // q_form: the value that form() gave for this call (1..3: the tiles have e2_form_rows(q_form) rows).
    bool run(int nvr, bool scale_in_weight, dim3 grid, const mxf::FastGemmArgs& a, const GemmTile* tiles, const uint8_t* w, const uint8_t* sc,
             const float* outer, int experts, int64_t scales_per_expert, const uint16_t* nvs, int q_form = 0) {
        const bool inw = scale_in_weight && a.use_scale == 0 && nvs != nullptr;   // the kernels have no output scale
        int d = q_form > 0 ? e2_form_kernel(q_form) : e2_decide(sw, chunk, nvr, inw, true);
        const uint8_t* mag = q_form > 0 ? q_mag_ : nullptr;
        if (d >= 0 && q_form <= 0) {
            mag = table(w, sc, outer, experts, scales_per_expert, nvs);
            d = e2_decide(sw, chunk, nvr, inw, mag != nullptr);
        }
        if (!e2_count(cnt, d)) return false;
        const mxf::NvpArgs q{a, mag};
        const unsigned threads = static_cast<unsigned>(e2_kernel_threads(d));
        switch (d) {
            case kE2R4K64: mxf::k_nvp<4, 8, 2, 64><<<grid, threads>>>(q, tiles); break;
            case kE2R2K128: mxf::k_nvp<2, 8, 2, 128><<<grid, threads>>>(q, tiles); break;
            case kE2Q8: mxf::k_nvq<8, 8, 2, 64, 2><<<grid, threads>>>(q, tiles); break;
            case kE2Q8W4: mxf::k_nvq<8, 4, 4, 64, 2><<<grid, threads>>>(q, tiles); break;
            default: mxf::k_nvq<4, 8, 2, 64, 3><<<grid, threads>>>(q, tiles); break;   // kE2Q4M3
        }
        last_name = e2_kernel_name(d);
        return true;
    }

private:
    struct Tab {
        uint8_t* d_mag = nullptr;    // [experts][256][16]
        std::vector<float> outer;    // the scale values of the table
        bool ok = false;             // the sign check passed
    };
    std::unordered_map<const uint8_t*, Tab> tabs_;
    const uint8_t* q_mag_ = nullptr;   // the table of the call that form() gave a form
};

}  // namespace mx
