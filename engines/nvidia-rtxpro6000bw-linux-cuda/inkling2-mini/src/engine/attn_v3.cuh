// Launch code of definition 3 of the attention numerics (node A3; docs/ARCHITECTURE.md section 4.2). Include this
// file in a CUDA translation unit after kernels/ref_kernels.cuh and kernels/fast_nodes_attn.cuh. Rules:
// engine/attn_v3.hpp. Kernels: kernels/attn_v3.cuh (reference), kernels/fast_attn_v3.cuh (far keys of a chunk).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "engine/attn_v3.hpp"
#include "engine/fast_nodes_attn4.hpp"
#include "kernels/attn_v3.cuh"
#include "kernels/fast_attn_v3.cuh"

namespace mx {

// One launch of the far kernel with CTAs of 16 RT rows. A CTA needs more shared memory than the default limit of
// a kernel, so the limit of the kernel is set before its first launch.
template <int RT>
inline void attn_v3_far(const mxn::FastAttn4Args& p) {
    static bool limit_set = false;
    const int smem = attn4_smem(3, RT, kAv3Nbk);
    if (!limit_set) {
        if (cudaFuncSetAttribute(mxn::k_fast_attn_v3f<RT, kAv3Nbk>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
            throw std::runtime_error("attn_v3_far: shared memory limit of the kernel");
        limit_set = true;
    }
    const dim3 grid(static_cast<unsigned>(p.a.KH), static_cast<unsigned>(attn4_blocks(p.rows, RT)));
    mxn::k_fast_attn_v3f<RT, kAv3Nbk><<<grid, 96 * RT, static_cast<size_t>(smem)>>>(p);
}
// rt: 2, 3 or 6 (mx::attn_v3_rt). The output does not depend on rt.
inline void attn_v3_far_rt(const mxn::FastAttn4Args& p, int rt) {
    if (rt == 6) attn_v3_far<6>(p);
    else if (rt == 3) attn_v3_far<3>(p);
    else attn_v3_far<2>(p);
}

// The engine side of definition 3: the switch, the buffers of the far kernel, the counters, the compare mode.
// chunk(): the far kernel (when the chunk has far keys) and the tile kernel, or the reference kernel.
// An engine with another attention definition runs no function of this struct, and it holds no device memory
// before the first far launch.
struct AttnV3 {
    bool on;            // MX_A3
    bool stats, check;  // MX_FAST_STATS, MX_FAST_CHECK
    Av3Counters cnt;

    AttnV3() : on(read_a3_switch([](const char* n) { return static_cast<const char*>(std::getenv(n)); })), stats(flag("MX_FAST_STATS")), check(flag("MX_FAST_CHECK")) {}
    AttnV3(const AttnV3&) = delete;
    AttnV3& operator=(const AttnV3&) = delete;
    ~AttnV3() {
        if (stats && cnt.calls + cnt.round_calls > 0) {
            long long diffs = -1;
            unsigned int h = 0;
            if (d_diff_ && cudaMemcpy(&h, d_diff_, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess) diffs = h;
            else if (!d_diff_ && cnt.check_runs == 0) diffs = 0;
            std::fprintf(stderr, "%s\n", attn_v3_counters_json(on, cnt, diffs).c_str());
        }
        for (void* p : {static_cast<void*>(d_ms_), static_cast<void*>(d_oacc_), static_cast<void*>(d_chk_), static_cast<void*>(d_diff_)})
            if (p) cudaFree(p);
    }

    // The attention of one layer application of a chunk of T rows (replaces k_attn / k_attn_v2 of the other
    // definitions). fast_on: the fast attention kernels of the engine are on. Returns the number of launches.
    int chunk(const mxk::AttnArgs& a, int T, bool fast_on) {
        const dim3 grid(static_cast<unsigned>(a.H), static_cast<unsigned>(T));
        const mxk::Attn3Start none{nullptr, nullptr, 0};
        const bool heads_ok = a.KH >= 1 && a.H == mxn::kAttnGroupHeads * a.KH;
        const bool aligned = ((reinterpret_cast<uintptr_t>(a.kcache) | reinterpret_cast<uintptr_t>(a.vcache)) & 15u) == 0;
        const int why = attn_v3_far_skip(on, fast_on, a.window, a.extent, a.pos0, T, a.cap, heads_ok, aligned);
        const bool tile = on && fast_on && attn_v3_tile_ok(a.pos0, T, a.window, a.extent, a.cap, heads_ok);
        ++cnt.calls;
        if (why != kAv3Run) ++cnt.skip[why];
        if (!tile) {
            mxk::k_attn_v3<<<grid, 128>>>(a, none);
            ++cnt.launches;
            return 1;
        }
        const int64_t nfar = why == kAv3Run ? attn_v3_far_keys(a.pos0, a.window, a.extent) : 0;
        const dim3 tgrid(static_cast<unsigned>(a.KH), static_cast<unsigned>(attn_v3_tiles(T)));
        int launches = 1;
        if (nfar > 0) {
            reserve(T, a.H);
            const mxn::FastAttn4Args p{a, d_ms_, d_oacc_, T, static_cast<int>(nfar), 0};
            attn_v3_far_rt(p, attn_v3_rt(T));
            mxn::k_fast_attn_v3t<<<tgrid, 96>>>(p);
            ++cnt.far_calls;
            launches = 2;
        } else {
            mxn::k_fast_attn_v3t<<<tgrid, 96>>>(mxn::FastAttn4Args{a, nullptr, nullptr, T, 0, 0});
        }
        ++cnt.tile_calls;
        cnt.launches += static_cast<uint64_t>(launches);
        if (check) {
            // The reference kernel for all keys on the same input, and a device compare of the two outputs.
            reserve_check(T, a.H);
            mxk::AttnArgs b = a;
            b.out = d_chk_;
            mxk::k_attn_v3<<<grid, 128>>>(b, none);
            const int64_t elems = static_cast<int64_t>(T) * a.H * 128;
            const unsigned blocks = static_cast<unsigned>(elems / 4096 + 1 < 1024 ? elems / 4096 + 1 : 1024);
            mxn::k_cmp16<<<blocks, 256>>>(a.out, d_chk_, elems, d_diff_);
            ++cnt.check_runs;
        }
        return launches;
    }

    // The attention of one layer application of a round (decode round: row_j = nullptr; verify round: the index
    // of each row in its run). The reference kernel: a round has no fast kernel for definition 3 yet.
    int round(const mxk::AttnArgs& a, int rows, const int64_t* d_pos, const int64_t* d_off, const int32_t* d_rowj) {
        mxk::k_attn_v3_round<<<dim3(static_cast<unsigned>(a.H), static_cast<unsigned>(rows)), 128>>>(a, d_pos, d_off, d_rowj);
        ++cnt.round_calls;
        ++cnt.launches;
        return 1;
    }

private:
    static bool flag(const char* name) {
        const char* e = std::getenv(name);
        return e && e[0] == '1' && e[1] == 0;
    }
    static void* dev_alloc(size_t bytes) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes > 0 ? bytes : 1);
        if (e != cudaSuccess) throw std::runtime_error(std::string("cudaMalloc (attention definition 3, far buffers): ") + cudaGetErrorString(e));
        return p;
    }
    // The state buffers of the far kernel for a chunk of T rows: 2 + 128 floats per (row, head) (25 MiB for 2,048
    // rows and 24 heads). Made at the first far launch; made again when a later chunk has more rows (after all
    // launches that use the old buffers have ended).
    void reserve(int T, int H) {
        const int64_t need = static_cast<int64_t>(T) * H;
        if (need <= cap_rows_) return;
        if (d_ms_) {
            if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("attention definition 3: device error before the buffers grow");
            cudaFree(d_ms_);
            cudaFree(d_oacc_);
            d_ms_ = d_oacc_ = nullptr;
        }
        cap_rows_ = need;
        d_ms_ = static_cast<float*>(dev_alloc(static_cast<size_t>(need) * 2 * sizeof(float)));
        d_oacc_ = static_cast<float*>(dev_alloc(static_cast<size_t>(need) * 128 * sizeof(float)));
    }
    // The compare buffer and the device counter of MX_FAST_CHECK=1 (12 MiB for 2,048 rows and 24 heads).
    void reserve_check(int T, int H) {
        const int64_t need = static_cast<int64_t>(T) * H;
        if (!d_diff_) {
            d_diff_ = static_cast<unsigned int*>(dev_alloc(sizeof(unsigned int)));
            if (cudaMemset(d_diff_, 0, sizeof(unsigned int)) != cudaSuccess) throw std::runtime_error("attention definition 3: cudaMemset failed");
        }
        if (need <= chk_rows_) return;
        if (d_chk_) {
            if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("attention definition 3: device error before the buffers grow");
            cudaFree(d_chk_);
            d_chk_ = nullptr;
        }
        chk_rows_ = need;
        d_chk_ = static_cast<uint16_t*>(dev_alloc(static_cast<size_t>(need) * 128 * 2));
    }
    int64_t chk_rows_ = 0;
    int64_t cap_rows_ = 0;
    float *d_ms_ = nullptr, *d_oacc_ = nullptr;
    uint16_t* d_chk_ = nullptr;
    unsigned int* d_diff_ = nullptr;
};

}  // namespace mx
