// Node G1: device buffers, switch, counters and launch code of the device row plan of a round
// (src/engine/g1_plan.hpp, kernels/g1_route.cuh, docs/idea-log-G1.md). Include after src/engine/fast_path.cuh.
// MX_G1=0: off (the present path: the host plan). Not set or 1: on. MX_FAST_STATS=1: the counters are printed
// when the object is destroyed.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "engine/fast_path.cuh"
#include "engine/g1_plan.hpp"
#include "kernels/g1_route.cuh"

namespace mx {

class G1Path {
public:
    bool on = true;        // MX_G1
    bool stats = false;    // MX_FAST_STATS=1
    bool round = false;    // the round in work has the device plan (set by RefEngine::Impl::g1_round_begin)
    bool broken = false;   // an expert kernel could not start: off for the rest of the process
    int align = -1;        // address conditions of each layer: -1 not checked, 0 not met, 1 met
    G1Counters cnt;
    uint64_t taken[2] = {0, 0};   // device counters (plans, experts with rows) that BatchEngine::take_mean_experts read before

    G1Path() {
        const auto get = [](const char* n) { return static_cast<const char*>(std::getenv(n)); };
        on = read_switch(get, "MX_G1", true);
        stats = read_switch(get, "MX_FAST_STATS", false);
    }
    G1Path(const G1Path&) = delete;
    G1Path& operator=(const G1Path&) = delete;
    ~G1Path() {
        if (stats) std::fprintf(stderr, "%s\n", json().c_str());
        for (void* p : {static_cast<void*>(d_tiles_[0]), static_cast<void*>(d_tiles_[1]), static_cast<void*>(d_offs_), static_cast<void*>(d_stat_),
                        static_cast<void*>(d_scale_)})
            if (p) cudaFree(p);
    }

    // Device buffers for rounds of up to max_flat_rows flat rows (rows x 8). layers x 2 scale arrays for the tile
    // scale of the weight definition `exact`. About 12 KiB for 128 round rows, plus 4 B x layers x 2 x experts.
    void init(int64_t max_flat_rows, int experts, int layers) {
        if (max_flat_ > 0 || !on) return;
        if (max_flat_rows < 1 || experts < 1 || experts > kG1MaxExperts || layers < 1) return;   // the rounds then skip with the reason `shape`
        if (max_flat_rows > kG1MaxFlatRows) max_flat_rows = kG1MaxFlatRows;
        cap_ = g1_tile_cap(max_flat_rows, experts, 1);   // the largest list of any tile size
        experts_ = experts;
        layers_ = layers;
        d_tiles_[0] = dev_alloc<GemmTile>(static_cast<size_t>(cap_));
        d_tiles_[1] = dev_alloc<GemmTile>(static_cast<size_t>(cap_));
        d_offs_ = dev_alloc<int32_t>(static_cast<size_t>(experts) + 1);
        d_stat_ = dev_alloc<unsigned long long>(kG1StatCount);
        d_scale_ = dev_alloc<float>(static_cast<size_t>(layers) * 2 * static_cast<size_t>(experts));
        if (cudaMemset(d_stat_, 0, kG1StatCount * sizeof(unsigned long long)) != cudaSuccess) throw std::runtime_error("G1Path: clear of the counters failed");
        max_flat_ = max_flat_rows;
    }
    // The tile scales of one matrix set of a layer (which: 0 gate/up, 1 down; `exact` definition only).
    void set_scale(int layer, int which, const float* host) {
        if (max_flat_ == 0) return;
        if (cudaMemcpy(scale(layer, which), host, static_cast<size_t>(experts_) * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("G1Path: copy of the tile scales failed");
    }
    bool ready() const { return max_flat_ > 0; }
    int64_t max_flat_rows() const { return max_flat_; }
    float* scale(int layer, int which) const { return d_scale_ + (static_cast<size_t>(layer) * 2 + static_cast<size_t>(which)) * static_cast<size_t>(experts_); }
    const GemmTile* tiles(int which) const { return d_tiles_[which]; }

    // The plan kernel of one layer application. two_lists: the two GEMMs have different tile scales (scale_a and
    // scale_b; `exact`), else both read list 0 with the scale 1. count_only: the launch is inside a replayed graph.
    void plan(const int32_t* ids, int32_t* rowtok, int32_t* rowflat, int32_t* src2dst, int flat_rows, int topk, int tile_rows, bool two_lists,
              const float* scale_a, const float* scale_b, bool count_only) {
        cnt.plans++;
        if (count_only) return;
        mxg::G1PlanArgs a;
        a.ids = ids;
        a.rowtok = rowtok;
        a.rowflat = rowflat;
        a.src2dst = src2dst;
        a.offs = d_offs_;
        a.tiles_a = d_tiles_[0];
        a.scale_a = two_lists ? scale_a : nullptr;
        a.tiles_b = two_lists ? d_tiles_[1] : nullptr;
        a.scale_b = two_lists ? scale_b : nullptr;
        a.stat = d_stat_;
        a.rows = flat_rows;
        a.topk = topk;
        a.experts = experts_;
        a.tile_rows = tile_rows;
        a.cap = static_cast<int>(g1_tile_cap(flat_rows, experts_, tile_rows));
        if (flat_rows < 1 || flat_rows > max_flat_ || a.cap > cap_) throw std::runtime_error("G1Path: plan rows out of range");
        mxg::k_g1_plan<<<1, kG1PlanThreads>>>(a);
    }

    // One expert GEMM with the kernel `ch` and the fixed grid of a round with flat_rows flat rows. a: the arguments
    // of FastPath::expert (a.use_scale as there). which: tile list (0, or 1 for the second GEMM with two lists).
    // nvs_w, nvs_scale: NVFP4 with the outer scale inside the weight: the weights and the scale array of the
    // per-expert value tables (FastPath::scaled_tables), else nullptr. Returns false when the kernel did not start
    // (nothing is launched and nothing is counted). The counters of FastPath get what FastPath::expert counts.
    bool expert(FastPath& fp, const G1Choice& ch, bool mxfp8, const mxf::FastGemmArgs& a, int which, int flat_rows, const uint8_t* nvs_w,
                const float* nvs_scale, bool count_only) {
        const int k = mxfp8 ? kFastExpertMxfp8 : kFastExpertNvfp4;
        if (!count_only) {
            if (ch.kernel < 0 || ch.cols < 1 || ch.tile_rows < 1) return false;
            const GemmTile* tl = d_tiles_[which];
            const dim3 grid(static_cast<unsigned>((a.N + ch.cols - 1) / ch.cols), static_cast<unsigned>(g1_tile_cap(flat_rows, experts_, ch.tile_rows)));
            const uint16_t* nvs = (!mxfp8 && nvs_w) ? fp.scaled_tables(nvs_w, nvs_scale, experts_) : nullptr;
            bool ok = false;
            if (ch.kernel == kG1Nvl) ok = launch_nvl(ch.variant, grid, mxf::Nv16Args{a, nullptr, nullptr, fp.d_dec_nv4_, nvs}, tl, 0);
            else if (ch.kernel == kG1Nv16) ok = launch_nv16(ch.variant, grid, mxf::Nv16Args{a, nullptr, nullptr, fp.d_dec_nv4_, nvs}, tl, 0);
            else if (mxfp8) ok = launch_expert2<mxf::kFmtMxfp8>(ch.variant, grid, mxf::Gemm2Args{a, fp.d_dec_nv_, fp.d_dec_m8_, fp.d_dec_nv4_, nullptr, nullptr}, tl, 0);
            if (!ok) return false;
            fp.last_shape = ch.kernel == kG1Nvl ? kNvl[ch.variant].name : (ch.kernel == kG1Nv16 ? kNv16[ch.variant].name : kExpert2[ch.variant].name);
        }
        fp.cnt.calls[k]++;
        if (ch.kernel == kG1Nvl) fp.cnt.nvl_calls++;
        if (ch.kernel == kG1Nv16) fp.cnt.nv16_calls++;
        fp.cnt.launches2[k][ch.kernel == kG1Gemm2 ? fast2_class(kExpert2[ch.variant]) : kS2Wide]++;
        cnt.calls[mxfp8 ? 1 : 0]++;
        cnt.launches[ch.kernel]++;
        return true;
    }

    // True when FastPath has the tables that the kernels of node G1 read and no setting by hand.
    static bool fast_ready(const FastPath& fp) { return fp.d_dec_nv_ && fp.d_dec_m8_ && fp.d_dec_nv4_; }
    static bool fast_forced(const FastPath& fp) {
        return fp.route_dump_ != nullptr || fp.abl != 0 || fp.force_nv16 != -1 || fp.force_nvr != -1 || fp.force_nvl != -1;
    }

    // Reads the device counters (a device synchronisation; not inside a round).
    void read_device() {
        if (!d_stat_) return;
        unsigned long long h[kG1StatCount] = {};
        if (cudaMemcpy(h, d_stat_, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        for (int i = 0; i < kG1StatCount; ++i) cnt.dev[i] = h[i];
    }
    std::string json() {
        read_device();
        return g1_counters_json(on, cnt);
    }

private:
    template <class T>
    static T* dev_alloc(size_t n) {
        void* p = nullptr;
        if (cudaMalloc(&p, (n > 0 ? n : 1) * sizeof(T)) != cudaSuccess) throw std::runtime_error("G1Path: cudaMalloc failed");
        return static_cast<T*>(p);
    }
    GemmTile* d_tiles_[2] = {nullptr, nullptr};
    int32_t* d_offs_ = nullptr;
    unsigned long long* d_stat_ = nullptr;
    float* d_scale_ = nullptr;
    int64_t max_flat_ = 0, cap_ = 0;
    int experts_ = 0, layers_ = 0;
};

}  // namespace mx
