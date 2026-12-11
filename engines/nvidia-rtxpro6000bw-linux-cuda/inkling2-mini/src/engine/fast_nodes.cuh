// Launch code of the fast node kernels (node P2): switches, conditions, counters, compare mode.
// Include this file in a CUDA translation unit after kernels/ref_kernels.cuh.
// Each function returns the number of kernel launches that it made. 0: the fast kernel did not run and the
// caller must run the reference kernel (the reason is counted).
// MX_FAST_CHECK=1: each fast kernel is compared with its reference kernel on the same input, on the device;
// the number of different output values is in the counter line (MX_FAST_STATS=1) and in check_diffs().
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "core/config.hpp"
#include "engine/fast_nodes.hpp"
#include "kernels/fast_nodes_attn.cuh"
#include "kernels/fast_nodes_attn2.cuh"
#include "kernels/fast_nodes_attn3.cuh"
#include "kernels/fast_nodes_attn3r.cuh"
#include "engine/fast_nodes_attn4.cuh"   // N7 hook
#include "engine/fast_nodes_attn5.cuh"   // N8 hook
#include "kernels/fast_nodes_elem.cuh"
#include "kernels/ref_kernels.cuh"

namespace mx {

class FastNodes {
public:
    NodeSwitches sw;
    NodeCounters cnt;

    FastNodes() : sw(read_node_switches([](const char* n) { return static_cast<const char*>(std::getenv(n)); })) {}
    explicit FastNodes(const NodeSwitches& s) : sw(s) {}
    FastNodes(const FastNodes&) = delete;
    FastNodes& operator=(const FastNodes&) = delete;
    ~FastNodes() {
        if (sw.stats) {
            uint64_t d[kNkCount] = {};
            const bool ok = check_diffs(d);
            std::fprintf(stderr, "%s\n", node_counters_json(sw, cnt, ok ? d : nullptr).c_str());
            std::fprintf(stderr, "%s\n", n8_counters_json(sw.n8, static_cast<int>(sw.n8_shape), n8cnt).c_str());   // N8 hook
        }
        if (d_diff_) cudaFree(d_diff_);
        if (d_rowmax_) cudaFree(d_rowmax_);
        if (d_oacc_) cudaFree(d_oacc_);   // N7 hook
        if (chk_) cudaFree(chk_);
        if (chk_state_) cudaFree(chk_state_);
    }

    // Buffers for chunks of up to max_rows rows. The compare buffers exist only with MX_FAST_CHECK=1.
    void init(int64_t max_rows) {
        max_rows_ = max_rows;
        d_diff_ = static_cast<unsigned int*>(dev_alloc(sizeof(unsigned int) * kNkCount));
        if (cudaMemset(d_diff_, 0, sizeof(unsigned int) * kNkCount) != cudaSuccess) throw std::runtime_error("FastNodes: cudaMemset failed");
        d_rowmax_ = static_cast<float*>(dev_alloc(2 * static_cast<size_t>(max_rows) * Model::kHeads * sizeof(float)));
        if (sw.check) {
            chk_elems_ = max_rows * kChkElemsPerRow;
            chk_ = static_cast<uint16_t*>(dev_alloc(static_cast<size_t>(chk_elems_) * 2));
            chk_state_ = static_cast<uint16_t*>(dev_alloc(3 * static_cast<size_t>(Model::kHidden) * 2));
        }
    }

    // MX_LOGIT_ROWS: rows of the logit buffer, and the device memory that it saves against the reference size.
    size_t logit_rows(int64_t max_chunk) const { return static_cast<size_t>(logit_rows_of(sw.logit_rows, max_chunk)); }
    double logit_saved_gib(int64_t max_chunk) const { return mx::logit_saved_gib(sw.logit_rows, max_chunk, Model::kVocabPadded); }

    // Values that were different in the compare runs, per kernel. False when there is no device counter.
    bool check_diffs(uint64_t* out) const {
        if (!d_diff_) return false;
        unsigned int h[kNkCount] = {};
        if (cudaMemcpy(h, d_diff_, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        for (int k = 0; k < kNkCount; ++k) out[k] = h[k];
        return true;
    }

    // Attention of one chunk (replaces k_attn). a: the arguments of the reference call; T: rows of the chunk.
    // One launch (fused kernel) or two launches (logits, values).
    int attn(const mxk::AttnArgs& a, int T) {
        const int k = kNkAttn;
        if (!sw.on[k]) return fallback(k, kNfSwitch);
        // A chunk below kAttnMinRows rows (a decode round) stays on the reference kernel: the logit kernel has
        // one lane per row.
        if (a.H != mxn::kAttnGroupHeads * a.KH || a.H != Model::kHeads || !key_runs_ok(a.pos0, T, a.window, a.cap) || a.maxkeys < 1 ||
            !d_rowmax_ || T > max_rows_ || T < kAttnMinRows)
            return fallback(k, kNfShape);
        if (!aligned16(a.q) || !aligned16(a.kc) || !aligned8(a.vc) || !aligned16(a.kcache) || !aligned8(a.vcache)) return fallback(k, kNfAlign);
        // The fused kernel (1 launch) also loads the values with 16-byte loads, and its logit regions (one per CTA)
        // must fit in the scratch of the reference path; else the two kernels of the first round run.
        const int rc = mxn::kA2Warps * static_cast<int>(sw.attn_rw);   // rows of one CTA
        const bool fused = sw.attn_fused && aligned16(a.vc) && aligned16(a.vcache) && attn2_scratch_fits(a.pos0, T, a.window, rc, a.H, a.maxkeys);
        const mxn::FastAttnArgs p{a, d_rowmax_, T, static_cast<int>(attn2_scratch_keys(a.pos0, T, a.window, rc)), static_cast<int>(sw.attn_abl)};
        if (fused) {
            const dim3 grid(static_cast<unsigned>(a.KH), static_cast<unsigned>((T + rc - 1) / rc));
            if (sw.attn_rw == 2) mxn::k_fast_attn2<2><<<grid, mxn::kA2Threads>>>(p);
            else if (sw.attn_rw == 1) mxn::k_fast_attn2<1><<<grid, mxn::kA2Threads>>>(p);
            else mxn::k_fast_attn2<4><<<grid, mxn::kA2Threads>>>(p);
        } else {
            mxn::k_fast_attn_logits<<<dim3(static_cast<unsigned>(a.H), static_cast<unsigned>((T + mxn::kAttnThreads - 1) / mxn::kAttnThreads)),
                                      static_cast<unsigned>(mxn::kAttnThreads * sw.attn_warps)>>>(p);
            mxn::k_fast_attn_values<<<dim3(static_cast<unsigned>(a.KH), static_cast<unsigned>(T)), mxn::kAttnThreads>>>(p);
        }
        if (check_on(static_cast<int64_t>(T) * a.H * 128)) {
            mxk::AttnArgs b = a;
            b.out = chk_;
            mxk::k_attn<<<dim3(static_cast<unsigned>(a.H), static_cast<unsigned>(T)), 128>>>(b);
            compare(k, a.out, static_cast<int64_t>(T) * a.H * 128);
        }
        return ran(k, fused ? 1 : 2);
    }

    // Attention of one chunk with version 2 of the numerics (replaces k_attn_v2). Same arguments as attn().
    int attn_v2(const mxk::AttnArgs& a, int T) {
        const int k = kNkAttn;
        if (!sw.on[k]) return fallback(k, kNfSwitch);
        // A chunk below kAttnMinRows rows (a decode round) stays on the reference kernel.
        if (a.H != mxn::kAttnGroupHeads * a.KH || a.H != Model::kHeads || !key_runs_ok(a.pos0, T, a.window, a.cap) || T < kAttnMinRows)
            return fallback(k, kNfShape);
        if (sw.attn3_reg ? !attn3r_ok(a.pos0, T, a.cap) : !attn3_scratch_ok(a.pos0, T, a.window, a.maxkeys)) return fallback(k, kNfShape);
        if (!aligned16(a.kc) || !aligned16(a.vc) || !aligned16(a.kcache) || !aligned16(a.vcache) || (!sw.attn3_reg && !aligned16(a.scratch)))
            return fallback(k, kNfAlign);
        const bool split = sw.attn3_reg && sw.attn3_split && d_rowmax_ && T <= max_rows_;
        const mxn::FastAttnArgs p{a, split ? d_rowmax_ : nullptr, T, 0, static_cast<int>(sw.attn_abl)};
        const dim3 grid(static_cast<unsigned>(a.KH), static_cast<unsigned>(attn3_blocks(a.pos0, T)));
        // N7 hook begin: the far keys of a global layer at a long context on the far kernels (six launches).
        if (const int l4 = attn4_try(a, T, split); l4 > 0) {
            if (check_on(static_cast<int64_t>(T) * a.H * 128)) {
                mxk::AttnArgs b = a;
                b.out = chk_;
                mxk::k_attn_v2<<<dim3(static_cast<unsigned>(a.H), static_cast<unsigned>(T)), 128>>>(b);
                compare(k, a.out, static_cast<int64_t>(T) * a.H * 128);
            }
            return ran(k, l4);
        }
        // N7 hook end
        // N8 hook begin: a local layer on the kernel of kernels/fast_nodes_attn5.cuh (one launch).
        if (const int l5 = n8_try(a, T, split); l5 > 0) {
            if (check_on(static_cast<int64_t>(T) * a.H * 128)) {
                mxk::AttnArgs b = a;
                b.out = chk_;
                mxk::k_attn_v2<<<dim3(static_cast<unsigned>(a.H), static_cast<unsigned>(T)), 128>>>(b);
                compare(k, a.out, static_cast<int64_t>(T) * a.H * 128);
            }
            return ran(k, l5);
        }
        // N8 hook end
        int launches = 1;
        if (split) {
            mxn::k_fast_attn3r<1><<<grid, kA3Threads>>>(p);
            const int part = static_cast<int>(sw.attn_abl % 10);   // measurement only: 1 or 2 = no sweep 3
            if (part != 1 && part != 2) {
                mxn::k_fast_attn3r<2><<<grid, kA3Threads>>>(p);
                launches = 2;
            }
        } else if (sw.attn3_reg) {
            mxn::k_fast_attn3r<0><<<grid, kA3Threads>>>(p);
        } else {
            mxn::k_fast_attn3<<<grid, kA3Threads>>>(p);
        }
        if (check_on(static_cast<int64_t>(T) * a.H * 128)) {
            mxk::AttnArgs b = a;
            b.out = chk_;
            mxk::k_attn_v2<<<dim3(static_cast<unsigned>(a.H), static_cast<unsigned>(T)), 128>>>(b);
            compare(k, a.out, static_cast<int64_t>(T) * a.H * 128);
        }
        return ran(k, launches);
    }

    // q clip, r clip and relative logits of one chunk (replaces 2 x k_l2_clip and k_rel_logits). Arguments of
    // the three reference calls. 3 launches.
    int qr(const uint16_t* q, const uint16_t* q_scale, const uint16_t* r, const uint16_t* r_scale, const float* tau, uint16_t* qc, uint16_t* rc,
           const uint16_t* proj, uint16_t* rel, int T, int H, int HD, int DR, int E, float q_clip, float r_clip, float eps) {
        const int k = kNkQr;
        if (!sw.on[k]) return fallback(k, kNfSwitch);
        if (T < 1 || H < 1 || HD % 8 != 0 || DR != mxn::kRelDims || E < 1) return fallback(k, kNfShape);
        if (!aligned16(q) || !aligned16(q_scale) || !aligned16(r) || !aligned16(r_scale) || !aligned16(qc) || !aligned16(rc)) return fallback(k, kNfAlign);
        const int64_t rows = static_cast<int64_t>(T) * H;
        const unsigned clip_blocks = static_cast<unsigned>((rows + 127) / 128);
        mxn::k_fast_l2_clip<<<clip_blocks, 128>>>(q, q_scale, tau, qc, T, H, HD, q_clip, eps);
        if (check_on(rows * HD)) {
            mxk::k_l2_clip<<<clip_blocks, 128>>>(q, q_scale, tau, chk_, T, H, HD, q_clip, eps);
            compare(k, qc, rows * HD);
        }
        mxn::k_fast_l2_clip<<<clip_blocks, 128>>>(r, r_scale, tau, rc, T, H, DR, r_clip, eps);
        if (check_on(rows * DR)) {
            mxk::k_l2_clip<<<clip_blocks, 128>>>(r, r_scale, tau, chk_, T, H, DR, r_clip, eps);
            compare(k, rc, rows * DR);
        }
        const dim3 grid(static_cast<unsigned>((E + 255) / 256), static_cast<unsigned>((rows + mxn::kRelRows - 1) / mxn::kRelRows));
        mxn::k_fast_rel_logits<<<grid, 256>>>(rc, proj, rel, rows, E);
        if (check_on(rows * E)) {
            mxk::k_rel_logits<<<static_cast<unsigned>((rows * E + 255) / 256), 256>>>(rc, proj, chk_, rows, DR, E);
            compare(k, rel, rows * E);
        }
        return ran(k, 3);
    }

    // Short convolution with the state update (replaces k_sconv and k_state_update: 2 launches -> 1).
    int conv(const mxk::ConvArgs& a, uint16_t* state) {
        const int k = kNkConv;
        if (!sw.on[k]) return fallback(k, kNfSwitch);
        if (a.T < 1 || a.C < 1 || a.C > Model::kHidden || (a.dyn && (a.head_width < 1 || a.C % a.head_width != 0))) return fallback(k, kNfShape);
        const int64_t n = static_cast<int64_t>(a.T) * a.C;
        const bool chk = check_on(n);
        if (chk) {
            // The reference kernels first: the fast kernel changes the state, and `out` can be `residual`.
            mxk::ConvArgs b = a;
            b.out = chk_;
            mxk::k_sconv<<<static_cast<unsigned>((n + 255) / 256), 256>>>(b);
            if (cudaMemcpyAsync(chk_state_, state, 3 * static_cast<size_t>(a.C) * 2, cudaMemcpyDeviceToDevice) != cudaSuccess)
                throw std::runtime_error("FastNodes: state copy failed");
            mxk::k_state_update<<<(a.C + 255) / 256, 256>>>(a.x, chk_state_, a.T, a.C);
        }
        const dim3 grid(static_cast<unsigned>((a.C + 255) / 256), static_cast<unsigned>((a.T + mxn::kConvRows - 1) / mxn::kConvRows));
        mxn::k_fast_sconv<<<grid, 256>>>(a, state);
        if (chk) {
            compare(k, a.out, n);
            compare(k, state, 3 * static_cast<int64_t>(a.C), chk_state_);
        }
        return ran(k, 1);
    }

    // SwiGLU (replaces k_swiglu). Arguments of the reference call.
    int swiglu(const uint16_t* gu, const float* gamma, const int32_t* rowflat, uint16_t* act, int64_t R, int J, float gate_cap, float up_cap) {
        const int k = kNkAct;
        if (!sw.on[k]) return fallback(k, kNfSwitch);
        if (R < 1 || J < 1) return fallback(k, kNfShape);
        if ((reinterpret_cast<uintptr_t>(gu) & 3u) != 0) return fallback(k, kNfAlign);
        const dim3 grid(static_cast<unsigned>((J + 127) / 128), static_cast<unsigned>((R + mxn::kActRows - 1) / mxn::kActRows));
        mxn::k_fast_swiglu<<<grid, 128>>>(gu, gamma, rowflat, act, R, J, gate_cap, up_cap);
        if (check_on(R * J)) {
            mxk::k_swiglu<<<static_cast<unsigned>((R * J + 255) / 256), 256>>>(gu, gamma, rowflat, chk_, R, J, gate_cap, up_cap);
            compare(k, act, R * J);
        }
        return ran(k, 1);
    }

    // K/V finish (replaces k_kv_finish). Arguments of the reference call. 1 launch.
    int kvfin(const uint16_t* yk, const uint16_t* yv, uint16_t* kc, uint16_t* vc, int T, int H, int W, float threshold, float eps) {
        const int k = kNkKv;
        if (!sw.on[k]) return fallback(k, kNfSwitch);
        if (T < 1 || H < 1 || W < 8 || W % 8 != 0) return fallback(k, kNfShape);
        if (!aligned16(yk) || !aligned16(yv) || !aligned16(kc) || !aligned16(vc)) return fallback(k, kNfAlign);
        const int64_t rows = static_cast<int64_t>(T) * H;
        const unsigned blocks = static_cast<unsigned>((2 * rows + 127) / 128);
        mxn::k_fast_kv_finish<<<blocks, 128>>>(yk, yv, kc, vc, T, H, W, threshold, eps);
        if (check_on(2 * rows * W)) {
            mxk::k_kv_finish<<<blocks, 128>>>(yk, yv, chk_, chk_ + rows * W, T, H, W, threshold, eps);
            compare(k, kc, rows * W);
            compare(k, vc, rows * W, chk_ + rows * W);
        }
        return ran(k, 1);
    }

    // Block attention residual mix (replaces k_mix). a: the arguments of the reference call; grid (T, Q). 1 launch.
    int mix(const mxk::MixArgs& a, int T, int Q) {
        const int k = kNkMix;
        if (!sw.on[k]) return fallback(k, kNfSwitch);
        if (T < 1 || Q < 1 || Q > 4 || a.n < 1 || a.n > 6 || a.D < 1) return fallback(k, kNfShape);
        const int64_t n = static_cast<int64_t>(T) * a.D;
        const bool chk = check_on(2 * n * Q);
        if (chk) {
            // The reference kernel first, into the compare buffer (2 BF16 places per value: an output is BF16 or FP32).
            mxk::MixArgs b = a;
            for (int q = 0; q < Q; ++q) b.out[q] = chk_ + 2 * n * q;
            mxk::k_mix<<<dim3(static_cast<unsigned>(T), static_cast<unsigned>(Q)), 256>>>(b);
        }
        mxn::k_fast_mix<<<dim3(static_cast<unsigned>(T), static_cast<unsigned>(Q)), mxn::kMixThreads>>>(a);
        if (chk)
            for (int q = 0; q < Q; ++q)
                compare(k, static_cast<const uint16_t*>(a.out[q]), a.normw[q] ? n : 2 * n, chk_ + 2 * n * q);
        return ran(k, 1);
    }

    // Pair norm of the loop controller (replaces k_pair_rms). Arguments of the reference call; T rows. 1 launch.
    int pair(const float* dest, const float* msg, uint16_t* out, int D, float eps, int T) {
        const int k = kNkCtrl;
        if (!sw.on[k]) return fallback(k, kNfSwitch);
        if (T < 1 || D < 1) return fallback(k, kNfShape);
        mxn::k_fast_pair_rms<<<static_cast<unsigned>(T), mxn::kMixThreads>>>(dest, msg, out, D, eps);
        if (check_on(2 * static_cast<int64_t>(T) * D)) {
            mxk::k_pair_rms<<<static_cast<unsigned>(T), 256>>>(dest, msg, chk_, D, eps);
            compare(k, out, 2 * static_cast<int64_t>(T) * D);
        }
        return ran(k, 1);
    }

    // Blend and norm of the loop controller (replaces k_blend_norm). Arguments of the reference call; T rows. 1 launch.
    int blend(const float* dest, const float* msg, const float* gain, const float* forget, const uint16_t* w, uint16_t* out, int D, float eps, int T) {
        const int k = kNkCtrl;
        if (!sw.on[k]) return fallback(k, kNfSwitch);
        if (T < 1 || D < 1 || D > mxn::kCtrlPer * mxn::kMixThreads) return fallback(k, kNfShape);
        mxn::k_fast_blend_norm<<<static_cast<unsigned>(T), mxn::kMixThreads>>>(dest, msg, gain, forget, w, out, D, eps);
        if (check_on(static_cast<int64_t>(T) * D)) {
            mxk::k_blend_norm<<<static_cast<unsigned>(T), 256>>>(dest, msg, gain, forget, w, chk_, D, eps);
            compare(k, out, static_cast<int64_t>(T) * D);
        }
        return ran(k, 1);
    }

private:
    // Largest output of one compared kernel, in BF16 values per chunk row: the relative logits (heads x extent).
    static constexpr int64_t kChkElemsPerRow = static_cast<int64_t>(Model::kHeads) * Model::kRelExtent;
    static_assert(kChkElemsPerRow >= Model::kQDim && kChkElemsPerRow >= Model::kHidden && kChkElemsPerRow >= 8 * Model::kInter, "compare buffer size");
    static_assert(kChkElemsPerRow >= 2 * Model::kKvDim && kChkElemsPerRow >= 2 * 4 * Model::kHidden, "compare buffer size (K/V finish, mix)");

    static bool aligned8(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 7u) == 0; }
    static bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
    static void* dev_alloc(size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes > 0 ? bytes : 1) != cudaSuccess) throw std::runtime_error("FastNodes: cudaMalloc failed");
        return p;
    }
    int fallback(int kernel, int reason) {
        cnt.fallback[kernel][reason]++;
        return 0;
    }
    int ran(int kernel, int launches) {
        cnt.calls[kernel]++;
        cnt.launches[kernel] += static_cast<uint64_t>(launches);
        return launches;
    }
    bool check_on(int64_t elems) const { return sw.check && chk_ && elems <= chk_elems_; }
    // Adds the number of values of `out` that differ from the compare buffer to the device counter of `kernel`.
    void compare(int kernel, const uint16_t* out, int64_t elems, const uint16_t* ref = nullptr) {
        const unsigned blocks = static_cast<unsigned>(elems / 4096 + 1 < 1024 ? elems / 4096 + 1 : 1024);
        mxn::k_cmp16<<<blocks, 256>>>(out, ref ? ref : chk_, elems, d_diff_ + kernel);
        cnt.check_runs[kernel]++;
    }

    // N7 hook begin
    // The six launches of kernels/fast_nodes_attn4.cuh when the chunk has far keys. 0: they did not run.
    int attn4_try(const mxk::AttnArgs& a, int T, bool split) {
        if (!sw.attn4 || !sw.attn3_reg || split || sw.attn_abl != 0 || !d_rowmax_ || T > max_rows_) return 0;
        const int variant = sw.attn4_variant >= 0 ? static_cast<int>(sw.attn4_variant) : attn4_shape(T);
        const int grid = attn4_grid(variant);
        const int64_t nfar = attn4_far_keys(a.pos0, a.window, a.extent, kA4MinFar, grid);
        if (nfar == 0 || !attn4_ok(a.pos0, T, a.cap, nfar, grid)) return 0;
        // The value accumulators between the far and the near kernel: made at the first use (version 1 has no use).
        if (!d_oacc_) d_oacc_ = static_cast<float*>(dev_alloc(static_cast<size_t>(max_rows_) * Model::kHeads * Model::kHeadDim * sizeof(float)));
        const mxn::FastAttn4Args p{a, d_rowmax_, d_oacc_, T, static_cast<int>(nfar), 0};
        return attn4_run(p, variant);
    }
    float* d_oacc_ = nullptr;     // [max_rows * heads * 128]
    // N7 hook end
    // N8 hook begin
public:
    N8Counters n8cnt;             // counters of the local-layer kernel of version 2 (engine/fast_nodes_attn5.hpp)

private:
    // One launch of kernels/fast_nodes_attn5.cuh for a local layer. 0: it did not run (the reason is counted).
    int n8_try(const mxk::AttnArgs& a, int T, bool split) {
        const int why = n8_skip_reason(sw.n8, sw.attn3_reg, split, sw.attn_abl, a.pos0, T, a.window, a.extent, a.cap);
        if (why >= 0) {
            n8cnt.skip[why]++;
            return 0;
        }
        const mxn::FastAttn5Args p{a, T, 0};
        const int l = attn5_run(p, sw.n8_shape >= 0 ? static_cast<int>(sw.n8_shape) : attn5_shape(T));
        n8cnt.calls++;
        n8cnt.launches += static_cast<uint64_t>(l);
        return l;
    }
    // N8 hook end
    int64_t max_rows_ = 0, chk_elems_ = 0;
    unsigned int* d_diff_ = nullptr;
    float* d_rowmax_ = nullptr;   // [2 * max_rows * heads]: maximum logit per (row, head) of the fast attention (version 1);
                                  // m and S of each (row, head) between the two launches of k_fast_attn3r (version 2)
    uint16_t* chk_ = nullptr;
    uint16_t* chk_state_ = nullptr;
};

}  // namespace mx
