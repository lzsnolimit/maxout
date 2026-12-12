// Batched draft step of the multi-stream engine (node D2). Host code of a CUDA translation unit; included by
// src/engine/batch_engine.cuh (it uses RefEngine::Impl::gemm, so the dense GEMMs run on the fast kernels when
// they are on). Kernels: kernels/draft_batch.cuh. Weights: DraftView of a DraftRef object (the loader).
// Design: docs/DECODE_PATH.md section 6; formulas: docs/DRAFT_MODEL.md section 3.
//
// State per stream slot, at a fixed stride (the position of a slot is the context length):
//   local   [slot][2 local layers][K, V][1,024 ring slots][1,024] BF16     8,388,608 B per slot
//   global  [slot][K, V][max_ctx][1,024] BF16 (draft layer 1)              4,096 B per position
//   f_rnn   [slot][2,304] BF16
// A draft step writes nothing to this state. commit() writes the rows that the engine committed.
#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "engine/draft_ref.hpp"
#include "kernels/draft_batch.cuh"
#include "kernels/spec_sample.cuh"   // node S1: sampled drafts
#include "spec/draft_batch_long.cuh"   // node D6: the global layer at long context
#include "spec/draft_math.hpp"
#include "spec/g2_graphs.hpp"   // node G2: the draft step as a recorded launch graph

namespace mx {

// Core: the implementation class of the engine (RefEngine::Impl; a template argument because that class is private).
template <class Core>
struct DraftBatchT {
    using Dr = spec::Draft;
    static constexpr int DD = Dr::kHidden, B = Dr::kBlock, RK = Dr::kRank, ST = Dr::kSteps;
    Core& core;
    DraftView w;
    int slots = 0, max_streams = 0, max_commit = 0;
    int64_t max_ctx = 0, maxkeys = 0;
    uint16_t *loc = nullptr, *glb = nullptr, *frnn = nullptr;
    // Work buffers of a draft step (rows = max_streams x 8).
    int32_t *d_anchor = nullptr, *d_frow = nullptr, *d_tok = nullptr;
    uint16_t *anc = nullptr, *x = nullptr, *residual = nullptr, *xn = nullptr, *q = nullptr, *kb = nullptr, *vb = nullptr, *attn = nullptr, *o = nullptr;
    uint16_t *g = nullptr, *u = nullptr, *act = nullptr, *mlp = nullptr, *cat = nullptr, *base = nullptr, *sp_in = nullptr, *state = nullptr, *latent = nullptr;
    float *cos_sin = nullptr, *scratch = nullptr, *ctx = nullptr, *raw = nullptr, *bias_sum = nullptr;
    mxd::DraftStreamInfo* d_info = nullptr;   // [3 layers][max_streams]
    // Work buffers of a commit.
    mxd::DraftCommitRow* d_crow = nullptr;
    int32_t *d_fsrc = nullptr, *d_fdst = nullptr;
    uint16_t *cin = nullptr, *ck = nullptr, *cv = nullptr;
    float* c_cos_sin = nullptr;
    std::vector<float> h_cs, inv_freq;
    std::vector<mxd::DraftStreamInfo> h_info;
    std::vector<mxd::DraftCommitRow> h_crow;
    std::vector<int32_t> h_fsrc, h_fdst, h_tok;
    double draft_ms = 0, commit_ms = 0;
    // MX_DRAFT_ATTN (idea F6): 0 one attention CTA per (block row, key group); 1 one per (stream, key group); 2
    // (default): 1 for the local layers and, when all streams are below kShortCtx positions, for the global layer.
    // Measured: form 1 is 0.15 ms faster per draft step at 16 streams x 0.65K and 1.07 ms slower at 4 streams x 19K.
    int attn_per_stream = 2;
    static constexpr int64_t kShortCtx = 2048;
    // Node D6: the global layer at long context (one stream or more at kShortCtx positions or more) runs on the
    // two launches of kernels/draft_batch_long.cuh, which read the context of a stream one time per draft step.
    // MX_DRAFT_LONG=0: the present kernel. The output bits are the same.
    DraftLongSwitches long_sw;
    DraftLongCounters long_cnt;
    DraftProf prof;   // MX_DRAFT_PROF=1
    float* segmax = nullptr;   // stripe maxima [max_streams * 8 * heads, kDraftLongMaxNs]
    // Node G2: the launches of a draft step as one recorded graph per key (src/spec/g2_graphs.hpp). MX_G2_DRAFT=0:
    // direct launches. The output bits are the same (the same kernels with the same arguments).
    G2Switches g2_sw;
    G2DraftCache g2;
    // Node S1: sampled drafts. The weights and the descriptor of the draft distribution of each step and stream,
    // [step * max_streams + stream] (the accept kernel reads them). Allocated at the first sampled draft step:
    // 7 x max_streams x 200,058 x 4 B (89.6 MB for 16 streams).
    float* wq = nullptr;
    spec::SsDesc* dq = nullptr;
    spec::SsRowJob* d_job = nullptr;
    void sample_buffers() {
        if (wq) return;
        const size_t n = static_cast<size_t>(ST) * static_cast<size_t>(max_streams);
        wq = core.template alloc<float>(n * Model::kVocab);
        dq = core.template alloc<spec::SsDesc>(n);
        d_job = core.template alloc<spec::SsRowJob>(n);
    }

    static constexpr int64_t kLocalSlot = 2 * 2 * static_cast<int64_t>(Dr::kWindow) * Dr::kKvDim;   // elements per slot
    int64_t global_slot() const { return 2 * max_ctx * Dr::kKvDim; }
    int64_t cap_of(int layer) const { return spec::draft_layer_is_local(layer) ? Dr::kWindow : max_ctx; }
    uint16_t* cache0(int layer, int side) const {
        if (!spec::draft_layer_is_local(layer)) return glb + static_cast<int64_t>(side) * max_ctx * Dr::kKvDim;
        return loc + (static_cast<int64_t>(layer == 0 ? 0 : 1) * 2 + side) * Dr::kWindow * Dr::kKvDim;
    }
    int64_t cache_stride_bytes(int layer) const { return 2 * (spec::draft_layer_is_local(layer) ? kLocalSlot : global_slot()); }

    DraftBatchT(Core& c, const DraftView& view, int slots_, int64_t max_ctx_, int max_streams_, int max_commit_)
        : core(c), w(view), slots(slots_), max_streams(max_streams_), max_commit(std::max(max_commit_, max_streams_ * 8)), max_ctx(max_ctx_) {
        maxkeys = max_ctx + B;
        const size_t S = static_cast<size_t>(max_streams), R8 = S * B, R7 = S * ST, V = Model::kVocab, VP = Model::kVocabPadded;
        loc = core.template alloc<uint16_t>(static_cast<size_t>(slots) * kLocalSlot);
        glb = core.template alloc<uint16_t>(static_cast<size_t>(slots) * static_cast<size_t>(global_slot()));
        frnn = core.template alloc_zero<uint16_t>(static_cast<size_t>(slots) * DD);
        d_anchor = core.template alloc<int32_t>(S);
        d_frow = core.template alloc<int32_t>(S);
        d_tok = core.template alloc<int32_t>(S * ST);
        anc = core.template alloc<uint16_t>(S * DD);
        x = core.template alloc<uint16_t>(R8 * DD);
        residual = core.template alloc<uint16_t>(R8 * DD);
        xn = core.template alloc<uint16_t>(R8 * DD);
        q = core.template alloc<uint16_t>(R8 * Dr::kQDim);
        kb = core.template alloc<uint16_t>(R8 * Dr::kKvDim);
        vb = core.template alloc<uint16_t>(R8 * Dr::kKvDim);
        attn = core.template alloc<uint16_t>(R8 * Dr::kQDim);
        o = core.template alloc<uint16_t>(R8 * DD);
        g = core.template alloc<uint16_t>(R8 * Dr::kInter);
        u = core.template alloc<uint16_t>(R8 * Dr::kInter);
        act = core.template alloc<uint16_t>(R8 * Dr::kInter);
        mlp = core.template alloc<uint16_t>(R8 * DD);
        cat = core.template alloc<uint16_t>(R7 * 2 * DD);
        base = core.template alloc<uint16_t>(R7 * VP);
        sp_in = core.template alloc<uint16_t>(S * 2 * RK);
        state = core.template alloc<uint16_t>(S * RK);
        latent = core.template alloc<uint16_t>(S * RK);
        cos_sin = core.template alloc<float>(R8 * Dr::kHeadDim);
        scratch = core.template alloc<float>(R8 * Dr::kHeads * static_cast<size_t>(maxkeys));
        ctx = core.template alloc<float>(R7 * Dr::kRnnOut);
        raw = core.template alloc<float>(S * Dr::kRnnOut);
        bias_sum = core.template alloc<float>(S * V);
        d_info = core.template alloc<mxd::DraftStreamInfo>(3 * S);
        long_sw = read_draft_long_switches([](const char* n) { return static_cast<const char*>(std::getenv(n)); });
        segmax = core.template alloc<float>(R8 * Dr::kHeads * kDraftLongMaxNs);
        g2_sw = read_g2_switches([](const char* n) { return static_cast<const char*>(std::getenv(n)); });   // node G2
        g2.max_entries = 16 * S;   // keys: stream count x (context class, attention forms, greedy or sampled)
        const size_t C = static_cast<size_t>(max_commit);
        d_crow = core.template alloc<mxd::DraftCommitRow>(C);
        d_fsrc = core.template alloc<int32_t>(static_cast<size_t>(slots));
        d_fdst = core.template alloc<int32_t>(static_cast<size_t>(slots));
        cin = core.template alloc<uint16_t>(C * DD);
        ck = core.template alloc<uint16_t>(C * Dr::kKvDim);
        cv = core.template alloc<uint16_t>(C * Dr::kKvDim);
        c_cos_sin = core.template alloc<float>(C * Dr::kHeadDim);
        h_cs.resize(std::max(C, R8) * Dr::kHeadDim);
        h_info.resize(3 * S);
        h_tok.resize(S * ST);
        {
            const char* e = std::getenv("MX_DRAFT_ATTN");
            if (e && !((e[0] >= '0' && e[0] <= '2') && e[1] == 0)) throw std::runtime_error("MX_DRAFT_ATTN must be 0, 1 or 2");
            attn_per_stream = e ? e[0] - '0' : 2;
            if (e) long_sw.mode = 0;   // node D6: an explicit kernel choice keeps the present kernels
        }
        const int half = Dr::kHeadDim / 2;
        inv_freq.resize(static_cast<size_t>(half));
        for (int i = 0; i < half; ++i)   // the statements of spec::rope_row
            inv_freq[static_cast<size_t>(i)] = 1.0f / powf(static_cast<float>(Dr::kRopeTheta), static_cast<float>(2 * i) / static_cast<float>(Dr::kHeadDim));
    }

    ~DraftBatchT() {
        G2Capture::destroy(g2);   // node G2
        if (long_sw.stats) std::fprintf(stderr, "%s\n", draft_long_counters_json(long_sw, long_cnt).c_str());
        if (long_sw.stats && long_sw.prof) std::fprintf(stderr, "%s\n", draft_prof_json(prof).c_str());
    }
    DraftBatchT(const DraftBatchT&) = delete;
    DraftBatchT& operator=(const DraftBatchT&) = delete;

    void rope(int64_t position, float* cs) const {
        const int half = Dr::kHeadDim / 2;
        for (int i = 0; i < half; ++i) {
            const float angle = static_cast<float>(position) * inv_freq[static_cast<size_t>(i)];
            cs[i] = cosf(angle);
            cs[half + i] = sinf(angle);
        }
    }
    static unsigned blocks_of(int64_t n, int threads) { return static_cast<unsigned>((n + threads - 1) / threads); }
    void gemm(const uint16_t* A, int64_t a_stride, const uint16_t* W, int M, int N, int K, void* C, int64_t c_stride, bool out_bf16) {
        core.gemm(A, a_stride, nullptr, W, M, N, K, C, c_stride, out_bf16);
    }

    // Commits n rows. row i: feature row src[i] of feat [.., 4, D] (device), stream slot slot[i], position pos[i].
    // The rows of one slot are in ascending position.
    void commit(const uint16_t* feat, const int32_t* src, const int32_t* slot, const int64_t* pos, int n) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int at = 0; at < n; at += max_commit) {
            const int T = std::min(max_commit, n - at);
            h_crow.assign(static_cast<size_t>(T), mxd::DraftCommitRow{});
            h_fsrc.clear();
            h_fdst.clear();
            std::vector<int64_t> last(static_cast<size_t>(slots), -1);
            for (int i = 0; i < T; ++i) last[static_cast<size_t>(slot[at + i])] = pos[at + i];
            for (int i = 0; i < T; ++i) {
                const int s = slot[at + i];
                const int64_t p = pos[at + i];
                if (s < 0 || s >= slots || p < 0 || p >= max_ctx) throw std::runtime_error("draft commit: slot or position out of range");
                mxd::DraftCommitRow& r = h_crow[static_cast<size_t>(i)];
                r.src = src[at + i];
                r.local_off = (static_cast<int64_t>(s) * kLocalSlot + (p % Dr::kWindow) * Dr::kKvDim) * 2;
                r.global_off = (static_cast<int64_t>(s) * global_slot() + p * Dr::kKvDim) * 2;
                r.write_local = p + Dr::kWindow > last[static_cast<size_t>(s)] ? 1 : 0;
                rope(p, h_cs.data() + static_cast<size_t>(i) * Dr::kHeadDim);
                if (p == last[static_cast<size_t>(s)]) {
                    h_fsrc.push_back(r.src);
                    h_fdst.push_back(s);
                }
            }
            cu(cudaMemcpy(d_crow, h_crow.data(), static_cast<size_t>(T) * sizeof(mxd::DraftCommitRow), cudaMemcpyHostToDevice), "draft commit rows");
            cu(cudaMemcpy(c_cos_sin, h_cs.data(), static_cast<size_t>(T) * Dr::kHeadDim * 4, cudaMemcpyHostToDevice), "draft commit rotary table");
            cu(cudaMemcpy(d_fsrc, h_fsrc.data(), h_fsrc.size() * 4, cudaMemcpyHostToDevice), "draft commit f_rnn rows");
            cu(cudaMemcpy(d_fdst, h_fdst.data(), h_fdst.size() * 4, cudaMemcpyHostToDevice), "draft commit f_rnn slots");
            for (int l = 0; l < Dr::kLayers; ++l) {
                const DraftView::Layer& lw = w.layer[l];
                mxd::k_draft_fuse_rows<<<static_cast<unsigned>(T), 256>>>(feat, d_crow, w.alpha + l * Dr::kTaps, lw.dflare_norm, cin, Dr::kTaps, DD, Dr::kRmsEps);
                gemm(cin, DD, lw.k_proj_ctx, T, Dr::kKvDim, DD, ck, Dr::kKvDim, true);
                gemm(cin, DD, lw.v_proj_ctx, T, Dr::kKvDim, DD, cv, Dr::kKvDim, true);
                mxd::k_head_norm_rope<<<blocks_of(static_cast<int64_t>(T) * Dr::kKvHeads, 64), 64>>>(ck, Dr::kKvDim, 0, Dr::kKvHeads, lw.k_norm_ctx, c_cos_sin, T, Dr::kRmsEps);
                mxd::k_draft_ctx_write<<<blocks_of(static_cast<int64_t>(T) * Dr::kKvDim, 256), 256>>>(ck, cv, cache0(l, 0), cache0(l, 1), d_crow, T, Dr::kKvDim,
                                                                                                      spec::draft_layer_is_local(l) ? 1 : 0);
            }
            mxd::k_draft_frnn<<<static_cast<unsigned>(h_fsrc.size()), 256>>>(feat, d_fsrc, d_fdst, w.alpha + Dr::kLayers * Dr::kTaps, w.markov_norm, frnn, Dr::kTaps, DD,
                                                                            Dr::kRmsEps);
            cu(cudaDeviceSynchronize(), "draft commit");
        }
        cu(cudaGetLastError(), "draft commit kernels");
        commit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // One draft step for S streams: slot[i] with context length len[i] and anchor token anchor[i].
    // out: [S, 7] draft tokens for the positions len + 1 .. len + 7 of each stream.
    // jobs (node S1): nullptr = greedy drafts (the index of the largest draft logit). Else [7 * max_streams], job
    // [i * max_streams + s] of step i and stream s: a sample from the filtered draft distribution with the uniform
    // value of the job, or the greedy token for a job with inv_t = 0; the weights and descriptors stay in wq and dq.
    void draft(const int32_t* slot, const int64_t* len, const int32_t* anchor, int S, int32_t* out, const spec::SsRowJob* jobs = nullptr) {
        if (S < 1 || S > max_streams) throw std::runtime_error("draft step: stream count out of range");
        const auto t0 = std::chrono::steady_clock::now();
        const int R8 = S * B, R7 = S * ST, V = Model::kVocab;
        // MX_DRAFT_PROF=1 (node D6): the time of each part, with a device synchronisation at its end.
        auto t_part = t0;
        auto part = [&](DraftPart k) {
            if (!long_sw.prof) return;
            cu(cudaDeviceSynchronize(), "draft part");
            const auto t1 = std::chrono::steady_clock::now();
            prof.ms[k] += std::chrono::duration<double, std::milli>(t1 - t_part).count();
            t_part = t1;
        };
        bool short_ctx = true;
        for (int i = 0; i < S; ++i) short_ctx = short_ctx && len[i] < kShortCtx;
        // Node D6: the two launches of kernels/draft_batch_long.cuh for the global layer at long context (use_long)
        // and, with MX_DRAFT_LONG_LOCAL=1, in place of k_draft_attn_s (use_long_local).
        const bool use_long = draft_long_use(long_sw, !short_ctx, Dr::kHeads, Dr::kKvHeads, long_cnt.steps[0] + long_cnt.steps[1]);
        const bool use_long_local = draft_long_use_local(long_sw, !short_ctx, Dr::kHeads, Dr::kKvHeads, long_cnt.steps[0] + long_cnt.steps[1]);
        for (int i = 0; i < S; ++i) {
            if (slot[i] < 0 || slot[i] >= slots || len[i] < 1 || len[i] + B > max_ctx) throw std::runtime_error("draft step: slot or context length out of range");
            if (anchor[i] < 0 || anchor[i] >= Model::kVocabPadded) throw std::runtime_error("draft step: anchor token out of range");
            for (int b = 0; b < B; ++b) rope(len[i] + b, h_cs.data() + (static_cast<size_t>(i) * B + b) * Dr::kHeadDim);
            for (int l = 0; l < Dr::kLayers; ++l) {
                const spec::DraftKeyRange keys = spec::draft_context_keys(len[i], spec::draft_layer_is_local(l));
                h_info[static_cast<size_t>(l) * max_streams + i] = mxd::DraftStreamInfo{keys.lo, keys.hi, static_cast<int64_t>(slot[i]) * cache_stride_bytes(l)};
            }
        }
        cu(cudaMemcpy(d_anchor, anchor, static_cast<size_t>(S) * 4, cudaMemcpyHostToDevice), "draft anchors");
        cu(cudaMemcpy(d_frow, slot, static_cast<size_t>(S) * 4, cudaMemcpyHostToDevice), "draft slots");
        cu(cudaMemcpy(cos_sin, h_cs.data(), static_cast<size_t>(R8) * Dr::kHeadDim * 4, cudaMemcpyHostToDevice), "draft rotary table");
        cu(cudaMemcpy(d_info, h_info.data(), h_info.size() * sizeof(mxd::DraftStreamInfo), cudaMemcpyHostToDevice), "draft stream info");
        // G2 hook (src/spec/g2_graphs.hpp): the launches from here to the last pick kernel are fixed for a fixed
        // key; the host terms above and the sample jobs are data in device buffers. kG2Direct: the present path.
#ifdef MX_G2_CAN_RECORD
        const bool g2_can = true;
#else
        const bool g2_can = false;
#endif
        const G2DraftMode g2m = g2.next(g2_sw, g2_can, long_sw.prof, g2_draft_key(S, short_ctx, use_long, use_long_local, jobs != nullptr));
        if (jobs && g2m != kG2Direct) {   // before the recording: an allocation and a host copy cannot be recorded
            sample_buffers();
            cu(cudaMemcpy(d_job, jobs, static_cast<size_t>(ST) * max_streams * sizeof(spec::SsRowJob), cudaMemcpyHostToDevice), "draft sample jobs");
        }
        G2Capture g2c;
        if (g2m == kG2Replay) G2Capture::launch(g2.exec());
        else {
        if (g2m == kG2Record) g2c.begin();
        // G2 hook end
        mxk::k_embed_norm<<<S, 256>>>(d_anchor, core.embed, core.embed_norm, anc, DD, Model::kRmsEps);
        mxd::k_draft_block_in<<<blocks_of(static_cast<int64_t>(R8) * DD, 256), 256>>>(anc, w.mask_embed, x, S, DD);
        const float scaling = 1.0f / std::sqrt(static_cast<float>(Dr::kHeadDim));
        part(kDpSetup);
        for (int l = 0; l < Dr::kLayers; ++l) {
            const DraftView::Layer& lw = w.layer[l];
            if (l == 0) {
                cu(cudaMemcpyAsync(residual, x, static_cast<size_t>(R8) * DD * 2, cudaMemcpyDeviceToDevice), "draft residual");
                mxk::k_rms_norm<<<R8, 256>>>(x, lw.input_norm, xn, DD, Dr::kRmsEps);
            } else {
                mxd::k_add_norm<<<R8, 256>>>(mlp, residual, lw.input_norm, xn, DD, Dr::kRmsEps);
            }
            gemm(xn, DD, lw.q_proj, R8, Dr::kQDim, DD, q, Dr::kQDim, true);
            gemm(xn, DD, lw.k_proj, R8, Dr::kKvDim, DD, kb, Dr::kKvDim, true);
            gemm(xn, DD, lw.v_proj, R8, Dr::kKvDim, DD, vb, Dr::kKvDim, true);
            mxd::k_head_norm_rope<<<blocks_of(static_cast<int64_t>(R8) * Dr::kHeads, 64), 64>>>(q, Dr::kQDim, 0, Dr::kHeads, lw.q_norm, cos_sin, R8, Dr::kRmsEps);
            mxd::k_head_norm_rope<<<blocks_of(static_cast<int64_t>(R8) * Dr::kKvHeads, 64), 64>>>(kb, Dr::kKvDim, 0, Dr::kKvHeads, lw.k_norm, cos_sin, R8, Dr::kRmsEps);
            mxd::DraftAttnBArgs a{q, kb, vb, cache0(l, 0), cache0(l, 1), d_info + static_cast<size_t>(l) * max_streams, scratch, attn, cap_of(l), maxkeys,
                                  Dr::kHeads, Dr::kKvHeads, scaling};
            const bool per_stream = attn_per_stream == 1 || (attn_per_stream == 2 && (spec::draft_layer_is_local(l) || short_ctx));
            part(kDpDense);
            if (per_stream ? use_long_local : use_long) draft_long_attn(a, S, segmax, draft_long_plan(S, Dr::kKvHeads, !per_stream, long_sw));   // node D6
            else if (per_stream) mxd::k_draft_attn_s<3><<<dim3(static_cast<unsigned>(Dr::kKvHeads), static_cast<unsigned>(S)), 128>>>(a);   // idea F6
            else
            mxd::k_draft_attn_b<3><<<dim3(static_cast<unsigned>(Dr::kKvHeads), static_cast<unsigned>(R8)), 128>>>(a);
            part(spec::draft_layer_is_local(l) ? kDpAttnLocal : kDpAttnGlobal);
            gemm(attn, Dr::kQDim, lw.o_proj, R8, DD, Dr::kQDim, o, DD, true);
            mxd::k_add_norm<<<R8, 256>>>(o, residual, lw.post_norm, xn, DD, Dr::kRmsEps);
            gemm(xn, DD, lw.gate_proj, R8, Dr::kInter, DD, g, Dr::kInter, true);
            gemm(xn, DD, lw.up_proj, R8, Dr::kInter, DD, u, Dr::kInter, true);
            mxd::k_silu_mul<<<blocks_of(static_cast<int64_t>(R8) * Dr::kInter, 256), 256>>>(g, u, act, static_cast<int64_t>(R8) * Dr::kInter);
            gemm(act, Dr::kInter, lw.down_proj, R8, DD, Dr::kInter, mlp, DD, true);
        }
        mxd::k_add_norm<<<R8, 256>>>(mlp, residual, w.final_norm, xn, DD, Dr::kRmsEps);
        part(kDpDense);
        // Recurrent head: the 7 mask rows of each stream.
        mxd::k_draft_cat_b<<<blocks_of(static_cast<int64_t>(R7) * 2 * DD, 256), 256>>>(xn, frnn, d_frow, cat, S, DD);
        gemm(cat, 2 * DD, core.unembed, R7, Model::kVocabPadded, DD, base, Model::kVocabPadded, true);   // base logits: the first D columns of cat
        gemm(cat, 2 * DD, w.rnn_ctx_w, R7, Dr::kRnnOut, 2 * DD, ctx, Dr::kRnnOut, false);
        mxd::k_add_bias<<<blocks_of(static_cast<int64_t>(R7) * Dr::kRnnOut, 256), 256>>>(ctx, w.rnn_bias, R7, Dr::kRnnOut);
        cu(cudaMemsetAsync(state, 0, static_cast<size_t>(S) * RK * 2), "draft state");
        if (jobs && g2m == kG2Direct) {   // G2 hook: a recorded step made this copy before the recording
            sample_buffers();
            cu(cudaMemcpy(d_job, jobs, static_cast<size_t>(ST) * max_streams * sizeof(spec::SsRowJob), cudaMemcpyHostToDevice), "draft sample jobs");
        }
        part(kDpHead);
        const int32_t* prev = d_anchor;
        for (int i = 0; i < ST; ++i) {
            mxd::k_draft_cat_prev_b<<<blocks_of(static_cast<int64_t>(S) * 2 * RK, 256), 256>>>(state, w.markov_w1, prev, sp_in, S, RK);
            gemm(sp_in, 2 * RK, w.rnn_step_w, S, Dr::kRnnOut, 2 * RK, raw, Dr::kRnnOut, false);
            mxd::k_draft_gate_b<<<blocks_of(static_cast<int64_t>(S) * RK, 256), 256>>>(ctx, raw, state, latent, S, RK, i);
            gemm(latent, RK, w.fold_w, S, V, RK, bias_sum, V, false);
            int32_t* tok = d_tok + static_cast<size_t>(i) * max_streams;
            if (jobs)
                mxd::k_ss_draft_pick<<<S, 1024>>>(base, Model::kVocabPadded, bias_sum, w.fold_b, d_job + static_cast<size_t>(i) * max_streams,
                                                  wq + static_cast<size_t>(i) * max_streams * V, dq + static_cast<size_t>(i) * max_streams, tok, V, Dr::kLogitCap, i);
            else
            mxd::k_draft_pick_b<<<S, 1024>>>(base, Model::kVocabPadded, bias_sum, w.fold_b, tok, V, Dr::kLogitCap, i);
            prev = tok;
        }
        if (g2m == kG2Record) {   // G2 hook: the recorded launches did not run; make the graph and start it
            const auto g2t = std::chrono::steady_clock::now();
            void* ex = g2c.end();
            g2.store(ex, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g2t).count());
            G2Capture::launch(ex);
        }
        }   // G2 hook end
        part(kDpSteps);
        cu(cudaMemcpy(h_tok.data(), d_tok, static_cast<size_t>(ST) * max_streams * 4, cudaMemcpyDeviceToHost), "draft tokens");
        part(kDpOut);
        if (long_sw.prof) ++prof.steps;
        cu(cudaGetLastError(), "draft kernels");
        for (int i = 0; i < S; ++i)
            for (int k = 0; k < ST; ++k) out[i * ST + k] = h_tok[static_cast<size_t>(k) * max_streams + i];
        const double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        draft_ms += step_ms;
        if (!short_ctx) long_cnt.add(use_long, step_ms);   // node D6
    }
};

}  // namespace mx
