// Multi-stream engine core (node N1). See batch_engine.hpp and docs/DECODE_PATH.md.
// This file is included at the end of src/engine/ref_engine.cu: it uses the forward code and the buffers of
// RefEngine::Impl and adds the stream slots, the page mapping of the global KV pool and the decode round.
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cache/kv_pool.hpp"
#include "engine/batch_engine.hpp"
#include "engine/stream_layout.hpp"
#include "engine/stream_vmm.hpp"
#include "engine/batch_ckpt.cuh"   // C1 hook
#include "engine/s1_prefill.hpp"   // S1 hook (prefill)
#include "kernels/decode_round.cuh"
#include "spec/draft_batch.cuh"
#include "spec/sample_keys.hpp"   // node S1

namespace mx {

// ---------------------------------------------------------------------------------------------------------------
// The round kernels at the hooks of the forward code ("N1 hook" in ref_engine.cu).
void RefEngine::Impl::n1_sconv(const mxk::ConvArgs& a, uint16_t* state) {
    const int64_t total = static_cast<int64_t>(a.T) * a.C;
    if (n1.spec) {
        // Verify round: no state update; the input rows go to the round save buffer for the commit.
        const bool comb = n1.fuse && a.x == moe_out && !a.dyn && a.C == D;   // the input is the sum of the expert rows
        if (comb && !n1.spec_fuse) {
            mxk::k_combine<<<static_cast<unsigned>((total + 255) / 256), 256>>>(b_down, d_src2dst, moe_out, a.T, D);
            count();
        }
        const int64_t o = reinterpret_cast<const char*>(state) - reinterpret_cast<const char*>(V[0].st_k);
        const int64_t kvb = 3 * 2 * static_cast<int64_t>(Model::kKvDim), hidb = 3 * 2 * static_cast<int64_t>(D);
        const int64_t app = o / KvGeometry::kConvAppBytes, rem = o % KvGeometry::kConvAppBytes;
        const int which = rem == 0 ? 0 : (rem == kvb ? 1 : (rem == 2 * kvb ? 2 : (rem == 2 * kvb + hidb ? 3 : -1)));
        if (o < 0 || app >= Model::kVisits || which < 0 || a.C != (which < 2 ? Model::kKvDim : D)) throw std::runtime_error("verify round: unknown convolution state");
        const int64_t per = 2 * static_cast<int64_t>(Model::kKvDim) + 2 * static_cast<int64_t>(D);
        const int64_t cb = app * per + (which == 0 ? 0 : (which == 1 ? Model::kKvDim : (which == 2 ? 2 * Model::kKvDim : 2 * Model::kKvDim + D)));
        if (comb && n1.spec_fuse)
            mxd::k_spec_combine_sconv<<<static_cast<unsigned>((total + 255) / 256), 256>>>(b_down, d_src2dst, a, state, n1.d_slab_off, n1.d_rowj, n1.sv_conv + cb * n1.sv_rows);
        else
        mxd::k_spec_sconv<<<static_cast<unsigned>((total + 255) / 256), 256>>>(a, state, n1.d_slab_off, n1.d_rowj, n1.sv_conv + cb * n1.sv_rows);
        count();
        return;
    }
    // The convolution after the experts: with fused launches its input (the sum of the expert rows) is made here.
    if (n1.fuse && a.x == moe_out && !a.dyn && a.C == D)
        mxd::k_dec_combine_sconv<<<static_cast<unsigned>((total + 255) / 256), 256>>>(b_down, d_src2dst, a, state, n1.d_slab_off);
    else mxd::k_dec_sconv<<<static_cast<unsigned>((total + 255) / 256), 256>>>(a, state, n1.d_slab_off);
    count();
}
// K and V of a round in one launch: the two convolutions with their state update, the finish and the cache write.
void RefEngine::Impl::n1_kv(VisitState& vs, const LayerW& lw, int T) {
    mxd::DecKvArgs a{};
    a.x[0] = b_k;
    a.x[1] = b_v;
    a.state[0] = vs.st_k;
    a.state[1] = vs.st_v;
    a.taps[0] = lw.k_conv;
    a.taps[1] = lw.v_conv;
    a.dyn[0] = lw.global ? b_dynk : nullptr;
    a.dyn[1] = lw.global ? b_dynv : nullptr;
    a.out[0] = b_kc;
    a.out[1] = b_vc;
    a.cache[0] = vs.kcache;
    a.cache[1] = vs.vcache;
    a.row_pos = n1.d_pos;
    a.state_off = n1.d_slab_off;
    a.cache_off = lw.global ? n1.d_glob_off : n1.d_slab_off;
    a.write = nullptr;
    a.cap = vs.cap;
    a.KH = Model::kKvHeads;
    a.threshold = Model::kQkClip;
    a.eps = Model::kRmsEps;
    if (n1.spec) {   // verify round (idea F4): no state update, no cache write; the round save buffers get the rows
        const int64_t per = 2 * static_cast<int64_t>(Model::kKvDim) + 2 * static_cast<int64_t>(D);
        uint16_t* sx = n1.sv_conv + static_cast<int64_t>(cur_visit) * per * n1.sv_rows;           // K inputs; V inputs follow at kKvDim * sv_rows
        uint16_t* sk = n1.sv_kv + static_cast<int64_t>(cur_visit) * 2 * n1.sv_rows * Model::kKvDim;
        mxd::k_spec_kv<<<dim3(static_cast<unsigned>(2 * Model::kKvHeads), static_cast<unsigned>(T)), 128>>>(a, n1.d_rowj, sx, sx + static_cast<int64_t>(Model::kKvDim) * n1.sv_rows, sk,
                                                                                                          sk + n1.sv_rows * Model::kKvDim);
        count();
        return;
    }
    mxd::k_dec_kv<<<dim3(static_cast<unsigned>(2 * Model::kKvHeads), static_cast<unsigned>(T)), 128>>>(a);
    count();
}
inline constexpr int kSpecLongRuns = 6, kSpecLongRows = 4;   // rule of the attention kernel of a verify round at long context
void RefEngine::Impl::n1_attn(const mxk::AttnArgs& a, int T, bool global) {
    if (n1.scratch_rows > 0 && T > n1.scratch_rows) throw std::runtime_error("decode round: more rows than the key scratch holds");
    const int64_t* off = global ? n1.d_glob_off : n1.d_slab_off;
    const bool grp_ok = mxd::dec_attn_grp_ok(a.H, a.KH, a.window, a.cap, n1.max_pos);
    const bool al16 = ((reinterpret_cast<uintptr_t>(a.kc) | reinterpret_cast<uintptr_t>(a.vc) | reinterpret_cast<uintptr_t>(a.kcache) |
                        reinterpret_cast<uintptr_t>(a.vcache)) & 15u) == 0;
    if (n1.spec) {
        // Rows of a run per CTA. Fewer rows per CTA load the cache of a stream more times; more rows per CTA leave
        // SMs with no work when the round has few runs, and the 32 warps of a CTA of 8 rows wait for each other.
        // Rule (-1), from the measured cells of node D2 (docs/DECODE_PATH.md section 6): short contexts and local
        // layers: 8 rows; global layers at long context: kSpecLongRows rows for rounds of kSpecLongRuns runs or
        // more, else the one-row form.
        const bool is_long = global && !n1.spec_g_run;
        const int nr_rule = is_long ? (n1.n_sub8 >= kSpecLongRuns ? kSpecLongRows : 0) : 8;
        const int nr_set = is_long ? n1.spec_attn_long : n1.spec_attn;
        const int nr = nr_set >= 0 ? nr_set : nr_rule;
        if (const int nl = d4.attn(a, global, is_long, nr_set < 0 && n1.attn_kind >= 1 && grp_ok && al16, n1.max_pos, n1.d_pos, off, n1.d_sub8,
                                   n1.d_sub8 + 2 * n1.sub_stride, n1.n_sub8); nl > 0) {   // D4 hook: 2 launches with one read of the cache per run (local and global layers); 0 = the present kernels run
            for (int i = 0; i < nl; ++i) count();
            return;
        }   // D4 hook end
        if (n1.attn_kind >= 1 && grp_ok && al16 && nr == 8)
            mxd::k_spec_attn_run<mxd::kDecGroup, 8><<<dim3(static_cast<unsigned>(a.KH), static_cast<unsigned>(n1.n_sub8)), 8 * 128>>>(
                a, n1.d_pos, off, n1.d_sub8, n1.d_sub8 + n1.sub_stride, n1.d_sub8 + 2 * n1.sub_stride);
        else if (n1.attn_kind >= 1 && grp_ok && al16 && nr == 4)
            mxd::k_spec_attn_run<mxd::kDecGroup, 4><<<dim3(static_cast<unsigned>(a.KH), static_cast<unsigned>(n1.n_sub4)), 4 * 128>>>(
                a, n1.d_pos, off, n1.d_sub4, n1.d_sub4 + n1.sub_stride, n1.d_sub4 + 2 * n1.sub_stride);
        else if (n1.attn_kind >= 1 && grp_ok && al16 && nr == 2)
            mxd::k_spec_attn_run<mxd::kDecGroup, 2><<<dim3(static_cast<unsigned>(a.KH), static_cast<unsigned>(n1.n_sub2)), 2 * 128>>>(
                a, n1.d_pos, off, n1.d_sub2, n1.d_sub2 + n1.sub_stride, n1.d_sub2 + 2 * n1.sub_stride);
        else if (n1.attn_kind >= 1 && grp_ok && al16)
            mxd::k_spec_attn_blk<mxd::kDecGroup><<<dim3(static_cast<unsigned>(a.KH), static_cast<unsigned>(T)), 128>>>(a, n1.d_pos, off, n1.d_rowj);
        else mxd::k_spec_attn<<<dim3(static_cast<unsigned>(a.H), static_cast<unsigned>(T)), 128>>>(a, n1.d_pos, off, n1.d_rowj);
        count();
        return;
    }
    if (const int nl = d3.attn(a, T, global, n1.max_pos, n1.d_pos, off, n1.attn_kind == 2 && grp_ok && al16); nl > 0) {   // D3 hook: 2 launches at long context; 0 = the present kernel runs
        for (int i = 0; i < nl; ++i) count();
        return;
    }   // D3 hook end
    if (n1.attn_kind == 2 && grp_ok && al16)
        mxd::k_dec_attn_blk<mxd::kDecGroup><<<dim3(static_cast<unsigned>(a.KH), static_cast<unsigned>(T)), 128>>>(a, n1.d_pos, off);
    else if (n1.attn_kind >= 1 && grp_ok)
        mxd::k_dec_attn_grp<mxd::kDecGroup><<<dim3(static_cast<unsigned>(a.KH), static_cast<unsigned>(T)), 128>>>(a, n1.d_pos, off);
    else mxd::k_dec_attn<<<dim3(static_cast<unsigned>(a.H), static_cast<unsigned>(T)), 128>>>(a, n1.d_pos, off);
    count();
}
void RefEngine::Impl::n1_kv_write(VisitState& vs, int T, bool global) {
    const int64_t n = static_cast<int64_t>(T) * Model::kKvDim;
    if (n1.spec) {
        // Verify round: K and V of the rows stay in the round save buffer; the commit writes the kept rows.
        uint16_t* dst = n1.sv_kv + static_cast<int64_t>(cur_visit) * 2 * n1.sv_rows * Model::kKvDim;
        cu(cudaMemcpyAsync(dst, b_kc, static_cast<size_t>(n) * 2, cudaMemcpyDeviceToDevice), "save K");
        cu(cudaMemcpyAsync(dst + n1.sv_rows * Model::kKvDim, b_vc, static_cast<size_t>(n) * 2, cudaMemcpyDeviceToDevice), "save V");
        return;
    }
    mxd::k_dec_kv_write<<<static_cast<unsigned>((n + 255) / 256), 256>>>(b_kc, b_vc, vs.kcache, vs.vcache, n1.d_pos,
                                                                         global ? n1.d_glob_off : n1.d_slab_off, nullptr, T, vs.cap, Model::kKvDim);
    count();
}
// The attention projections of one layer application for a round: 6 jobs (local layer) or 8 jobs (global layer)
// in one launch of k_dec_mgemm. The outputs are those of the gemm() calls of attention().
void RefEngine::Impl::n1_attn_proj(const LayerW& lw, const uint16_t* xq, const uint16_t* xk, const uint16_t* xv, int T) {
    const int H = Model::kHeads, KH = Model::kKvHeads, DR = Model::kDRel;
    mxd::MGemmArgs q{};
    int tiles = 0;
    auto add = [&](const uint16_t* A, const uint16_t* W, int N, uint16_t* C) {
        mxd::MGemmJob& b = q.job[q.jobs++];
        b = mxd::MGemmJob{A, W, C, D, N, N, D, 1, tiles};
        tiles += mxd::mgemm_tiles(N);
    };
    add(xq, lw.wq, Model::kQDim, b_q);
    add(xq, lw.wgate, Model::kQDim, b_gate);
    add(xk, lw.wk, Model::kKvDim, b_k);
    add(xv, lw.wv, Model::kKvDim, b_v);
    add(xq, lw.wr, H * DR, b_r);
    add(xq, lw.wsink, H, b_sink);
    if (lw.global) {
        add(xk, lw.k_dynw, KH * 4, b_dynk);
        add(xv, lw.v_dynw, KH * 4, b_dynv);
    }
    q.M = T;
    const int warps = 4;
    if (T > 16) mxd::k_dec_mgemm_rb<<<dim3(static_cast<unsigned>((tiles + warps - 1) / warps), static_cast<unsigned>((T + 15) / 16)), 32 * warps>>>(q);   // idea F3
    else
    mxd::k_dec_mgemm<<<static_cast<unsigned>((tiles + warps - 1) / warps), 32 * warps>>>(q);
    count();
}

// The controllers of the 3 attention inputs (q, k, v) of a looped layer application for a round. blend() runs
// 5 launches per input in sequence (pair norm, 3 GEMMs, blend with norm). Here each input has its own buffers,
// so the 3 down GEMMs are one launch and the 6 gain and forget GEMMs are one launch (k_dec_mgemm): 8 launches
// in place of 15. The statements of each output value are those of blend().
void RefEngine::Impl::n1_blend3(const LayerW& lw, const float* const* dests, int T) {
    const int G = Model::kGateRank;
    const int64_t R3 = n1.rows3;
    if (T > R3) throw std::runtime_error("decode round: more rows than the controller buffers hold");
    if (n1.fuse) {
        mxd::Pair3Args p{};
        for (int st = 0; st < 3; ++st) {
            p.dest[st] = dests[lw.global ? st : 0];
            p.msg[st] = msg[st];
            p.out[st] = n1.pair3 + st * R3 * 2 * D;
        }
        p.D = D;
        p.eps = 1e-6f;
        mxd::k_dec_pair3<<<dim3(static_cast<unsigned>(T), 3), 256>>>(p);
        count();
    } else
    for (int st = 0; st < 3; ++st) {
        const float* dest = dests[lw.global ? st : 0];
        uint16_t* pr = n1.pair3 + st * R3 * 2 * D;
        if (nodes.pair(dest, msg[st], pr, D, 1e-6f, T) > 0) {
            count();
        } else {
            mxk::k_pair_rms<<<T, 256>>>(dest, msg[st], pr, D, 1e-6f);
            count();
        }
    }
    const int warps = 4;
    {
        mxd::MGemmArgs q{};
        int tiles = 0;
        for (int st = 0; st < 3; ++st) {
            q.job[q.jobs++] = mxd::MGemmJob{n1.pair3 + st * R3 * 2 * D, lw.c_down[st], n1.chid3 + st * R3 * G, 2 * D, G, G, 2 * D, 1, tiles};
            tiles += mxd::mgemm_tiles(G);
        }
        q.M = T;
        if (T > 16) mxd::k_dec_mgemm_rb<<<dim3(static_cast<unsigned>((tiles + warps - 1) / warps), static_cast<unsigned>((T + 15) / 16)), 32 * warps>>>(q);   // idea F3
        else
        mxd::k_dec_mgemm<<<static_cast<unsigned>((tiles + warps - 1) / warps), 32 * warps>>>(q);
        count();
    }
    {
        mxd::MGemmArgs q{};
        int tiles = 0;
        for (int st = 0; st < 3; ++st) {
            q.job[q.jobs++] = mxd::MGemmJob{n1.chid3 + st * R3 * G, lw.c_gain[st], n1.cgain3 + st * R3 * D, G, D, D, G, 0, tiles};
            tiles += mxd::mgemm_tiles(D);
            q.job[q.jobs++] = mxd::MGemmJob{n1.chid3 + st * R3 * G, lw.c_forget[st], n1.cforget3 + st * R3 * D, G, D, D, G, 0, tiles};
            tiles += mxd::mgemm_tiles(D);
        }
        q.M = T;
        if (T > 16) mxd::k_dec_mgemm_rb<<<dim3(static_cast<unsigned>((tiles + warps - 1) / warps), static_cast<unsigned>((T + 15) / 16)), 32 * warps>>>(q);   // idea F3
        else
        mxd::k_dec_mgemm<<<static_cast<unsigned>((tiles + warps - 1) / warps), 32 * warps>>>(q);
        count();
    }
    if (n1.fuse) {
        mxd::Blend3Args p{};
        for (int st = 0; st < 3; ++st) {
            p.dest[st] = dests[lw.global ? st : 0];
            p.msg[st] = msg[st];
            p.gain[st] = n1.cgain3 + st * R3 * D;
            p.forget[st] = n1.cforget3 + st * R3 * D;
            p.w[st] = lw.attn_norm[st];
            p.out[st] = xin[st];
        }
        p.D = D;
        p.eps = Model::kRmsEps;
        mxd::k_dec_blend3<<<dim3(static_cast<unsigned>(T), 3), 256>>>(p);
        count();
        return;
    }
    for (int st = 0; st < 3; ++st) {
        const float* dest = dests[lw.global ? st : 0];
        const float* cg = n1.cgain3 + st * R3 * D;
        const float* cf = n1.cforget3 + st * R3 * D;
        if (nodes.blend(dest, msg[st], cg, cf, lw.attn_norm[st], xin[st], D, Model::kRmsEps, T) > 0) {
            count();
        } else {
            mxk::k_blend_norm<<<T, 256>>>(dest, msg[st], cg, cf, lw.attn_norm[st], xin[st], D, Model::kRmsEps);
            count();
        }
    }
}

void RefEngine::Impl::n1_tap(const uint16_t* src, int T, int tap) {
    const int64_t total = static_cast<int64_t>(T) * D;
    mxd::k_spec_tap<<<static_cast<unsigned>((total + 255) / 256), 256>>>(src, n1.taps, T, D, tap);
    count();
}

void RefEngine::Impl::n1_greedy(int rows) {
    mxd::k_dec_argmax<<<static_cast<unsigned>(rows), 1024>>>(d_logits, Model::kVocabPadded, Model::kVocab, n1.d_greedy);
    count();
    n1_cap(false);   // the last recorded segment of a round ends before the host reads the tokens
    cu(cudaMemcpy(n1.h_greedy, n1.d_greedy, static_cast<size_t>(rows) * 4, cudaMemcpyDeviceToHost), "copy greedy tokens");
    prof.host_syncs++;
}

// The routed expert ids of a round come to a page-locked host buffer; the host sorts the rows by expert (the
// function of the reference path) and one copy takes the three row maps to the device. In a round the three
// device pointers d_rowtok, d_rowflat and d_src2dst point into one buffer (BatchCore::decode_round).
void RefEngine::Impl::n1_route_plan(int T) {
    const size_t R = static_cast<size_t>(T) * 8;
    cu(cudaMemcpy(n1.pin_ids, d_ids, R * 4, cudaMemcpyDeviceToHost), "copy ids");
    prof.host_syncs++;
    sort_rows_by_expert(n1.pin_ids, T, 8, Model::kExperts, h_rows);
    memcpy(n1.pin_plan, h_rows.rowtok.data(), R * 4);
    memcpy(n1.pin_plan + R, h_rows.rowflat.data(), R * 4);
    memcpy(n1.pin_plan + 2 * R, h_rows.src2dst.data(), R * 4);
    cu(cudaMemcpy(d_rowtok, n1.pin_plan, 3 * R * 4, cudaMemcpyHostToDevice), "copy the row maps");
}

// ---------------------------------------------------------------------------------------------------------------
// Launch graphs of a round (idea L1, docs/DECODE_PATH.md). Only in a build of this file with the per-thread
// default stream (cmake/n1.cmake, library mx_n1_engine: CUDA_API_PER_THREAD_DEFAULT_STREAM and MX_N1_PT_STREAM):
// a launch on the legacy default stream can not be recorded.
// A round of R rows has 49 host steps that need the device result (48 x the expert ids of the router, then
// the greedy tokens). Between two host steps all launches have fixed arguments for a fixed R: they are recorded
// one time as a graph (a segment) and started with one call in later rounds. The grouped expert GEMMs are not
// recorded (their tile lists and grids change with the routing); they are launched as before.
#ifdef MX_N1_PT_STREAM
#define MX_N1_GRAPH 1
#endif
void RefEngine::Impl::n1_cap(bool begin) {
#ifdef MX_N1_GRAPH
    if (!n1.recording) return;
    if (begin) {
        if (n1.in_segment) throw std::runtime_error("launch graph: a segment is open");
        cu(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
        n1.in_segment = true;
        return;
    }
    if (!n1.in_segment) throw std::runtime_error("launch graph: no segment is open");
    cudaGraph_t g = nullptr;
    n1.in_segment = false;
    cu(cudaStreamEndCapture(cudaStreamPerThread, &g), "cudaStreamEndCapture");
    size_t nodes_n = 0;
    cu(cudaGraphGetNodes(g, nullptr, &nodes_n), "cudaGraphGetNodes");
    if (nodes_n == 0) throw std::runtime_error("launch graph: a segment recorded no launch (the launches did not go to the per-thread stream)");
    cudaGraphExec_t ex = nullptr;
    cu(cudaGraphInstantiate(&ex, g, 0), "cudaGraphInstantiate");
    cu(cudaGraphDestroy(g), "cudaGraphDestroy");
    static_cast<std::vector<cudaGraphExec_t>*>(n1.rec_out)->push_back(ex);
    cu(cudaGraphLaunch(ex, cudaStreamPerThread), "cudaGraphLaunch");
#else
    (void)begin;
#endif
}

// Idea L2 (node D2): launches with no data dependency between them. A recording from one stream makes a chain:
// each launch waits for the launch before it, and a small kernel costs about 19 us of device time in sequence.
// n1_par(0) keeps the dependencies of the stream at the start of a group; n1_par(1) ends a branch (its last
// launches are kept) and sets the dependencies back to those of the group start; n1_par(2) ends the last branch
// and makes the next launch wait for the last launches of all branches. The kernels and their arguments do not
// change, so the output does not change; the branches of a group must not read what another branch writes.
void RefEngine::Impl::n1_par(int what) {
#ifdef MX_N1_GRAPH
    if (!n1.recording || !n1.in_segment || !n1.par || !n1.spec) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    cu(cudaStreamGetCaptureInfo(cudaStreamPerThread, &st, nullptr, nullptr, &deps, nullptr, &nd), "cudaStreamGetCaptureInfo");
    if (st != cudaStreamCaptureStatusActive) throw std::runtime_error("launch graph: the recording is not active");
    if (what == 0) {
        n1.par_base.assign(deps, deps + nd);
        n1.par_tails.clear();
        return;
    }
    for (size_t i = 0; i < nd; ++i)
        if (std::find(n1.par_tails.begin(), n1.par_tails.end(), deps[i]) == n1.par_tails.end()) n1.par_tails.push_back(deps[i]);
    std::vector<cudaGraphNode_t>& next = what == 1 ? n1.par_base : n1.par_tails;
    cu(cudaStreamUpdateCaptureDependencies(cudaStreamPerThread, next.data(), nullptr, next.size(), cudaStreamSetCaptureDependencies), "cudaStreamUpdateCaptureDependencies");
#else
    (void)what;
#endif
}

// One round from the recorded segments: the host steps of forward() for a round (tokens and tau to the device,
// the routing of each layer application, the greedy tokens), the segments in place of all other launches.
void RefEngine::Impl::n1_replay(const int32_t* tokens, int T) {
#ifdef MX_N1_GRAPH
    const std::vector<cudaGraphExec_t>& seg = *static_cast<const std::vector<cudaGraphExec_t>*>(n1.play);
    for (int t = 0; t < T; ++t)
        if (tokens[t] < 0 || tokens[t] >= Model::kVocabPadded) throw std::runtime_error("forward: token id out of range");
    cu(cudaMemcpy(d_tok, tokens, static_cast<size_t>(T) * 4, cudaMemcpyHostToDevice), "copy tokens");
    for (int t = 0; t < T; ++t) h_tau[t] = log_scale_tau(n1.h_pos[t]);
    cu(cudaMemcpy(d_tau, h_tau.data(), static_cast<size_t>(T) * 4, cudaMemcpyHostToDevice), "copy tau");
    if (g1.round) {   // G1 hook: the round is one graph (the row plans and the expert launches are inside it)
        cur_visit = Model::kVisits;
        cu(cudaGraphLaunch(seg[0], cudaStreamPerThread), "cudaGraphLaunch");
        g1_count_round(T);
    } else {
    for (int v = 0; v < Model::kVisits; ++v) {
        cur_visit = v;
        cu(cudaGraphLaunch(seg[static_cast<size_t>(v)], cudaStreamPerThread), "cudaGraphLaunch");
        moe_route_host(T);
        moe_experts(L[kVisits[static_cast<size_t>(v)].layer], mlp_in, T);
    }
    cur_visit = Model::kVisits;
    cu(cudaGraphLaunch(seg[Model::kVisits], cudaStreamPerThread), "cudaGraphLaunch");
    }   // G1 hook end
    cu(cudaMemcpy(n1.h_greedy, n1.d_greedy, static_cast<size_t>(T) * 4, cudaMemcpyDeviceToHost), "copy greedy tokens");
    prof.host_syncs++;
    cu(cudaDeviceSynchronize(), "round");
    cu(cudaGetLastError(), "round kernels");
#else
    (void)tokens;
    (void)T;
    throw std::runtime_error("launch graph: not in this build");
#endif
}

// ---------------------------------------------------------------------------------------------------------------
struct BatchCore {
    using Clock = std::chrono::steady_clock;
    struct Slot {
        bool open = false;
        int stream = -1;        // stream number in the page pool
        int64_t pos = 0;
        int64_t mapped = 0;     // pages of the page table that are mapped (mapped backend)
    };

    BatchOptions opt;
    RefEngine::Impl core;
    StreamLayout lay;
    KvVmm vmm;
    bool mapped = false;
    std::string backend_note;
    char* slab = nullptr;       // slab region (one allocation)
    char* glob = nullptr;       // global region: reserved addresses (mapped) or one allocation (fixed)
    std::vector<CUmemGenericAllocationHandle> handles;
    std::unique_ptr<KvPool> pool;
    BatchMemPlan plan;
    std::vector<Slot> slots;
    int64_t* d_rowinfo = nullptr;          // [3, max_round_rows]: position, slab offset, global offset
    std::vector<int64_t> h_rowinfo;
    int32_t* d_greedy = nullptr;
    int32_t* d_rplan = nullptr;            // [3, max_round_rows x 8]: the row maps of a round
    int32_t* pin = nullptr;                // page-locked host memory: [4, max_round_rows x 8]
    std::vector<int32_t> h_greedy, h_tokens;
    int max_rows = 0;
    uint64_t map_calls = 0;
    double map_ms = 0;
    // Node D2: verify round. Runs of the last verify round (commit_round uses them).
    static constexpr int64_t kSpecRunMaxPos = 2048;   // below this position the global layers use k_spec_attn_run (an estimate between the 2 measured contexts)
    struct Run {
        int slot = 0, t0 = 0, len = 0;
    };
    std::vector<Run> runs;
    bool runs_open = false;
    int32_t *d_rowj = nullptr, *d_runinfo = nullptr;
    std::vector<int32_t> h_rowj, h_runinfo;
    uint16_t *sv_conv = nullptr, *sv_kv = nullptr, *taps = nullptr;
    mxd::SpecRow* d_crow = nullptr;
    mxd::SpecRun* d_crun = nullptr;
    std::vector<mxd::SpecRow> h_crow;
    std::vector<mxd::SpecRun> h_crun;
    double commit_ms = 0;
    using DraftBatch = DraftBatchT<RefEngine::Impl>;
    std::unique_ptr<DraftBatch> draft;     // batched draft model (attach_draft)
    std::vector<int32_t> dc_src, dc_slot;
    std::vector<int64_t> dc_pos;
    // Launch graphs per row count R: round 1 runs direct (first use of each kernel), round 2 is recorded, later
    // rounds are replayed. Only rounds that give greedy tokens and no host logits, with the profiler off.
    struct RoundGraphs {
        int rounds = 0;
        bool ready = false;
        std::vector<cudaGraphExec_t> seg;
    };
    std::vector<RoundGraphs> graphs, spec_graphs;
    bool graph_on = false, spec_graph_on = false;
    uint64_t replayed = 0, recorded = 0;
    BatchCkpt ckpt;   // C1 hook: checkpoint and rewind of a slot
    // Node G2 (src/spec/g2_graphs.hpp): a verify round with short runs gets padding rows and uses the launch graph
    // of its run count. MX_G2_SHORT=0: the present path.
    G2Switches g2_sw;
    G2ShortCounters g2_cnt;
    G2ShortPlan<RoundRow> g2_plan;
    // S1 hook (prefill node S1, src/engine/s1_prefill.hpp): rows of the key scratch and the larger prefill chunk.
    S1Switches s1_sw;
    S1Facts s1_facts;
    S1Plan s1_plan_;
    S1Counters s1_cnt;
    std::string s1_json() const { return s1_stats_json(s1_sw, s1_facts, s1_plan_, s1_cnt, core.maxkeys); }
    // S1 hook end
    // Node S1: sampled speculative rounds (kernels/spec_sample.cuh). Target weights and descriptors per round row,
    // the runs of the accept kernel and their results. Allocated at the first use: max_round_rows x 200,058 x 4 B.
    float* ss_wp = nullptr;
    spec::SsDesc* ss_dp = nullptr;
    spec::SsRowJob* ss_job = nullptr;
    spec::SsRun* ss_run = nullptr;
    spec::SsRunOut* ss_out = nullptr;
    std::vector<spec::SsRowJob> h_ssjob, h_ssdjob;
    std::vector<spec::SsRun> h_ssrun;
    std::vector<spec::SsRunOut> h_ssout;
    std::vector<spec::SsDesc> h_ssdesc;
    std::vector<int32_t> ss_dindex, ss_dtok;   // per slot: its stream index in the last sampled draft step (-1: none); the drafts of that step [S, 7]
    int last_round_rows = 0;                   // rows of the last decode or verify round (their logits are on the device)
    double sample_ms = 0;
    float draft_t_factor = 1.0f;               // MX_SPEC_DRAFT_T: draft temperature = request temperature x this factor
    int draft_coarse = spec::kSsDraftCoarse;   // MX_SPEC_DRAFT_COARSE: bisection passes of top-k / top-p in a draft row (0: exact form)
    void ss_buffers() {
        if (ss_wp) return;
        const size_t M = static_cast<size_t>(opt.max_round_rows);
        ss_wp = core.alloc<float>(M * Model::kVocab);
        ss_dp = core.alloc<spec::SsDesc>(M);
        ss_job = core.alloc<spec::SsRowJob>(M);
        ss_run = core.alloc<spec::SsRun>(M);
        ss_out = core.alloc<spec::SsRunOut>(M);
    }
    void drop_graphs() {
        for (std::vector<RoundGraphs>* gs : {&graphs, &spec_graphs})
            for (RoundGraphs& g : *gs) {
                for (cudaGraphExec_t e : g.seg) cudaGraphExecDestroy(e);
                g = RoundGraphs{};
            }
    }

    explicit BatchCore(const BatchOptions& o) : opt(o) {
        if (opt.streams < 1 || opt.max_chunk < 1 || opt.stream_ctx < 1) throw std::runtime_error("BatchEngine: streams, max_chunk and stream_ctx must be positive");
        if (opt.max_round_rows <= 0) opt.max_round_rows = opt.spec ? opt.streams * 8 : opt.streams;
        lay = StreamLayout::make(opt.streams, opt.stream_ctx, opt.page_tokens);
        // S1 hook begin: the plan of prefill node S1. Without it: max_rows = max(max_chunk, max_round_rows).
        s1_sw = read_s1_switches([](const char* n) { return static_cast<const char*>(std::getenv(n)); });
        s1_facts.attn_def = opt.attn_def;
        s1_facts.attn_on = core.nodes.sw.on[kNkAttn];
        s1_facts.attn3_reg = core.nodes.sw.attn3_reg;
        s1_facts.check = core.nodes.sw.check;
        s1_facts.heads = Model::kHeads;
        s1_facts.kv_heads = Model::kKvHeads;
        s1_facts.window = Model::kWindow;
        s1_facts.local_cap = Model::kWindow;
        s1_facts.stream_ctx = lay.stream_ctx;
        s1_facts.max_chunk = opt.max_chunk;
        s1_facts.max_round_rows = opt.max_round_rows;
        s1_facts.idle_chunk = opt.idle_chunk;
        s1_plan_ = s1_plan(s1_sw, s1_facts);
        max_rows = s1_plan_.max_rows;
        // S1 hook end
        const int64_t limit = static_cast<int64_t>(opt.mem_limit_gib * 1073741824.0);

        EngineOptions& eo = core.opt;
        eo.model_dir = opt.model_dir;
        eo.scalar_gemm = opt.scalar_gemm;
        eo.expert_weights = opt.expert_weights;
        eo.mem_limit_gib = opt.mem_limit_gib;
        if (!attn_def_valid(opt.attn_def)) throw std::runtime_error("BatchEngine: attn_def must be 1, 2 or 3");   // D5 hook; A3v3 hook: 3 (engine/attn_v3.hpp)
        eo.attn_def = opt.attn_def;   // D5 hook: 1 = no change
        // The plan check of load() is that of the single-stream engine (its caches grow with max_ctx): give it
        // the smallest sizes here; the plan of this engine is checked below with the measured allocations.
        eo.max_ctx = 1;
        eo.max_chunk = 1;
        core.nodes.sw.logit_rows = 1;
        core.load();
        eo.max_ctx = lay.stream_ctx;
        eo.max_chunk = max_rows;
        // The logits of a prefill chunk are those of its last row; a round needs one row per stream.
        core.nodes.sw.logit_rows = opt.max_round_rows;
        core.n1.batch = true;
        // MX_DEC_V2="c:v,c:v,...": kernel variants of a round per class (BatchEngine::set_round_variant).
        if (const char* e = std::getenv("MX_DEC_V2")) {
            int c = 0, v = 0, used = 0;
            for (const char* p = e; *p;) {
                if (std::sscanf(p, "%d:%d%n", &c, &v, &used) != 2 || c < 0 || c > 5 || v < -1 || v >= (c < 4 ? kDense2Count : kExpert2Count))
                    throw std::runtime_error("MX_DEC_V2 must be a list class:variant,...");
                if (c < 4) core.n1.dense2[c] = v;
                else core.n1.expert2[c - 4] = v;
                p += used;
                if (*p == ',') ++p;
            }
        }
        // MX_DEC_MGEMM=0: one launch per attention projection (the fast dense kernel) in a round.
        {
            const char* e = std::getenv("MX_DEC_MGEMM");
            if (e && !((e[0] == '0' || e[0] == '1') && e[1] == 0)) throw std::runtime_error("MX_DEC_MGEMM must be 0 or 1");
            core.n1.mgemm = !core.nodes.sw.ref && !(e && e[0] == '0');
        }
        // MX_DEC_FUSE=0: no fused launches in a round (K/V, combine + convolution, controller norms).
        {
            const char* e = std::getenv("MX_DEC_FUSE");
            if (e && !((e[0] == '0' || e[0] == '1') && e[1] == 0)) throw std::runtime_error("MX_DEC_FUSE must be 0 or 1");
            core.n1.fuse = !core.nodes.sw.ref && !(e && e[0] == '0');
        }
        // Attention kernel of a round. MX_REF=1: the structure of the reference kernel. MX_DEC_ATTN=0: the same;
        // 1: one CTA per (row, key group) (k_dec_attn_grp); 2 (default): the same with staged blocks (k_dec_attn_blk).
        {
            const char* e = std::getenv("MX_DEC_ATTN");
            if (e && !((e[0] >= '0' && e[0] <= '2') && e[1] == 0)) throw std::runtime_error("MX_DEC_ATTN must be 0, 1 or 2");
            core.n1.attn_kind = core.nodes.sw.ref ? 0 : (e ? e[0] - '0' : 2);
        }
        // The key scratch has one row of heads x keys floats per row. The reference attention kernel and the fast
        // attention kernels of definition 1 keep the key weights of each chunk row there; the round kernels use the
        // rows of a round. S1 hook: the rows of the plan of prefill node S1 (the round rows when no prefill kernel
        // reads the scratch; else max_rows, as before).
        core.n1.scratch_rows = s1_plan_.scratch_rows;
        // The reference expert path needs a scratch of 128 dequantised experts (1.36 GB). The fast expert kernels
        // decode the stored weights; they compute the kExact definition. When they are on, one slot is enough
        // (a layer application that still takes the reference path with more slots stops with an error).
        core.n1.one_wslot = !opt.scalar_gemm && opt.expert_weights == ExpertWeightDef::kExact && core.fast.sw.on[kFastExpertNvfp4] &&
                            core.fast.sw.on[kFastExpertMxfp8];
        core.alloc_buffers();
        core.g1_init(opt.max_round_rows);   // G1 hook: the device buffers of the row plan of a round (about 30 KiB)
        if (opt.attn_def == 2) core.d5.init();   // D5 hook: the round buffers of the version 2 attention kernels

        d_rowinfo = core.alloc<int64_t>(3 * static_cast<size_t>(opt.max_round_rows));
        h_rowinfo.resize(3 * static_cast<size_t>(opt.max_round_rows));
        d_greedy = core.alloc<int32_t>(static_cast<size_t>(opt.max_round_rows));
        h_greedy.resize(static_cast<size_t>(opt.max_round_rows));
        h_tokens.resize(static_cast<size_t>(opt.max_round_rows));
        d_rplan = core.alloc<int32_t>(3 * 8 * static_cast<size_t>(opt.max_round_rows));
        {
            // MX_SPEC_MGEMM=1 (idea F3, default 0 until measured): the fused projection and controller launches for
            // rounds of more than 16 rows too (verify rounds).
            // 1: the controller launches only (idea F3a); 2: the projections too (idea F3: measured slower, off).
            const char* e = std::getenv("MX_SPEC_MGEMM");
            if (e && !((e[0] >= '0' && e[0] <= '2') && e[1] == 0)) throw std::runtime_error("MX_SPEC_MGEMM must be 0, 1 or 2");
            if (opt.spec && core.n1.mgemm && !(e && e[0] == '0')) core.n1.mg_rows_ctrl = opt.max_round_rows;   // default 1 for an engine with verify rounds
            if (e && e[0] == '2') core.n1.mg_rows = opt.max_round_rows;
            const size_t R3 = static_cast<size_t>(std::min(opt.max_round_rows, core.n1.mg_rows_ctrl));
            core.n1.rows3 = static_cast<int64_t>(R3);
            core.n1.pair3 = core.alloc<uint16_t>(3 * R3 * 2 * D);
            core.n1.chid3 = core.alloc<uint16_t>(3 * R3 * Model::kGateRank);
            core.n1.cgain3 = core.alloc<float>(3 * R3 * D);
            core.n1.cforget3 = core.alloc<float>(3 * R3 * D);
        }
        {
            const char* e = std::getenv("MX_DEC_PIN");   // 0: the copies of the reference path (pageable host buffers, 3 copies)
            if (e && !((e[0] == '0' || e[0] == '1') && e[1] == 0)) throw std::runtime_error("MX_DEC_PIN must be 0 or 1");
            if (!core.nodes.sw.ref && !(e && e[0] == '0')) {
                void* hp = nullptr;
                cu(cudaMallocHost(&hp, 4 * 8 * static_cast<size_t>(opt.max_round_rows) * 4), "cudaMallocHost");
                pin = static_cast<int32_t*>(hp);
            }
        }
        if (opt.spec) {
            static_assert(mxd::kSpecVisits == Model::kVisits, "kSpecVisits");
            const size_t RM = static_cast<size_t>(opt.max_round_rows);
            const size_t per = 2 * static_cast<size_t>(Model::kKvDim) + 2 * static_cast<size_t>(D);
            d_rowj = core.alloc<int32_t>(RM);
            h_rowj.resize(RM);
            sv_conv = core.alloc<uint16_t>(static_cast<size_t>(Model::kVisits) * per * RM);
            sv_kv = core.alloc<uint16_t>(static_cast<size_t>(Model::kVisits) * 2 * RM * Model::kKvDim);
            taps = core.alloc<uint16_t>(static_cast<size_t>(max_rows) * 4 * D);
            d_crow = core.alloc<mxd::SpecRow>(RM);
            d_crun = core.alloc<mxd::SpecRun>(static_cast<size_t>(opt.streams));
            d_runinfo = core.alloc<int32_t>(36 * static_cast<size_t>(opt.streams));   // parts of 8, 4 and 2 rows: [3 kinds][3][4 S]
            core.n1.sub_stride = 4 * opt.streams;
            core.n1.d_sub8 = d_runinfo;
            core.n1.d_sub4 = d_runinfo + 12 * static_cast<size_t>(opt.streams);
            core.n1.d_sub2 = d_runinfo + 24 * static_cast<size_t>(opt.streams);
            {
                // Attention kernel of a verify round: rows of a run per CTA (ideas F5b, F5c). 0: one CTA per (row, key
                // group); 8: one CTA per (run, key group); 4, 2: CTAs for parts of 4 or 2 rows of a run.
                // MX_SPEC_ATTN: the local layers and, below kSpecRunMaxPos positions, the global layers.
                // MX_SPEC_ATTN_LONG: the global layers above that. Default of both: the rule of n1_attn.
                // Measured: 8 against 0 is 1.0 ms faster per round at 16 streams x 0.65K and 21.7 ms slower at 4 streams x 19K.
                auto rows_per_cta = [](const char* name) {
                    const char* e = std::getenv(name);
                    if (e && !((e[0] == '0' || e[0] == '2' || e[0] == '4' || e[0] == '8') && e[1] == 0)) throw std::runtime_error(std::string(name) + " must be 0, 2, 4 or 8");
                    return e ? e[0] - '0' : -1;
                };
                core.n1.spec_attn = rows_per_cta("MX_SPEC_ATTN");
                core.n1.spec_attn_long = rows_per_cta("MX_SPEC_ATTN_LONG");
            }
            {
                const char* e = std::getenv("MX_SPEC_FUSE");   // 0: separate K/V and combine launches in a verify round (idea F4 off)
                if (e && !((e[0] == '0' || e[0] == '1') && e[1] == 0)) throw std::runtime_error("MX_SPEC_FUSE must be 0 or 1");
                core.n1.spec_fuse = core.n1.fuse && !(e && e[0] == '0');
            }
            {
                const char* e = std::getenv("MX_SPEC_PAR");   // 0: a chain of launches in the launch graph of a verify round (idea L2 off)
                if (e && !((e[0] == '0' || e[0] == '1') && e[1] == 0)) throw std::runtime_error("MX_SPEC_PAR must be 0 or 1");
                core.n1.par = !(e && e[0] == '0') && core.n1.spec_fuse;   // with the fused K/V launch only (its kernel shares no scratch with the q and r kernels)
            }
            core.n1.sv_conv = sv_conv;
            core.n1.sv_kv = sv_kv;
            core.n1.sv_rows = static_cast<int64_t>(RM);
            core.n1.taps = taps;
            core.n1.d_rowj = d_rowj;
        }
        // Plain rounds: one set of graphs per attention form of the global layers (short or long context, node D3).
        // A recorded graph holds the kernels of the form of its recording, so the form is part of the index.
        // G1 hook: a second set of each for the rounds with the device row plan (one graph for a round).
        graphs.resize(4 * (static_cast<size_t>(opt.max_round_rows) + 1));
        spec_graphs.resize(2 * (static_cast<size_t>(opt.max_round_rows) + 1));
        {
            const char* e = std::getenv("MX_SPEC_GRAPH");   // 0: no launch graphs for verify rounds
            if (e && !((e[0] == '0' || e[0] == '1') && e[1] == 0)) throw std::runtime_error("MX_SPEC_GRAPH must be 0 or 1");
            spec_graph_on = !(e && e[0] == '0');
        }
        g2_sw = read_g2_switches([](const char* n) { return static_cast<const char*>(std::getenv(n)); });   // node G2
        if (const char* e = std::getenv("MX_SPEC_DRAFT_T")) {   // node S1: draft temperature factor of sampled rounds (default 1)
            draft_t_factor = static_cast<float>(std::atof(e));
            if (!(draft_t_factor >= 0.05f && draft_t_factor <= 4.0f)) throw std::runtime_error("MX_SPEC_DRAFT_T must be in 0.05..4");
        }
        if (const char* e = std::getenv("MX_SPEC_DRAFT_COARSE")) {
            draft_coarse = std::atoi(e);
            if (draft_coarse < 0 || draft_coarse > 64) throw std::runtime_error("MX_SPEC_DRAFT_COARSE must be in 0..64");
        }
#ifdef MX_N1_GRAPH
        {
            const char* e = std::getenv("MX_DEC_GRAPH");   // 0: no launch graphs
            if (e && !((e[0] == '0' || e[0] == '1') && e[1] == 0)) throw std::runtime_error("MX_DEC_GRAPH must be 0 or 1");
            graph_on = pin != nullptr && !(e && e[0] == '0');
        }
#endif
        if (opt.checkpoints) ckpt.init(core, lay);   // C1 hook: the shadow slabs, before the memory plan
        slab = reinterpret_cast<char*>(core.alloc<uint8_t>(static_cast<size_t>(lay.slab_bytes())));
        const int64_t used = static_cast<int64_t>(core.alloc_bytes) - lay.slab_bytes();

        plan = plan_batch_memory(lay, limit, used, static_cast<int64_t>(opt.reserve_gib * 1073741824.0), opt.pool_tokens);
        if (!plan.ok) throw std::runtime_error("BatchEngine: the KV pool does not fit below the memory limit");
        if (opt.kv_backend != 2) {
            mapped = vmm.init() && vmm.granularity() > 0 && lay.block_bytes() % vmm.granularity() == 0 && vmm.reserve(lay.glob_bytes(), &glob);
            if (mapped) {
                handles.reserve(static_cast<size_t>(plan.pages) * StreamLayout::kBlocksPerPage);
                for (int64_t i = 0; mapped && i < plan.pages * StreamLayout::kBlocksPerPage; ++i) {
                    CUmemGenericAllocationHandle h = 0;
                    if (vmm.create(lay.block_bytes(), &h)) handles.push_back(h);
                    else mapped = false;
                }
                if (!mapped) free_mapped();
            }
            if (!mapped) {
                backend_note = "mapped pages not possible: " + vmm.why();
                if (opt.kv_backend == 1) throw std::runtime_error("BatchEngine: " + backend_note);
            }
        }
        if (!mapped) {
            // Fixed backend: one region per slot, all of it allocated. The pool is streams x stream_ctx.
            const int64_t pages = static_cast<int64_t>(lay.streams) * lay.pages_per_stream();
            if (pages > plan.pages && opt.pool_tokens == 0) {
                // Make the regions smaller until they fit.
                const int64_t per = plan.pages / lay.streams;
                if (per < 1) throw std::runtime_error("BatchEngine: the fixed KV regions do not fit below the memory limit");
                lay = StreamLayout::make(opt.streams, per * lay.page_tokens, lay.page_tokens);
                core.opt.max_ctx = lay.stream_ctx;
            } else if (pages > plan.pages) {
                throw std::runtime_error("BatchEngine: the fixed KV regions do not fit below the memory limit");
            }
            plan.pages = static_cast<int64_t>(lay.streams) * lay.pages_per_stream();
            plan.pool_bytes = plan.pages * page_bytes(lay.page_tokens);
            plan.pool_tokens = plan.pages * lay.page_tokens;
            glob = reinterpret_cast<char*>(core.alloc<uint8_t>(static_cast<size_t>(lay.glob_bytes())));
            if (backend_note.empty()) backend_note = "fixed regions (requested)";
        }
        pool = std::make_unique<KvPool>(plan.pages, lay.page_tokens, lay.streams);
        slots.resize(static_cast<size_t>(lay.streams));
        cu(cudaDeviceSynchronize(), "BatchEngine init");
    }

    ~BatchCore() {
        cudaDeviceSynchronize();
        if (g2_sw.stats) std::fprintf(stderr, "%s\n", g2_stats_json(g2_sw, g2_cnt, draft ? &draft->g2 : nullptr).c_str());   // node G2
        if (core.nodes.sw.stats) std::fprintf(stderr, "%s\n", s1_json().c_str());   // S1 hook
        drop_graphs();
        if (mapped) {
            for (size_t s = 0; s < slots.size(); ++s)
                if (slots[s].open) unmap_slot(static_cast<int>(s));
            free_mapped();
        }
        core.s1_guard_report();   // S1 guard: one line on stderr when MX_S1_GUARD=1
        for (void* p : core.allocs) cudaFree(p);
        if (pin) cudaFreeHost(pin);
    }
    void free_mapped() {
        for (CUmemGenericAllocationHandle h : handles) vmm.release(h);
        handles.clear();
        if (glob) vmm.free_range(glob, lay.glob_bytes());
        glob = nullptr;
    }

    Slot& slot(int s) {
        if (s < 0 || s >= lay.streams) throw std::runtime_error("BatchEngine: bad slot");
        return slots[static_cast<size_t>(s)];
    }
    Slot& open_slot(int s) {
        Slot& sl = slot(s);
        if (!sl.open) throw std::runtime_error("BatchEngine: the slot is not open");
        return sl;
    }

    bool open(int s, int64_t reserve_tokens) {
        Slot& sl = slot(s);
        if (sl.open) throw std::runtime_error("BatchEngine: the slot is open");
        if (reserve_tokens > lay.stream_ctx) return false;
        const int st = pool->open_stream(reserve_tokens);
        if (st < 0) return false;
        sl = Slot{};
        sl.open = true;
        sl.stream = st;
        cu(cudaMemset(slab + lay.slab_off(s) + conv_offset(0), 0, static_cast<size_t>(KvGeometry::kConvBytes)), "clear the convolution state");
        cu(cudaDeviceSynchronize(), "open");   // the caller can be another thread than the one that runs the rounds
        return true;
    }

    void unmap_slot(int s) {
        Slot& sl = slots[static_cast<size_t>(s)];
        for (int64_t i = 0; i < sl.mapped; ++i)
            for (int b = 0; b < StreamLayout::kBlocksPerPage; ++b)
                if (!vmm.unmap(glob + lay.glob_off(s) + lay.block_off(b / 2, b % 2, i), lay.block_bytes())) throw std::runtime_error("BatchEngine: " + vmm.why());
        sl.mapped = 0;
    }

    void release(int s) {
        Slot& sl = slot(s);
        if (!sl.open) return;
        cu(cudaDeviceSynchronize(), "release");
        if (mapped) unmap_slot(s);
        pool->close_stream(sl.stream);
        sl = Slot{};
        ckpt.drop(s);   // C1 hook
    }

    // Commits `count` more positions of slot s in the pool and maps the new pages.
    void grow(int s, int64_t count) {
        Slot& sl = open_slot(s);
        if (sl.pos + count > lay.stream_ctx) throw std::runtime_error("BatchEngine: the stream is above stream_ctx");
        if (!pool->append(sl.stream, count)) throw std::runtime_error("BatchEngine: the KV pool is full");
        if (!mapped) return;
        const std::vector<int32_t>& table = pool->page_table(sl.stream);
        if (static_cast<int64_t>(table.size()) == sl.mapped) return;
        const auto t0 = Clock::now();
        for (int64_t i = sl.mapped; i < static_cast<int64_t>(table.size()); ++i)
            for (int b = 0; b < StreamLayout::kBlocksPerPage; ++b) {
                const CUmemGenericAllocationHandle h = handles[static_cast<size_t>(StreamLayout::handle_index(table[static_cast<size_t>(i)], b / 2, b % 2))];
                if (!vmm.map(glob + lay.glob_off(s) + lay.block_off(b / 2, b % 2, i), lay.block_bytes(), h)) throw std::runtime_error("BatchEngine: " + vmm.why());
                ++map_calls;
            }
        sl.mapped = static_cast<int64_t>(table.size());
        map_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    // Points the per-application state of the forward code at slot s.
    void bind(int s) {
        char* sb = slab + lay.slab_off(s);
        char* gb = glob + lay.glob_off(s);
        for (int v = 0; v < Model::kVisits; ++v) {
            VisitState& vs = core.V[v];
            char* cb = visit_is_global(v) ? gb : sb;
            vs.kcache = reinterpret_cast<uint16_t*>(cb + lay.cache_off(v, 0));
            vs.vcache = reinterpret_cast<uint16_t*>(cb + lay.cache_off(v, 1));
            vs.cap = lay.cache_cap(v);
            vs.st_k = reinterpret_cast<uint16_t*>(sb + lay.conv_off(v, 0));
            vs.st_v = reinterpret_cast<uint16_t*>(sb + lay.conv_off(v, 1));
            vs.st_attn = reinterpret_cast<uint16_t*>(sb + lay.conv_off(v, 2));
            vs.st_mlp = reinterpret_cast<uint16_t*>(sb + lay.conv_off(v, 3));
        }
    }

    const float* prefill_chunk(int s, const int32_t* ids, int n, bool want_logits) {
        Slot& sl = open_slot(s);
        if (n < 1 || n > std::max(opt.max_chunk, s1_plan_.idle_chunk)) throw std::runtime_error("BatchEngine: prefill rows out of range");   // S1 hook: the larger chunk
        grow(s, n);
        bind(s);
        core.pos = sl.pos;
        core.n1.round_rows = 0;
        core.n1.skip_host_logits = false;
        core.n1.d_greedy = nullptr;
        last_round_rows = 0;   // node S1: the device logits are not the rows of a round
        const float* lg = core.forward(ids, n, want_logits ? RefEngine::kLastRow : RefEngine::kNoLogits);
        if (draft) {   // node D2: the context of the draft model for the rows of the chunk
            dc_src.resize(static_cast<size_t>(n));
            dc_slot.assign(static_cast<size_t>(n), s);
            dc_pos.resize(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                dc_src[static_cast<size_t>(i)] = i;
                dc_pos[static_cast<size_t>(i)] = sl.pos + i;
            }
            draft->commit(taps, dc_src.data(), dc_slot.data(), dc_pos.data(), n);
        }
        sl.pos += n;
        // S1 hook: counters of the prefill chunks.
        ++s1_cnt.chunks;
        s1_cnt.rows += static_cast<uint64_t>(n);
        if (n > opt.max_chunk) {
            ++s1_cnt.big_chunks;
            s1_cnt.big_rows += static_cast<uint64_t>(n);
        }
        return lg;
    }

    const float* decode_round(const RoundRow* rows, int R, int32_t* greedy_out, bool host_logits) {
        if (R < 1 || R > opt.max_round_rows) throw std::runtime_error("BatchEngine: round rows out of range");
        std::vector<char> seen(static_cast<size_t>(lay.streams), 0);
        for (int r = 0; r < R; ++r) {
            open_slot(rows[r].slot);
            if (seen[static_cast<size_t>(rows[r].slot)]) throw std::runtime_error("BatchEngine: two rows of one slot in a plain round");
            seen[static_cast<size_t>(rows[r].slot)] = 1;
        }
        const size_t M = static_cast<size_t>(opt.max_round_rows);
        core.n1.max_pos = 0;
        for (int r = 0; r < R; ++r) {
            const int s = rows[r].slot;
            grow(s, 1);
            core.n1.max_pos = std::max(core.n1.max_pos, slots[static_cast<size_t>(s)].pos);
            h_rowinfo[static_cast<size_t>(r)] = slots[static_cast<size_t>(s)].pos;
            h_rowinfo[M + static_cast<size_t>(r)] = lay.slab_off(s);
            h_rowinfo[2 * M + static_cast<size_t>(r)] = lay.glob_off(s);
            h_tokens[static_cast<size_t>(r)] = rows[r].token;
        }
        cu(cudaMemcpy(d_rowinfo, h_rowinfo.data(), h_rowinfo.size() * 8, cudaMemcpyHostToDevice), "copy round rows");
        if (opt.attn_def == 2 && core.d5.set_long(core.n1.max_pos >= kSpecRunMaxPos)) drop_graphs();   // D5 hook: a recorded graph holds the launch geometry of the context class
        bind(0);   // the base stream of the row offsets
        core.pos = 0;
        core.n1.round_rows = R;
        core.n1.h_pos = h_rowinfo.data();
        core.n1.d_pos = d_rowinfo;
        core.n1.d_slab_off = d_rowinfo + M;
        core.n1.d_glob_off = d_rowinfo + 2 * M;
        core.n1.skip_host_logits = !host_logits;
        core.n1.d_greedy = greedy_out ? d_greedy : nullptr;
        core.n1.h_greedy = h_greedy.data();
        // The row maps of the round: one device buffer, packed for R rows.
        int32_t* const keep[3] = {core.d_rowtok, core.d_rowflat, core.d_src2dst};
        if (pin) {
            core.n1.pin_ids = pin;
            core.n1.pin_plan = pin + 8 * static_cast<size_t>(opt.max_round_rows);
            core.d_rowtok = d_rplan;
            core.d_rowflat = d_rplan + 8 * static_cast<size_t>(R);
            core.d_src2dst = d_rplan + 16 * static_cast<size_t>(R);
        }
        auto restore = [&]() {
            core.g1.round = false;   // G1 hook
            core.n1.round_rows = 0;
            core.d_rowtok = keep[0];
            core.d_rowflat = keep[1];
            core.d_src2dst = keep[2];
        };
        const float* lg = nullptr;
        const size_t long_set = (core.d3.sw.on && core.n1.max_pos + 1 >= core.d3.sw.min_keys) ? static_cast<size_t>(opt.max_round_rows) + 1 : 0;
        core.g1_round_begin(R);   // G1 hook: sets core.g1.round (the row plan of the experts on the device, one graph for the round)
        const size_t g1_set = core.g1.round ? 2 * (static_cast<size_t>(opt.max_round_rows) + 1) : 0;
        const int want_segs = core.g1.round ? 1 : Model::kVisits + 1;   // G1 hook end
        RoundGraphs* rg = (graph_on && greedy_out && !host_logits && !core.prof.enabled) ? &graphs[g1_set + long_set + static_cast<size_t>(R)] : nullptr;
        try {
            if (rg && rg->ready) {
                core.n1.play = &rg->seg;
                core.n1_replay(h_tokens.data(), R);
                ++replayed;
            } else {
                if (rg && rg->rounds >= 1) {
                    rg->seg.clear();
                    core.n1.rec_out = &rg->seg;
                    core.n1.recording = true;
                }
                lg = core.forward(h_tokens.data(), R, RefEngine::kAllRows);
                if (core.n1.recording) {
                    core.n1.recording = false;
                    if (core.n1.in_segment || static_cast<int>(rg->seg.size()) != want_segs) throw std::runtime_error("launch graph: unexpected number of segments");
                    rg->ready = true;
                    ++recorded;
                }
                if (rg) rg->rounds++;
            }
        } catch (...) {
            if (core.n1.in_segment) {
                cudaGraph_t g = nullptr;
                cudaStreamEndCapture(cudaStreamPerThread, &g);
                if (g) cudaGraphDestroy(g);
                core.n1.in_segment = false;
            }
            core.n1.recording = false;
            restore();
            throw;
        }
        restore();
        if (draft) {   // node D2: a plain round keeps the context of the draft model complete
            dc_src.resize(static_cast<size_t>(R));
            dc_slot.resize(static_cast<size_t>(R));
            dc_pos.resize(static_cast<size_t>(R));
            for (int r = 0; r < R; ++r) {
                dc_src[static_cast<size_t>(r)] = r;
                dc_slot[static_cast<size_t>(r)] = rows[r].slot;
                dc_pos[static_cast<size_t>(r)] = slots[static_cast<size_t>(rows[r].slot)].pos;
            }
            draft->commit(taps, dc_src.data(), dc_slot.data(), dc_pos.data(), R);
        }
        for (int r = 0; r < R; ++r) slots[static_cast<size_t>(rows[r].slot)].pos += 1;
        last_round_rows = R;   // node S1
        if (greedy_out) memcpy(greedy_out, h_greedy.data(), static_cast<size_t>(R) * 4);
        return host_logits ? lg : nullptr;
    }

    // Verify round (node D2): see batch_engine.hpp. The forward code runs with n1.spec: the round kernels read
    // the state of the streams and write the round save buffers only.
    const float* verify_round(const RoundRow* rows, int R, int32_t* greedy_out, bool host_logits) {
        if (!opt.spec) throw std::runtime_error("BatchEngine: verify_round needs BatchOptions::spec");
        if (R < 1 || R > opt.max_round_rows) throw std::runtime_error("BatchEngine: round rows out of range");
        // G2 hook (src/spec/g2_graphs.hpp): a round with short runs that can use a launch graph runs with padding
        // rows (each run 8 rows). The rows of the caller keep their bits; `runs` gets the true lengths at the end.
        const int g2_R0 = R;
        const uint64_t g2_rep0 = replayed;
        const G2ShortResult g2_res = g2_short_plan(
            g2_sw, graph_on && spec_graph_on && greedy_out && !host_logits && !core.prof.enabled, rows, R, opt.max_round_rows, lay.streams,
            [&](int s) { return slots[static_cast<size_t>(s)].open ? lay.stream_ctx - slots[static_cast<size_t>(s)].pos : int64_t{0}; }, g2_plan);
        if (g2_res == kG2Padded) {
            rows = g2_plan.rows.data();
            R = static_cast<int>(g2_plan.rows.size());
        }
        g2_cnt.add(g2_res, R - g2_R0);
        // G2 hook end
        const size_t M = static_cast<size_t>(opt.max_round_rows);
        std::vector<char> seen(static_cast<size_t>(lay.streams), 0);
        runs.clear();
        runs_open = false;
        core.n1.max_pos = 0;
        for (int r = 0; r < R; ++r) {
            const int s = rows[r].slot;
            const Slot& sl = open_slot(s);
            if (runs.empty() || runs.back().slot != s) {
                if (seen[static_cast<size_t>(s)]) throw std::runtime_error("BatchEngine: the rows of one slot must be adjacent in a verify round");
                seen[static_cast<size_t>(s)] = 1;
                runs.push_back(Run{s, r, 0});
            }
            Run& run = runs.back();
            const int j = run.len++;
            if (run.len > 8) throw std::runtime_error("BatchEngine: more than 8 rows of one slot in a verify round");
            if (sl.pos + j >= lay.stream_ctx) throw std::runtime_error("BatchEngine: the stream is above stream_ctx");
            core.n1.max_pos = std::max(core.n1.max_pos, sl.pos + j);
            h_rowinfo[static_cast<size_t>(r)] = sl.pos + j;
            h_rowinfo[M + static_cast<size_t>(r)] = lay.slab_off(s);
            h_rowinfo[2 * M + static_cast<size_t>(r)] = lay.glob_off(s);
            h_rowj[static_cast<size_t>(r)] = j;
            h_tokens[static_cast<size_t>(r)] = rows[r].token;
        }
        cu(cudaMemcpy(d_rowinfo, h_rowinfo.data(), h_rowinfo.size() * 8, cudaMemcpyHostToDevice), "copy round rows");
        cu(cudaMemcpy(d_rowj, h_rowj.data(), static_cast<size_t>(R) * 4, cudaMemcpyHostToDevice), "copy run rows");
        {
            // The attention kernel of the global layers (rule of MX_SPEC_ATTN=2). A recorded graph holds the kernel
            // of the rule at the time of the recording, so the graphs of the verify rounds are dropped when it changes.
            const bool g_run = core.n1.max_pos < kSpecRunMaxPos;
            if (g_run != core.n1.spec_g_run) {
                for (RoundGraphs& g : spec_graphs) {
                    for (cudaGraphExec_t e : g.seg) cudaGraphExecDestroy(e);
                    g = RoundGraphs{};
                }
                core.n1.spec_g_run = g_run;
            }
        }
        {
            // The parts of the runs for the attention kernels with 8, 4 and 2 rows per CTA.
            const size_t S4 = 4 * static_cast<size_t>(opt.streams);
            h_runinfo.assign(9 * S4, 0);
            int cnt[3] = {0, 0, 0};
            for (const Run& run : runs)
                for (int kind = 0; kind < 3; ++kind) {
                    const int nr = 8 >> kind;
                    for (int j0 = 0; j0 < run.len; j0 += nr) {
                        int32_t* base = h_runinfo.data() + static_cast<size_t>(kind) * 3 * S4;
                        base[cnt[kind]] = run.t0;
                        base[S4 + static_cast<size_t>(cnt[kind])] = j0;
                        base[2 * S4 + static_cast<size_t>(cnt[kind])] = std::min(nr, run.len - j0);
                        ++cnt[kind];
                    }
                }
            cu(cudaMemcpy(d_runinfo, h_runinfo.data(), h_runinfo.size() * 4, cudaMemcpyHostToDevice), "copy runs");
            core.n1.n_sub8 = cnt[0];
            core.n1.n_sub4 = cnt[1];
            core.n1.n_sub2 = cnt[2];
        }
        bind(0);
        core.pos = 0;
        core.n1.round_rows = R;
        core.n1.spec = true;
        core.n1.h_pos = h_rowinfo.data();
        core.n1.d_pos = d_rowinfo;
        core.n1.d_slab_off = d_rowinfo + M;
        core.n1.d_glob_off = d_rowinfo + 2 * M;
        core.n1.skip_host_logits = !host_logits;
        core.n1.d_greedy = greedy_out ? d_greedy : nullptr;
        core.n1.h_greedy = h_greedy.data();
        int32_t* const keep[3] = {core.d_rowtok, core.d_rowflat, core.d_src2dst};
        if (pin) {
            core.n1.pin_ids = pin;
            core.n1.pin_plan = pin + 8 * static_cast<size_t>(opt.max_round_rows);
            core.d_rowtok = d_rplan;
            core.d_rowflat = d_rplan + 8 * static_cast<size_t>(R);
            core.d_src2dst = d_rplan + 16 * static_cast<size_t>(R);
        }
        auto restore = [&]() {
            core.g1.round = false;   // G1 hook
            core.n1.round_rows = 0;
            core.n1.spec = false;
            core.d_rowtok = keep[0];
            core.d_rowflat = keep[1];
            core.d_src2dst = keep[2];
        };
        const float* lg = nullptr;
        // A recorded graph holds the grids of the run kernels, so it is correct only for the same runs. Graphs are
        // used for rounds in which each run has 8 rows (R then gives the runs); other rounds launch directly.
        bool full_runs = true;
        for (const Run& run : runs) full_runs = full_runs && run.len == 8;
        core.g1_round_begin(R);   // G1 hook: sets core.g1.round (the row plan of the experts on the device, one graph for the round)
        const size_t g1_set = core.g1.round ? static_cast<size_t>(opt.max_round_rows) + 1 : 0;
        const int want_segs = core.g1.round ? 1 : Model::kVisits + 1;   // G1 hook end
        RoundGraphs* rg = (graph_on && spec_graph_on && full_runs && greedy_out && !host_logits && !core.prof.enabled) ? &spec_graphs[g1_set + static_cast<size_t>(R)] : nullptr;
        try {
            if (rg && rg->ready) {
                core.n1.play = &rg->seg;
                core.n1_replay(h_tokens.data(), R);
                ++replayed;
            } else {
                if (rg && rg->rounds >= 1) {
                    rg->seg.clear();
                    core.n1.rec_out = &rg->seg;
                    core.n1.recording = true;
                }
                lg = core.forward(h_tokens.data(), R, RefEngine::kAllRows);
                if (core.n1.recording) {
                    core.n1.recording = false;
                    if (core.n1.in_segment || static_cast<int>(rg->seg.size()) != want_segs) throw std::runtime_error("launch graph: unexpected number of segments");
                    rg->ready = true;
                    ++recorded;
                }
                if (rg) rg->rounds++;
            }
        } catch (...) {
            if (core.n1.in_segment) {
                cudaGraph_t g = nullptr;
                cudaStreamEndCapture(cudaStreamPerThread, &g);
                if (g) cudaGraphDestroy(g);
                core.n1.in_segment = false;
            }
            core.n1.recording = false;
            restore();
            throw;
        }
        restore();
        if (g2_res == kG2Padded) {   // G2 hook: the true run lengths for the commit and the accept rules; the tokens of the rows of the caller
            g2_short_finish(g2_plan, runs, h_greedy.data(), greedy_out);
            g2_cnt.padded_replayed += replayed - g2_rep0;
            runs_open = true;
            last_round_rows = R;
            return nullptr;
        }   // G2 hook end
        runs_open = true;
        last_round_rows = R;   // node S1
        if (greedy_out) memcpy(greedy_out, h_greedy.data(), static_cast<size_t>(R) * 4);
        return host_logits ? lg : nullptr;
    }

    void commit_round(const int* keep, int n) {
        if (!runs_open || n != static_cast<int>(runs.size())) throw std::runtime_error("BatchEngine: commit_round does not match the last verify round");
        const auto t0 = Clock::now();
        runs_open = false;
        h_crow.clear();
        h_crun.clear();
        for (int i = 0; i < n; ++i) {
            const Run& run = runs[static_cast<size_t>(i)];
            if (keep[i] < 0 || keep[i] > run.len) throw std::runtime_error("BatchEngine: commit_round keeps more rows than the run has");
            if (keep[i] == 0) continue;
            grow(run.slot, keep[i]);   // the pool pages of the kept positions
            const Slot& sl = slots[static_cast<size_t>(run.slot)];
            for (int j = 0; j < keep[i]; ++j) h_crow.push_back(mxd::SpecRow{sl.pos + j, lay.slab_off(run.slot), lay.glob_off(run.slot), run.t0 + j, 0});
            h_crun.push_back(mxd::SpecRun{lay.slab_off(run.slot), run.t0, keep[i]});
        }
        if (!h_crow.empty()) {
            cu(cudaMemcpy(d_crow, h_crow.data(), h_crow.size() * sizeof(mxd::SpecRow), cudaMemcpyHostToDevice), "copy commit rows");
            cu(cudaMemcpy(d_crun, h_crun.data(), h_crun.size() * sizeof(mxd::SpecRun), cudaMemcpyHostToDevice), "copy commit runs");
            mxd::SpecKvCommitArgs a{};
            a.save = sv_kv;
            a.slab = slab;
            a.glob = glob;
            for (int v = 0; v < Model::kVisits; ++v) {
                a.global[v] = visit_is_global(v) ? 1 : 0;
                for (int side = 0; side < 2; ++side) a.cache_off[v * 2 + side] = lay.cache_off(v, side);
            }
            a.ring_cap = Model::kWindow;
            a.glob_cap = lay.stream_ctx;
            a.rmax = opt.max_round_rows;
            a.kv = Model::kKvDim;
            mxd::k_spec_kv_commit<<<dim3(static_cast<unsigned>(h_crow.size()), static_cast<unsigned>(Model::kVisits * 2)), 256>>>(a, d_crow);
            const int64_t chans = static_cast<int64_t>(Model::kVisits) * (2 * Model::kKvDim + 2 * D);
            mxd::k_spec_conv_commit<<<dim3(static_cast<unsigned>((chans + 255) / 256), static_cast<unsigned>(h_crun.size())), 256>>>(
                reinterpret_cast<uint16_t*>(slab + conv_offset(0)), sv_conv, d_crun, opt.max_round_rows, Model::kVisits, Model::kKvDim, D);
            cu(cudaDeviceSynchronize(), "commit_round");
            cu(cudaGetLastError(), "commit kernels");
            if (draft) {
                dc_src.clear();
                dc_slot.clear();
                dc_pos.clear();
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < keep[i]; ++j) {
                        const Run& run = runs[static_cast<size_t>(i)];
                        dc_src.push_back(run.t0 + j);
                        dc_slot.push_back(run.slot);
                        dc_pos.push_back(slots[static_cast<size_t>(run.slot)].pos + j);
                    }
                commit_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                draft->commit(taps, dc_src.data(), dc_slot.data(), dc_pos.data(), static_cast<int>(dc_src.size()));
                for (int i = 0; i < n; ++i) slots[static_cast<size_t>(runs[static_cast<size_t>(i)].slot)].pos += keep[i];
                return;
            }
        }
        for (int i = 0; i < n; ++i) slots[static_cast<size_t>(runs[static_cast<size_t>(i)].slot)].pos += keep[i];
        commit_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    void attach_draft(const DraftView& view) {
        if (!opt.spec) throw std::runtime_error("BatchEngine: attach_draft needs BatchOptions::spec");
        draft = std::make_unique<DraftBatch>(core, view, lay.streams, lay.stream_ctx, lay.streams, max_rows);
        cu(cudaDeviceSynchronize(), "attach_draft");
    }
    void draft_step(const int32_t* sl, const int32_t* anchors, int S, int32_t* out) {
        if (!draft) throw std::runtime_error("BatchEngine: no draft model is attached");
        std::vector<int64_t> len(static_cast<size_t>(S));
        for (int i = 0; i < S; ++i) len[static_cast<size_t>(i)] = open_slot(sl[i]).pos;
        draft->draft(sl, len.data(), anchors, S, out);
    }

    // Node S1: see batch_engine.hpp.
    void draft_step_sampled(const int32_t* sl, const int32_t* anchors, const SamplingParams* sp, const int64_t* gen0, int S, int32_t* out) {
        if (!draft) throw std::runtime_error("BatchEngine: no draft model is attached");
        if (S < 1 || S > lay.streams) throw std::runtime_error("BatchEngine: draft_step_sampled: stream count out of range");
        std::vector<int64_t> len(static_cast<size_t>(S));
        const size_t N = static_cast<size_t>(lay.streams);
        h_ssdjob.assign(7 * N, spec::SsRowJob{});
        ss_dindex.assign(N, -1);
        for (int i = 0; i < S; ++i) {
            len[static_cast<size_t>(i)] = open_slot(sl[i]).pos;
            if (!spec::ss_supported(sp[i])) throw std::runtime_error("BatchEngine: draft_step_sampled: a request with penalties must use plain rounds");
            ss_dindex[static_cast<size_t>(sl[i])] = i;
            const spec::SsParams prm = spec::ss_draft_params(sp[i], draft_t_factor, draft_coarse);
            for (int k = 0; k < 7; ++k) {
                spec::SsRowJob& job = h_ssdjob[static_cast<size_t>(k) * N + static_cast<size_t>(i)];
                job.prm = prm;
                job.active = 1;
                job.sample = 1;
                job.u = spec::ss_draft_u(sp[i].seed, gen0[i] + k);
            }
        }
        draft->draft(sl, len.data(), anchors, S, out, h_ssdjob.data());
        ss_dtok.assign(out, out + static_cast<size_t>(S) * 7);
    }
    void accept_sampled(const SamplingParams* sp, const int64_t* gen0, int n, int32_t* accepted, int32_t* next_token) {
        if (!runs_open || n != static_cast<int>(runs.size())) throw std::runtime_error("BatchEngine: accept_sampled does not match the last verify round");
        const auto t0 = Clock::now();
        ss_buffers();
        const int R = last_round_rows, V = Model::kVocab;
        h_ssjob.assign(static_cast<size_t>(R), spec::SsRowJob{});
        h_ssrun.assign(static_cast<size_t>(n), spec::SsRun{});
        bool any = false;
        for (int i = 0; i < n; ++i) {
            const Run& run = runs[static_cast<size_t>(i)];
            accepted[i] = -1;
            next_token[i] = -1;
            if (sp[i].greedy()) continue;
            if (!spec::ss_supported(sp[i])) throw std::runtime_error("BatchEngine: accept_sampled: a request with penalties must use plain rounds");
            any = true;
            const spec::SsParams prm = spec::ss_params(sp[i]);
            for (int j = 0; j < run.len; ++j) {
                spec::SsRowJob& job = h_ssjob[static_cast<size_t>(run.t0 + j)];
                job.prm = prm;
                job.active = 1;
            }
            spec::SsRun& r = h_ssrun[static_cast<size_t>(i)];
            r.row0 = run.t0;
            r.n = run.len - 1;
            r.active = 1;
            if (r.n > 0) {
                const int di = ss_dindex.empty() ? -1 : ss_dindex[static_cast<size_t>(run.slot)];
                if (di < 0 || !draft || !draft->wq) throw std::runtime_error("BatchEngine: accept_sampled: the slot has no sampled drafts");
                r.ds = di;
                for (int j = 0; j < r.n; ++j) {
                    r.drafts[j] = h_tokens[static_cast<size_t>(run.t0 + 1 + j)];
                    if (r.drafts[j] != ss_dtok[static_cast<size_t>(di) * 7 + static_cast<size_t>(j)])
                        throw std::runtime_error("BatchEngine: accept_sampled: the rows of a run are not the drafts of the last sampled draft step");
                }
            }
            spec::ss_run_keys(sp[i].seed, gen0[i], r);
        }
        if (any) {
            cu(cudaMemcpy(ss_job, h_ssjob.data(), static_cast<size_t>(R) * sizeof(spec::SsRowJob), cudaMemcpyHostToDevice), "copy sample jobs");
            cu(cudaMemcpy(ss_run, h_ssrun.data(), static_cast<size_t>(n) * sizeof(spec::SsRun), cudaMemcpyHostToDevice), "copy sample runs");
            mxd::k_ss_rows<<<static_cast<unsigned>(R), 1024>>>(core.d_logits, Model::kVocabPadded, ss_job, ss_wp, ss_dp, V);
            const spec::SsAcceptArgs a{ss_wp, ss_dp, draft ? draft->wq : nullptr, draft ? draft->dq : nullptr, V, lay.streams};
            mxd::k_ss_accept<<<static_cast<unsigned>(n), 1024>>>(a, ss_run, ss_out);
            h_ssout.resize(static_cast<size_t>(n));
            cu(cudaMemcpy(h_ssout.data(), ss_out, static_cast<size_t>(n) * sizeof(spec::SsRunOut), cudaMemcpyDeviceToHost), "copy sample results");
            cu(cudaGetLastError(), "sample kernels");
            for (int i = 0; i < n; ++i)
                if (h_ssrun[static_cast<size_t>(i)].active) {
                    accepted[i] = h_ssout[static_cast<size_t>(i)].accepted;
                    next_token[i] = h_ssout[static_cast<size_t>(i)].token;
                }
        }
        sample_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    void sample_rows(const SamplingParams* sp, const int64_t* gen, int R, int32_t* out) {
        if (R < 1 || R != last_round_rows) throw std::runtime_error("BatchEngine: sample_rows does not match the last round");
        const auto t0 = Clock::now();
        ss_buffers();
        h_ssjob.assign(static_cast<size_t>(R), spec::SsRowJob{});
        for (int r = 0; r < R; ++r) {
            if (!spec::ss_supported(sp[r])) throw std::runtime_error("BatchEngine: sample_rows: penalties are not supported on the device");
            spec::SsRowJob& job = h_ssjob[static_cast<size_t>(r)];
            job.prm = spec::ss_params(sp[r]);
            job.active = 1;
            job.sample = 1;
            job.u = uniform01(sp[r].seed, static_cast<uint64_t>(gen[r]), spec::kSsLaneFinal);
        }
        cu(cudaMemcpy(ss_job, h_ssjob.data(), static_cast<size_t>(R) * sizeof(spec::SsRowJob), cudaMemcpyHostToDevice), "copy sample jobs");
        mxd::k_ss_rows<<<static_cast<unsigned>(R), 1024>>>(core.d_logits, Model::kVocabPadded, ss_job, ss_wp, ss_dp, Model::kVocab);
        h_ssdesc.resize(static_cast<size_t>(R));
        cu(cudaMemcpy(h_ssdesc.data(), ss_dp, static_cast<size_t>(R) * sizeof(spec::SsDesc), cudaMemcpyDeviceToHost), "copy sampled tokens");
        cu(cudaGetLastError(), "sample kernels");
        for (int r = 0; r < R; ++r) out[r] = h_ssdesc[static_cast<size_t>(r)].tok;
        sample_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    // Debug access for the card check of the sampling rules: host copies of device rows.
    void debug_sample_rows(int which, int row, float* out) {
        const int V = Model::kVocab;
        const float* src = nullptr;
        if (which == 0) src = core.d_logits + static_cast<size_t>(row) * Model::kVocabPadded;   // target logits of a row of the last round
        else if (which == 1 && ss_wp) src = ss_wp + static_cast<size_t>(row) * V;               // target weights
        else if (which == 2 && draft && draft->wq) src = draft->wq + static_cast<size_t>(row) * V;   // draft weights, row = step * streams + stream
        if (!src) throw std::runtime_error("BatchEngine: debug_sample_rows: no such rows");
        cu(cudaMemcpy(out, src, static_cast<size_t>(V) * 4, cudaMemcpyDeviceToHost), "copy debug rows");
    }
    spec::SsDesc debug_sample_desc(int which, int row) {
        spec::SsDesc d;
        const spec::SsDesc* src = which == 1 ? ss_dp : (draft ? draft->dq : nullptr);
        if (!src) throw std::runtime_error("BatchEngine: debug_sample_desc: no such rows");
        cu(cudaMemcpy(&d, src + row, sizeof(d), cudaMemcpyDeviceToHost), "copy debug descriptor");
        return d;
    }

    BatchMemReport memory() const {
        const double G = 1073741824.0;
        BatchMemReport m;
        const KvPoolCounters& c = pool->counters();
        const int64_t fixed_glob = mapped ? 0 : lay.glob_bytes();
        m.weights_gib = static_cast<double>(core.weight_bytes) / G;
        m.slabs_gib = static_cast<double>(lay.slab_bytes()) / G;
        m.work_gib = (static_cast<double>(core.alloc_bytes) - static_cast<double>(core.weight_bytes) - static_cast<double>(lay.slab_bytes()) - static_cast<double>(fixed_glob)) / G;
        m.pool_gib = static_cast<double>(plan.pool_bytes) / G;
        m.total_gib = m.weights_gib + m.slabs_gib + m.work_gib + m.pool_gib;
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        m.card_used_gib = static_cast<double>(total_b - free_b) / G;
        m.pool_tokens = plan.pool_tokens;
        m.pool_pages = plan.pages;
        m.page_tokens = lay.page_tokens;
        m.stream_ctx = lay.stream_ctx;
        m.pages_free = c.pages_free;
        m.pages_promised = c.pages_promised;
        m.pages_peak = c.pages_used_peak;
        m.mapped_pages = mapped;
        m.backend_note = backend_note;
        m.map_calls = map_calls;
        m.map_ms = map_ms;
        return m;
    }
};

struct BatchEngine::Impl {
    BatchCore core;
    explicit Impl(const BatchOptions& o) : core(o) {}
};

BatchEngine::BatchEngine(const BatchOptions& opt) : impl_(std::make_unique<Impl>(opt)) {}
BatchEngine::~BatchEngine() = default;
int BatchEngine::streams() const { return impl_->core.lay.streams; }
bool BatchEngine::open(int slot, int64_t reserve_tokens) { return impl_->core.open(slot, reserve_tokens); }
bool BatchEngine::is_open(int slot) const { return impl_->core.slot(slot).open; }
void BatchEngine::release(int slot) { impl_->core.release(slot); }
int64_t BatchEngine::position(int slot) const { return impl_->core.open_slot(slot).pos; }
int64_t BatchEngine::pool_tokens_total() const { return impl_->core.plan.pool_tokens; }
int64_t BatchEngine::pool_tokens_free() const { return impl_->core.pool->pages_admissible() * impl_->core.lay.page_tokens; }
int BatchEngine::idle_chunk() const { return impl_->core.s1_plan_.idle_chunk; }   // S1 hook
bool BatchEngine::idle_chunk_busy() const { return impl_->core.s1_sw.busy; }      // S1 hook
std::string BatchEngine::s1_stats() const { return impl_->core.s1_json(); }       // S1 hook
const float* BatchEngine::prefill_chunk(int slot, const int32_t* ids, int n, bool want_logits) {
    return impl_->core.prefill_chunk(slot, ids, n, want_logits);
}
const float* BatchEngine::decode_round(const RoundRow* rows, int R, int32_t* greedy_out, bool host_logits) {
    return impl_->core.decode_round(rows, R, greedy_out, host_logits);
}
bool BatchEngine::set_round_variant(int cls, int variant) {
    auto& n = impl_->core.core.n1;
    if (cls < 0 || cls > 5 || variant < -1 || variant >= round_variant_count(cls)) return false;
    if (cls < 4) n.dense2[cls] = variant;
    else n.expert2[cls - 4] = variant;
    impl_->core.drop_graphs();   // a recorded segment holds the kernels of the old variant
    return true;
}
int BatchEngine::round_variant_count(int cls) { return cls >= 0 && cls < 4 ? kDense2Count : (cls == 4 || cls == 5 ? kExpert2Count : 0); }
double BatchEngine::take_mean_experts() {
    auto& n = impl_->core.core.n1;
    {   // G1 hook: the layer applications with the device plan are counted on the device
        G1Path& g = impl_->core.core.g1;
        g.read_device();
        n.moe_calls += g.cnt.dev[kG1StatPlans] - g.taken[0];
        n.moe_experts += g.cnt.dev[kG1StatUsed] - g.taken[1];
        g.taken[0] = g.cnt.dev[kG1StatPlans];
        g.taken[1] = g.cnt.dev[kG1StatUsed];
    }   // G1 hook end
    const double m = n.moe_calls ? static_cast<double>(n.moe_experts) / static_cast<double>(n.moe_calls) : 0.0;
    n.moe_calls = n.moe_experts = 0;
    return m;
}
uint64_t BatchEngine::replayed_rounds() const { return impl_->core.replayed; }
// G1 hook: the switch of node G1 at run time (each state has its own launch graphs) and its counters.
bool BatchEngine::set_g1(bool on) {
    G1Path& g = impl_->core.core.g1;
    const bool was = g.on;
    g.on = on && g.ready();
    return was;
}
std::string BatchEngine::g1_stats_json() { return impl_->core.core.g1.json(); }
const float* BatchEngine::verify_round(const RoundRow* rows, int R, int32_t* greedy_out, bool host_logits) {
    return impl_->core.verify_round(rows, R, greedy_out, host_logits);
}
void BatchEngine::commit_round(const int* keep, int runs) { impl_->core.commit_round(keep, runs); }
const uint16_t* BatchEngine::taps_device() const { return impl_->core.taps; }
// Node G2.
int BatchEngine::run_row0(int run) const {
    const auto& r = impl_->core.runs;
    if (run < 0 || run >= static_cast<int>(r.size())) throw std::runtime_error("BatchEngine: run_row0: no such run");
    return r[static_cast<size_t>(run)].t0;
}
void BatchEngine::set_g2(bool short_on, bool draft_on) {
    impl_->core.g2_sw.short_on = short_on;
    impl_->core.g2_sw.draft_on = draft_on;   // the counter line prints this copy
    if (impl_->core.draft) impl_->core.draft->g2_sw.draft_on = draft_on;
}
const uint16_t* BatchEngine::shared_weight(int which) const {
    const auto& c = impl_->core.core;
    return which == 0 ? c.embed : (which == 1 ? c.embed_norm : (which == 2 ? c.unembed : nullptr));
}
void BatchEngine::attach_draft(const DraftView& view) { impl_->core.attach_draft(view); }
void BatchEngine::draft_step(const int32_t* slots, const int32_t* anchors, int S, int32_t* out) { impl_->core.draft_step(slots, anchors, S, out); }
// Node S1: sampled speculative rounds.
bool BatchEngine::spec_sampling_supported(const SamplingParams& sp) { return spec::ss_supported(sp); }
void BatchEngine::draft_step_sampled(const int32_t* slots, const int32_t* anchors, const SamplingParams* sp, const int64_t* gen0, int S, int32_t* out) {
    impl_->core.draft_step_sampled(slots, anchors, sp, gen0, S, out);
}
void BatchEngine::accept_sampled(const SamplingParams* sp, const int64_t* gen0, int runs, int32_t* accepted, int32_t* next_token) {
    impl_->core.accept_sampled(sp, gen0, runs, accepted, next_token);
}
void BatchEngine::sample_rows(const SamplingParams* sp, const int64_t* gen, int R, int32_t* out) { impl_->core.sample_rows(sp, gen, R, out); }
double BatchEngine::take_sample_ms() {
    const double v = impl_->core.sample_ms;
    impl_->core.sample_ms = 0;
    return v;
}
void BatchEngine::debug_sample_row(int which, int row, float* out) { impl_->core.debug_sample_rows(which, row, out); }
void BatchEngine::debug_sample_desc(int which, int row, double* norm, float* wth, int32_t* ith) {
    const spec::SsDesc d = impl_->core.debug_sample_desc(which, row);
    *norm = d.norm;
    *wth = d.wth;
    *ith = d.ith;
}
double BatchEngine::take_draft_ms(int which) {
    if (!impl_->core.draft) return 0.0;
    double& v = which == 0 ? impl_->core.draft->draft_ms : impl_->core.draft->commit_ms;
    const double r = v;
    v = 0;
    return r;
}
double BatchEngine::take_commit_ms() {
    const double v = impl_->core.commit_ms;
    impl_->core.commit_ms = 0;
    return v;
}
// C1 hook: checkpoint and rewind of a slot (src/engine/batch_ckpt.cuh).
void BatchEngine::checkpoint(int slot) { impl_->core.ckpt.checkpoint(impl_->core, slot); }
int64_t BatchEngine::checkpoint_position(int slot) const { return impl_->core.ckpt.position(slot); }
bool BatchEngine::rewind(int slot, int64_t reserve_tokens) { return impl_->core.ckpt.rewind(impl_->core, slot, reserve_tokens); }
double BatchEngine::checkpoint_stat(int which) const {
    const BatchCkpt& c = impl_->core.ckpt;
    return which == 0 ? c.last_checkpoint_ms
                      : (which == 1 ? c.last_rewind_ms
                                    : (which == 2 ? static_cast<double>(c.shadow_bytes)
                                                  : (which == 3 ? static_cast<double>(c.draft_shadow_bytes) : static_cast<double>(c.unmapped_blocks))));
}
Profile& BatchEngine::profile() { return impl_->core.core.prof; }
BatchMemReport BatchEngine::memory() const { return impl_->core.memory(); }
uint64_t BatchEngine::weight_bytes() const { return impl_->core.core.weight_bytes; }

}  // namespace mx
