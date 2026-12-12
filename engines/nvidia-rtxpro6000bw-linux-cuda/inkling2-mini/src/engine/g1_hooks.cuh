// Node G1: the device row plan of a round inside the engine (hook blocks "G1 hook" in src/engine/ref_engine.cu and
// src/engine/batch_engine.cuh). This file is included at the end of src/engine/ref_engine.cu.
// Rules and counters: src/engine/g1_plan.hpp. Launch code: src/engine/g1_path.cuh. Notes: docs/idea-log-G1.md.
#pragma once

namespace mx {

// The device buffers of node G1 for rounds of up to max_round_rows rows, and the tile scales of the NVFP4 layers.
void RefEngine::Impl::g1_init(int max_round_rows) {
    g1.init(static_cast<int64_t>(max_round_rows) * 8, Model::kExperts, Model::kLayers);
    for (int i = 0; i < Model::kLayers; ++i) {
        if (L[i].mxfp8 || L[i].s13.size() != static_cast<size_t>(Model::kExperts) || L[i].s2.size() != static_cast<size_t>(Model::kExperts)) continue;
        g1.set_scale(i, 0, L[i].s13.data());
        g1.set_scale(i, 1, L[i].s2.data());
    }
}

// Before the forward code of a round of T rows: sets g1.round. Returns the reason why the round keeps the present
// path (G1Skip), or -1 when the round has the device plan.
int RefEngine::Impl::g1_round_begin(int T) {
    g1.round = false;
    if (g1.align < 0 && g1.ready()) {
        bool ok = true;
        for (int i = 0; i < Model::kLayers; ++i) {
            const LayerW& lw = L[i];
            const int J = Model::kInter;
            ok = ok && fast_align_ok(reinterpret_cast<uintptr_t>(mlp_in), D, reinterpret_cast<uintptr_t>(lw.w13), lw.mxfp8 ? D : D / 2) &&
                 fast_align_ok(reinterpret_cast<uintptr_t>(b_act), J, reinterpret_cast<uintptr_t>(lw.w2), lw.mxfp8 ? J : J / 2) &&
                 fast2_scale_ok(reinterpret_cast<uintptr_t>(lw.w13_scale), lw.mxfp8 ? D / 32 : D / 16) &&
                 fast2_scale_ok(reinterpret_cast<uintptr_t>(lw.w2_scale), lw.mxfp8 ? J / 32 : J / 16);
        }
        g1.align = ok ? 1 : 0;
    }
    G1RoundFacts f;
    f.on = g1.on;
    f.broken = g1.broken;
    f.fast_expert_on = !opt.scalar_gemm && x1.mode == 0 && fast.sw.on[kFastExpertNvfp4] && fast.sw.on[kFastExpertMxfp8] && G1Path::fast_ready(fast);
    f.forced = n1.expert2[0] >= 0 || n1.expert2[1] >= 0 || G1Path::fast_forced(fast);
    f.buffers = g1.ready();
    f.align = g1.align == 1;
    f.flat_rows = static_cast<int64_t>(T) * 8;
    f.max_flat_rows = g1.max_flat_rows();
    f.experts = Model::kExperts;
    f.k_gate_up = D;
    f.k_down = Model::kInter;
    f.any_nvfp4 = f.any_mxfp8 = false;
    for (int i = 0; i < Model::kLayers; ++i) (L[i].mxfp8 ? f.any_mxfp8 : f.any_nvfp4) = true;
    const int skip = g1_round_skip(fast.sw, f);
    if (skip >= 0) {
        g1.cnt.skip[skip]++;
        g1.cnt.rounds_host++;
        return skip;
    }
    g1.round = true;
    g1.cnt.rounds++;
    return -1;
}

// In place of moe_route_host(): the row maps and the tile lists of this layer application, made on the device
// from d_ids. No host step: inside a recording the launch is one node of the graph of the round.
void RefEngine::Impl::g1_route(const LayerW& lw, int T, bool count_only) {
    const int R = T * 8;
    const bool two = !lw.mxfp8 && opt.expert_weights == ExpertWeightDef::kExact;   // the tile has the outer scale (one for each GEMM)
    const G1Choice ch = g1_choice(fast.sw, lw.mxfp8, R, D);
    const int layer = static_cast<int>(&lw - L);
    g1.plan(d_ids, d_rowtok, d_rowflat, d_src2dst, R, 8, ch.tile_rows, two, two ? g1.scale(layer, 0) : nullptr, two ? g1.scale(layer, 1) : nullptr, count_only);
    if (!count_only) count();
}

// In place of FastPath::expert() for a round with the device plan: the same kernel arguments, the tile list of
// g1_route() and the fixed grid. Returns false when the kernel did not start.
bool RefEngine::Impl::g1_expert(const LayerW& lw, bool w13, const uint16_t* A, int64_t a_stride, const int32_t* rowidx, int N, int K, uint16_t* C,
                                int64_t c_stride, bool count_only) {
    const int R = n1.round_rows * 8;
    const bool inw = !lw.mxfp8 && opt.expert_weights != ExpertWeightDef::kExact;
    const float* scale = lw.mxfp8 ? nullptr
                         : (opt.expert_weights == ExpertWeightDef::kHfLoader ? (w13 ? lw.s13h.data() : lw.s2h.data()) : (w13 ? lw.s13.data() : lw.s2.data()));
    const uint8_t* w = w13 ? lw.w13 : lw.w2;
    const mxf::FastGemmArgs a{A, a_stride, rowidx, w, w13 ? lw.w13_scale : lw.w2_scale, 0, N, K, C, c_stride, 1, (scale && !inw) ? 1 : 0};
    const bool two = !lw.mxfp8 && !inw;
    if (!g1.expert(fast, g1_choice(fast.sw, lw.mxfp8, R, K), lw.mxfp8, a, (two && !w13) ? 1 : 0, R, inw ? w : nullptr, inw ? scale : nullptr, count_only))
        return false;
    if (!count_only) count();
    return true;
}

// The counters of one round that ran as one replayed launch graph (the launches are inside the graph).
void RefEngine::Impl::g1_count_round(int T) {
    for (int v = 0; v < Model::kVisits; ++v) {
        const LayerW& lw = L[kVisits[static_cast<size_t>(v)].layer];
        g1_route(lw, T, true);
        g1_expert(lw, true, mlp_in, D, d_rowtok, 2 * Model::kInter, D, b_gu, 2 * Model::kInter, true);
        g1_expert(lw, false, b_act, Model::kInter, nullptr, D, Model::kInter, b_down, D, true);
    }
    g1.cnt.graph_rounds++;
}

}  // namespace mx
