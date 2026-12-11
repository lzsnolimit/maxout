// Node Q1 at its hook of the forward code ("Q1 hook" in src/engine/ref_engine.cu): the attention projections of
// one layer application of a prefill chunk in one launch. This file is included at the end of
// src/engine/ref_engine.cu (it needs RefEngine::Impl). Notes and numbers: docs/idea-log-Q1.md.
#pragma once
#include "engine/attn_proj_stack.cuh"

namespace mx {

// The projections q, gate, r, k, v, sink (and the two tap projections of a global layer) of a prefill chunk of T
// rows as one stacked launch. The outputs are those of the gemm() calls of attention(), in the same buffers.
// False: not run (the reason is counted); the caller makes the present launches.
// Parts with full column tiles come first; the parts with one partial tile (sink, taps) are last.
bool RefEngine::Impl::q1_attn_proj(const LayerW& lw, const uint16_t* xq, const uint16_t* xk, const uint16_t* xv, int T) {
    const int H = Model::kHeads, KH = Model::kKvHeads, DR = Model::kDRel;
    mxf::StackArgs a{};
    auto add = [&](const uint16_t* A, const uint16_t* W, int N, uint16_t* C) {
        a.part[a.parts++] = mxf::StackPart{A, W, C, D, N, N, 0};
    };
    add(xq, lw.wq, Model::kQDim, b_q);
    add(xq, lw.wgate, Model::kQDim, b_gate);
    add(xq, lw.wr, H * DR, b_r);
    add(xk, lw.wk, Model::kKvDim, b_k);
    add(xv, lw.wv, Model::kKvDim, b_v);
    add(xq, lw.wsink, H, b_sink);
    if (lw.global) {
        add(xk, lw.k_dynw, KH * 4, b_dynk);
        add(xv, lw.v_dynw, KH * 4, b_dynv);
    }
    a.M = T;
    a.K = D;
    if (q1.run(a) == 0) return false;
    count();
    if (q1.sw.check) {
        // Compare mode: the present launches on the same input, then a device compare of each output. The
        // outputs that stay in the buffers are those of the present launches.
        q1.check_save(a);
        for (int i = 0; i < a.parts; ++i) {
            const mxf::StackPart& s = a.part[i];
            gemm(s.A, D, nullptr, s.W, T, s.N, D, s.C, s.N, true);
        }
        q1.check_compare(a);
    }
    return true;
}

}  // namespace mx
