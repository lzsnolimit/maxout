// Kernels of node D1 at the hooks of the forward code ("D1 hook" in ref_engine.cu) that need the buffers of
// RefEngine::Impl. This file is included at the end of src/engine/ref_engine.cu, after
// src/engine/batch_engine.cuh (the round kernels of node N1 are used here).
#pragma once
#include "engine/round_fused.cuh"
#include "kernels/decode_round.cuh"

namespace mx {

// The controllers of the 3 attention inputs of a looped layer application of a round (in place of n1_blend3):
// the pair norms and the blends are the kernels of node N1 (k_dec_pair3, k_dec_blend3); the 3 down GEMMs and
// the 6 gain and forget GEMMs are two launches of k_fu_mgemm. Buffers: those of n1_blend3.
// False: not run; the caller runs the present path.
bool RefEngine::Impl::d1_blend3(const LayerW& lw, const float* const* dests, int T) {
    const int G = Model::kGateRank;
    const int64_t R3 = n1.rows3;
    if (T > 16 || T > R3 || opt.scalar_gemm || !n1.pair3 || !d1.sw.on[kFuCtrl3]) return false;
    mxd::Pair3Args p{};
    mxd::Blend3Args b{};
    mxu::FuGemmArgs qd{}, qg{};
    qd.M = qg.M = T;
    int td = 0, tg = 0;
    bool ok = true;
    for (int st = 0; st < 3; ++st) {
        p.dest[st] = b.dest[st] = dests[lw.global ? st : 0];
        p.msg[st] = b.msg[st] = msg[st];
        p.out[st] = n1.pair3 + st * R3 * 2 * D;
        b.gain[st] = n1.cgain3 + st * R3 * D;
        b.forget[st] = n1.cforget3 + st * R3 * D;
        b.w[st] = lw.attn_norm[st];
        b.out[st] = xin[st];
        ok = ok && RoundFused::add_job(qd, &td, n1.pair3 + st * R3 * 2 * D, 2 * D, lw.c_down[st], G, 2 * D, n1.chid3 + st * R3 * G, G, true);
        ok = ok && RoundFused::add_job(qg, &tg, n1.chid3 + st * R3 * G, G, lw.c_gain[st], D, G, n1.cgain3 + st * R3 * D, D, false);
        ok = ok && RoundFused::add_job(qg, &tg, n1.chid3 + st * R3 * G, G, lw.c_forget[st], D, G, n1.cforget3 + st * R3 * D, D, false);
    }
    if (!ok) return false;
    p.D = b.D = D;
    p.eps = 1e-6f;
    b.eps = Model::kRmsEps;
    mxd::k_dec_pair3<<<dim3(static_cast<unsigned>(T), 3), 256>>>(p);
    count();
    if (d1.mgemm(kFuCtrl3, qd, td) == 0 || d1.mgemm(kFuCtrl3, qg, tg) == 0) throw std::runtime_error("forward: the controller GEMMs of node D1 did not run");
    count();
    count();
    mxd::k_dec_blend3<<<dim3(static_cast<unsigned>(T), 3), 256>>>(b);
    count();
    return true;
}

}  // namespace mx
