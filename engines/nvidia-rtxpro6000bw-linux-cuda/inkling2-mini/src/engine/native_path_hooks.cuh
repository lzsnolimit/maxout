// X1 hook code of src/engine/ref_engine.cu (included at its end): the native path of the expert GEMMs inside the
// engine, behind MX_NATIVE (default 0 = off). docs/NATIVE_PATH.md has the numeric definition.
//   MX_NATIVE=1  the expert GEMMs run the native path. The output CHANGES against the BF16 path.
//   MX_NATIVE=2  compare: each layer application runs the BF16 path and then the native path on the same input;
//                the BF16 result is kept (the run gives the BF16 output), and one JSON line for each application
//                goes to stderr with the distance of the two results.
//   MX_NATIVE_RULE=a,b,c,d  (tuning) variants of kNvn for the 4 call classes (src/engine/native_path.hpp).
// Limits: single-stream forward code (prefill and rounds of mx_ref). The recorded launch graphs of the decode
// rounds (node N1) are not covered: the native call copies its tile list with a blocking copy.
#pragma once

namespace mx {

bool RefEngine::Impl::x1_native(const LayerW& lw, bool w13, const uint16_t* A, int64_t a_stride, const int32_t* rowidx, int N, int K, uint16_t* C,
                                int64_t c_stride) {
    const int64_t R = h_rows.offs.back();
    const int64_t arows = rowidx ? R / 8 : R;
    x1.np.init(R, D);
    if (!x1.rule_read) {
        x1.rule_read = true;
        const char* r = std::getenv("MX_NATIVE_RULE");
        if (r && !mxn::parse_nvn_rule(r, x1.np.rule)) throw std::runtime_error("MX_NATIVE_RULE: give 4 variants of kNvn, for example 5,10,5,5");
    }
    const uint8_t* w = w13 ? lw.w13 : lw.w2;
    const uint8_t* sc = w13 ? lw.w13_scale : lw.w2_scale;
    if (lw.mxfp8) {
        // MXFP8 layers: quantised activations as BF16 rows, then the BF16 kernel of the product path.
        const uint16_t* q = x1.np.quant_mxfp8(A, a_stride, arows, K);
        count();
        const int launches = fast.expert(true, q, K, rowidx, w, sc, h_rows.offs, nullptr, N, K, C, c_stride, false);
        if (launches <= 0) throw std::runtime_error("X1: the BF16 kernel did not run an MXFP8 expert call (MX_NATIVE needs the fast kernels)");
        for (int i = 0; i < launches; ++i) count();
        return true;
    }
    // NVFP4 layers: the stored weights are the operand of the instruction; the outer scale amax / denominator of
    // the expert multiplies the FP32 sum (weight definition `exact`; --expert-weights has no effect here).
    const int launches = x1.np.expert_nvfp4(A, a_stride, arows, rowidx, w, sc, h_rows.offs, w13 ? lw.s13.data() : lw.s2.data(), N, K, C, c_stride);
    for (int i = 0; i < launches; ++i) count();
    return true;
}

void RefEngine::Impl::x1_compare(const LayerW& lw, const uint16_t* x, int T) {
    const int J = Model::kInter;
    const size_t R = static_cast<size_t>(T) * 8;
    auto get = [&](const uint16_t* d, size_t n, std::vector<uint16_t>& h) {
        h.resize(n);
        cu(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost), "X1 copy to host");
    };
    x1.mode = 0;
    moe_experts(lw, x, T);
    get(b_gu, R * 2 * J, x1.h_gu);
    get(b_down, R * D, x1.h_down);
    x1.mode = 1;
    moe_experts(lw, x, T);
    get(b_gu, R * 2 * J, x1.g_gu);
    get(b_down, R * D, x1.g_down);
    x1.mode = 2;
    // The run continues with the BF16 result.
    cu(cudaMemcpy(b_down, x1.h_down.data(), R * D * 2, cudaMemcpyHostToDevice), "X1 restore");
    const mxn::Deviation gu = mxn::deviation(x1.h_gu.data(), x1.g_gu.data(), x1.h_gu.size());
    const mxn::Deviation dn = mxn::deviation(x1.h_down.data(), x1.g_down.data(), x1.h_down.size());
    std::vector<uint16_t> o_ref, o_nat;
    mxn::combine_host(x1.h_down.data(), h_rows.src2dst.data(), T, D, o_ref);
    mxn::combine_host(x1.g_down.data(), h_rows.src2dst.data(), T, D, o_nat);
    const mxn::Deviation out = mxn::deviation(o_ref.data(), o_nat.data(), o_ref.size());
    std::fprintf(stderr,
                 "{\"x1_cmp\": %d, \"layer\": %d, \"format\": \"%s\", \"tokens\": %d, \"gate_up_rel_l2\": %.4e, \"gate_up_changed\": %.4f, "
                 "\"gate_up_max_in_rms\": %.3f, \"down_rel_l2\": %.4e, \"down_changed\": %.4f, \"down_max_in_rms\": %.3f, \"out_rel_l2\": %.4e, "
                 "\"out_changed\": %.4f, \"out_max_in_rms\": %.3f}\n",
                 x1.app++, static_cast<int>(&lw - L), lw.mxfp8 ? "mxfp8" : "nvfp4", T, gu.rel_l2, gu.changed, gu.max_in_rms, dn.rel_l2, dn.changed,
                 dn.max_in_rms, out.rel_l2, out.changed, out.max_in_rms);
}

}  // namespace mx
