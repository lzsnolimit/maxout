// Host test of the kernels of kernels/spec_sample.cuh (node S1) with the CUDA emulation: each kernel (host threads
// with barriers for __syncthreads) against the host form of the same CTA program (ss_row_host, ss_accept_host of
// src/spec/sample_dev.hpp, the phases of the threads in sequence), bit for bit. So the test shows the phase loop,
// the grid index maps and the row offsets of the kernels; tests/cpp/test_spec_sample.cpp tests the rules.
#include <cuda_runtime.h>   // tests/cpp/emu/cuda_runtime.h: the emulation

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/numeric.hpp"
#include "core/sampling.hpp"
#include "mini_test.hpp"
#include "spec/accept.hpp"
#include "spec/draft_math.hpp"
#include "spec/sample_keys.hpp"

#include "kernels/spec_sample.cuh"

using namespace mx;
using namespace mx::spec;

namespace {

SplitMix64Source g_rng(20261211);
SsShared g_sh;

bool same_desc(const SsDesc& a, const SsDesc& b) { return a.norm == b.norm && a.mx == b.mx && a.wth == b.wth && a.ith == b.ith && a.tok == b.tok; }

SsRowJob job_of(float temperature, float top_p, int top_k, float min_p, bool sample) {
    SamplingParams sp;
    sp.temperature = temperature;
    sp.top_p = top_p;
    sp.top_k = top_k;
    sp.min_p = min_p;
    SsRowJob j;
    j.prm = ss_params(sp);
    j.active = 1;
    j.sample = sample ? 1 : 0;
    j.u = g_rng.uniform();
    return j;
}

// Target rows, draft rows and the accept rule. nd: the drafts of run A (1..7).
void rows_and_accept(int V, unsigned block, int nd) {
    const int R = nd + 2, S = 2, off = nd;   // run A: rows 0..nd (nd drafts, draft stream 1); run B: row nd + 1 (no drafts)
    const int64_t stride = V + 17, bstride = V + 5;
    // Inputs of the draft rows (the draft logit formula).
    std::vector<uint16_t> base(static_cast<size_t>(S) * 7 * bstride), fb(static_cast<size_t>(V));
    std::vector<float> bias(static_cast<size_t>(S) * V);
    for (uint16_t& x : base) x = f32_to_bf16(static_cast<float>(g_rng.uniform() * 30.0 - 15.0));
    for (uint16_t& x : fb) x = f32_to_bf16(static_cast<float>(g_rng.uniform() - 0.5));
    for (float& x : bias) x = static_cast<float>(g_rng.uniform() * 2.0 - 1.0);
    // Target logits: row i < nd is near the draft logits of step i of draft stream 1 (so that drafts can stay).
    std::vector<float> logits(static_cast<size_t>(R) * stride);
    for (float& x : logits) x = bf16_to_f32(f32_to_bf16(static_cast<float>(g_rng.uniform() * 24.0 - 12.0)));
    for (int i = 0; i < nd; ++i)
        for (int v = 0; v < V; ++v)
            logits[static_cast<size_t>(i) * stride + v] = bf16_to_f32(draft_logit(base[static_cast<size_t>((7 + i) * bstride + v)], bias[static_cast<size_t>(V + v)], fb[static_cast<size_t>(v)], 30.0f)) +
                                                          static_cast<float>(g_rng.uniform() - 0.5) * 0.25f;
    std::vector<SsRowJob> jobs(R);
    for (int r = 0; r <= nd; ++r) jobs[static_cast<size_t>(r)] = job_of(1.0f, 0.9f, 40, 0.001f, false);
    jobs[static_cast<size_t>(nd + 1)] = job_of(0.8f, 1.0f, 0, 0.0f, false);
    jobs[static_cast<size_t>(off)].active = 0;   // a row that is not computed
    std::vector<float> w(static_cast<size_t>(R) * V, -1.0f), wh(w);
    std::vector<SsDesc> d(R), dh(R);
    mx_emu::launch(dim3(R), block, [&] { mxd::k_ss_rows(logits.data(), stride, jobs.data(), w.data(), d.data(), V); });
    for (int r = 0; r < R; ++r)
        ss_row_host(SsSrcF32{logits.data() + static_cast<size_t>(r) * stride}, wh.data() + static_cast<size_t>(r) * V, jobs[static_cast<size_t>(r)], &dh[static_cast<size_t>(r)], V,
                    static_cast<int>(block), g_sh);
    CHECK(w == wh);
    for (int r = 0; r < R; ++r) CHECK(same_desc(d[static_cast<size_t>(r)], dh[static_cast<size_t>(r)]));
    CHECK(w[static_cast<size_t>(off) * V] == -1.0f && d[0].norm > 0.0 && d[0].wth > 0.0f);
    // The same rows as sample jobs and as a greedy job (plain sampling on the device).
    std::vector<SsRowJob> sj(R);
    for (int r = 0; r < R; ++r) sj[static_cast<size_t>(r)] = job_of(r == 1 ? 0.0f : 1.0f, r % 2 ? 0.9f : 1.0f, 0, 0.0f, true);
    std::vector<float> w2(w.size()), w2h(w.size());
    std::vector<SsDesc> d2(R), d2h(R);
    mx_emu::launch(dim3(R), block, [&] { mxd::k_ss_rows(logits.data(), stride, sj.data(), w2.data(), d2.data(), V); });
    for (int r = 0; r < R; ++r) {
        ss_row_host(SsSrcF32{logits.data() + static_cast<size_t>(r) * stride}, w2h.data() + static_cast<size_t>(r) * V, sj[static_cast<size_t>(r)], &d2h[static_cast<size_t>(r)], V,
                    static_cast<int>(block), g_sh);
        CHECK(same_desc(d2[static_cast<size_t>(r)], d2h[static_cast<size_t>(r)]) && d2[static_cast<size_t>(r)].tok >= 0 && d2[static_cast<size_t>(r)].tok < V);
    }
    CHECK(d2[1].tok == argmax_token(logits.data() + stride, V));

    // Draft rows: nd steps x S streams.
    std::vector<float> wq(static_cast<size_t>(7) * S * V), wqh(wq.size());
    std::vector<SsDesc> dq(7 * S), dqh(7 * S);
    std::vector<SsRowJob> dj(7 * S);
    std::vector<int32_t> tok(7 * S, -5), tokh(7 * S, -5);
    const int gstep = nd > 2 ? 2 : 0, ostep = nd > 4 ? 4 : -1;   // the step with a greedy job and the step with an inactive job (stream 0)
    for (int i = 0; i < nd; ++i) {
        for (int s = 0; s < S; ++s) {
            dj[static_cast<size_t>(i * S + s)] = job_of(s == 0 && i == gstep ? 0.0f : 1.0f, 0.9f, 40, 0.001f, true);
            // The coarse form of the draft rows. Stream 1 keeps the exact form: its tokens go to the accept kernel, and a
            // token of the larger coarse set can be out of the target set (rejected at once, no kept draft to check).
            if (i % 2 == 0 && s != 1) dj[static_cast<size_t>(i * S + s)].prm.coarse = kSsDraftCoarse;
        }
        if (i == ostep) dj[static_cast<size_t>(i * S)].active = 0;
        mx_emu::launch(dim3(S), block, [&] {
            mxd::k_ss_draft_pick(base.data(), bstride, bias.data(), fb.data(), dj.data() + static_cast<size_t>(i) * S, wq.data() + static_cast<size_t>(i) * S * V,
                                 dq.data() + static_cast<size_t>(i) * S, tok.data() + static_cast<size_t>(i) * S, V, 30.0f, i);
        });
        for (int s = 0; s < S; ++s) {
            const size_t at = static_cast<size_t>(i * S + s);
            const SsSrcDraft src{base.data() + (static_cast<size_t>(s) * 7 + i) * bstride, bias.data() + static_cast<size_t>(s) * V, fb.data(), 30.0f};
            ss_row_host(src, wqh.data() + at * V, dj[at], &dqh[at], V, static_cast<int>(block), g_sh);
            if (dj[at].active) tokh[at] = dqh[at].tok;
            CHECK(same_desc(dq[at], dqh[at]) && tok[at] == tokh[at]);
        }
    }
    CHECK(wq == wqh && (ostep < 0 || tok[static_cast<size_t>(ostep * S)] == -5));
    {   // the greedy job of step gstep, stream 0: the lowest index of the largest draft logit
        float best = -INFINITY;
        int32_t bi = 0;
        for (int v = 0; v < V; ++v) {
            const float l = bf16_to_f32(draft_logit(base[static_cast<size_t>(gstep * bstride + v)], bias[static_cast<size_t>(v)], fb[static_cast<size_t>(v)], 30.0f));
            if (l > best) {
                best = l;
                bi = v;
            }
        }
        CHECK(tok[static_cast<size_t>(gstep * S)] == bi);
    }

    // Accept kernel: run A with the drafts of draft stream 1, run B with no drafts, one inactive run.
    std::vector<SsRun> runs(3);
    runs[0].row0 = 0;
    runs[0].n = nd;
    runs[0].ds = 1;
    runs[0].active = 1;
    runs[1].row0 = nd + 1;
    runs[1].n = 0;
    runs[1].active = 1;
    // one row of run A was not computed above: compute all rows now
    jobs[static_cast<size_t>(off)].active = 1;
    mx_emu::launch(dim3(R), block, [&] { mxd::k_ss_rows(logits.data(), stride, jobs.data(), w.data(), d.data(), V); });
    const SsAcceptArgs args{w.data(), d.data(), wq.data(), dq.data(), V, S};
    int kept_sum = 0;
    for (int rep = 0; rep < 4; ++rep) {
        for (int i = 0; i < nd; ++i) runs[0].drafts[i] = rep == 3 ? -1 : tok[static_cast<size_t>(i * S + 1)];   // rep 3: a draft id out of range
        for (int i = 0; i < 7; ++i) runs[0].u_acc[i] = rep == 0 ? 0.0 : (rep == 1 ? 0.999 : g_rng.uniform() * 0.5);
        for (int k = 0; k < 8; ++k) runs[0].u_fin[k] = runs[1].u_fin[k] = g_rng.uniform();
        std::vector<SsRunOut> out(3), outh(3);
        out[2].accepted = outh[2].accepted = -9;
        mx_emu::launch(dim3(3), block, [&] { mxd::k_ss_accept(args, runs.data(), out.data()); });
        for (int i = 0; i < 3; ++i) ss_accept_host(args, runs[static_cast<size_t>(i)], &outh[static_cast<size_t>(i)], static_cast<int>(block), g_sh);
        for (int i = 0; i < 3; ++i) CHECK(out[static_cast<size_t>(i)].accepted == outh[static_cast<size_t>(i)].accepted && out[static_cast<size_t>(i)].token == outh[static_cast<size_t>(i)].token);
        CHECK(out[2].accepted == -9 && out[1].accepted == 0 && out[0].token >= 0 && out[0].token < V && out[1].token >= 0 && out[1].token < V);
        kept_sum += out[0].accepted;
    }
    CHECK(kept_sum > 0);
    std::printf("V=%d block=%u drafts=%d: kept drafts of the 4 accept cases, sum %d\n", V, block, nd, kept_sum);
}

}  // namespace

int main() {
    rows_and_accept(3000, 64, 7);
    rows_and_accept(777, 32, 5);
    rows_and_accept(200058, 1024, 1);   // the shapes of the device: the real vocabulary, 1,024 threads
    return test_result("test_spec_sample_emu");
}
