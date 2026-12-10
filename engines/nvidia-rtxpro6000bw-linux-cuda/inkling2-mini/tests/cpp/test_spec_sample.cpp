// Host tests of the device sampling rules of speculative rounds (src/spec/sample_dev.hpp, node S1). The CTA
// programs run on the host with the statements of the kernels (ss_row_host, ss_accept_host).
//   1. the filtered distribution against the plain rule of src/core/sampling.hpp (compute_sampling_probs);
//   2. the sample against the inverse distribution function in ascending index; the same result for each thread count;
//   3. the accept rule against spec/accept.hpp (accept_sampling) with the same uniform values;
//   4. exactness (Monte Carlo): the output distribution of one position against plain sampling, total variation
//      distance <= 0.002 (docs/BENCHMARK_STANDARD.md level L2), and the joint distribution of 3 tokens of a
//      generation loop with rounds of 2 drafts and random values keyed by (seed, token index);
//   5. a fixed seed gives fixed tokens; the tokens of a stream do not depend on the other streams of the round.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "core/numeric.hpp"
#include "core/sampling.hpp"
#include "mini_test.hpp"
#include "spec/accept.hpp"
#include "spec/sample_dev.hpp"
#include "spec/sample_keys.hpp"

using namespace mx;
using namespace mx::spec;

namespace {

SplitMix64Source g_rng(20261210);
SsShared g_sh;

SsParams to_ss(const SamplingParams& sp) { return ss_params(sp); }
SsParams to_draft(const SamplingParams& sp) { return ss_draft_params(sp); }   // the coarse form of top-k / top-p

std::vector<float> random_logits(int V, float spread, bool bf16_values) {
    std::vector<float> l(static_cast<size_t>(V));
    for (float& x : l) {
        x = static_cast<float>((g_rng.uniform() - 0.5) * 2.0 * spread);
        if (bf16_values) x = bf16_to_f32(f32_to_bf16(x));   // equal values are frequent
    }
    return l;
}

// The row program for one row of FP32 logits.
SsDesc row(const std::vector<float>& logits, const SamplingParams& sp, int nt, std::vector<float>& w, bool sample = false, double u = 0.0) {
    const int V = static_cast<int>(logits.size());
    w.assign(static_cast<size_t>(V), -1.0f);
    SsRowJob job;
    job.prm = to_ss(sp);
    job.active = 1;
    job.sample = sample ? 1 : 0;
    job.u = u;
    SsDesc d;
    ss_row_host(SsSrcF32{logits.data()}, w.data(), job, &d, V, nt, g_sh);
    return d;
}

// 1. and 2.
void test_filters() {
    const int vocabs[] = {1, 2, 5, 37, 300, 2000};
    const float temps[] = {0.5f, 1.0f, 1.7f};
    const int topks[] = {0, 1, 3, 50};
    const float minps[] = {0.0f, 0.05f, 0.5f};
    const float topps[] = {1.0f, 0.9f, 0.5f, 0.01f};
    const int threads[] = {1, 4, 32, 1024};
    int cases = 0, boundary = 0;
    for (int V : vocabs)
        for (int rep = 0; rep < 3; ++rep) {
            const std::vector<float> logits = random_logits(V, rep == 0 ? 3.0f : (rep == 1 ? 12.0f : 30.0f), rep != 1);
            for (float T : temps)
                for (int K : topks)
                    for (float MP : minps)
                        for (float TP : topps) {
                            SamplingParams sp;
                            sp.temperature = T;
                            sp.top_k = K;
                            sp.min_p = MP;
                            sp.top_p = TP;
                            std::vector<float> ref;
                            compute_sampling_probs(logits.data(), V, sp, ref);
                            std::vector<float> w, w1;
                            const SsDesc d1 = row(logits, sp, 1, w1);
                            bool same_set = true, close = true;
                            for (int v = 0; v < V; ++v) {
                                const double p = ss_prob(w1[static_cast<size_t>(v)], v, d1);
                                same_set = same_set && ((p > 0.0) == (ref[static_cast<size_t>(v)] > 0.0f));
                                close = close && std::fabs(p - static_cast<double>(ref[static_cast<size_t>(v)])) < 2e-6;
                            }
                            CHECK(same_set);
                            CHECK(close);
                            ++cases;
                            for (int nt : threads) {
                                const double u = g_rng.uniform();
                                const SsDesc d = row(logits, sp, nt, w, true, u);
                                // The descriptor does not depend on the thread count (the sums can differ in the last bit).
                                CHECK(d.wth == d1.wth && d.ith == d1.ith && d.mx == d1.mx);
                                CHECK(std::fabs(d.norm - d1.norm) <= 1e-12 * d1.norm);
                                CHECK(w == w1);
                                // The sample: the lowest index whose running sum of kept weights is above u * norm.
                                double acc = 0.0;
                                int32_t want = -1, last = -1;
                                bool near = false;
                                for (int v = 0; v < V; ++v) {
                                    const double k = ss_kept(w1[static_cast<size_t>(v)], v, d1);
                                    if (!(k > 0.0)) continue;
                                    acc += k;
                                    last = v;
                                    near = near || std::fabs(u * d1.norm - acc) < 1e-9 * d1.norm;
                                    if (want < 0 && u * d1.norm < acc) want = v;
                                }
                                if (want < 0) want = last;
                                if (near) ++boundary;
                                else CHECK(d.tok == want);
                                CHECK(d.tok >= 0 && d.tok < V && ss_kept(w1[static_cast<size_t>(d.tok)], d.tok, d1) > 0.0f);
                            }
                        }
        }
    std::printf("filters: %d cases, %d samples near a boundary (not compared)\n", cases, boundary);
    CHECK(boundary < 5);
    // Coarse form of top-k / top-p (draft rows): the kept set holds the exact set, is {kept before, w >= a
    // threshold}, and the norm is its sum; with enough passes it is the exact set.
    int coarse_cases = 0, coarse_larger = 0;
    for (int V : {37, 300, 2000})
        for (int rep = 0; rep < 3; ++rep) {
            const std::vector<float> logits = random_logits(V, rep == 0 ? 3.0f : 12.0f, rep != 1);
            for (int K : {0, 3, 50})
                for (float TP : {1.0f, 0.9f, 0.5f})
                    for (int coarse : {1, 3, 6, 12, 64}) {
                        if (K == 0 && TP == 1.0f) continue;
                        SamplingParams sp;
                        sp.temperature = 1.0f;
                        sp.top_k = K;
                        sp.top_p = TP;
                        sp.min_p = rep == 2 ? 0.01f : 0.0f;
                        std::vector<float> w, wc(static_cast<size_t>(V));
                        const SsDesc ex = row(logits, sp, 64, w);
                        SsRowJob job;
                        job.prm = ss_draft_params(sp, 1.0f, coarse);
                        job.active = job.sample = 1;
                        job.u = g_rng.uniform();
                        SsDesc dc;
                        ss_row_host(SsSrcF32{logits.data()}, wc.data(), job, &dc, V, 64, g_sh);
                        bool superset = true, same = true;
                        double sum = 0.0;
                        float lowest = INFINITY, lowest_ex = INFINITY;
                        int n_ex = 0, n_c = 0;
                        for (int v = 0; v < V; ++v) {
                            const float ke = ss_kept(w[static_cast<size_t>(v)], v, ex), kc = ss_kept(wc[static_cast<size_t>(v)], v, dc);
                            superset = superset && (kc > 0.0f || !(ke > 0.0f));
                            same = same && ((kc > 0.0f) == (ke > 0.0f));
                            sum += kc;
                            if (kc > 0.0f && kc < lowest) lowest = kc;
                            if (ke > 0.0f && ke < lowest_ex) lowest_ex = ke;
                            n_ex += ke > 0.0f;
                            n_c += kc > 0.0f;
                        }
                        CHECK(wc == w && superset && std::fabs(sum - dc.norm) <= 1e-12 * sum);
                        CHECK(dc.tok >= 0 && dc.tok < V && ss_kept(wc[static_cast<size_t>(dc.tok)], dc.tok, dc) > 0.0f);
                        if (coarse == 64) CHECK(same);
                        // One filter and 6 passes: the interval is 0.41 of a binade in the bits of the weight, so the
                        // lowest kept weight is not below 0.55 x the exact threshold weight.
                        if (coarse == 6 && (K == 0 || TP == 1.0f)) CHECK(lowest >= 0.55f * lowest_ex);
                        ++coarse_cases;
                        coarse_larger += n_c > n_ex ? 1 : 0;
                    }
        }
    std::printf("coarse form: %d cases, %d with more kept tokens than the exact form\n", coarse_cases, coarse_larger);
    CHECK(coarse_larger > 20);
    // Greedy job: the lowest index of the largest logit.
    for (int nt : threads) {
        std::vector<float> logits = random_logits(700, 5.0f, true);
        logits[123] = 9.0f;
        logits[650] = 9.0f;
        SamplingParams sp;   // temperature 0
        std::vector<float> w;
        const SsDesc d = row(logits, sp, nt, w, true, 0.3);
        CHECK(d.tok == 123);
    }
    // A row with no finite logit gives token 0.
    {
        std::vector<float> logits(40, NAN), w;
        SamplingParams sp;
        sp.temperature = 1.0f;
        CHECK(row(logits, sp, 4, w, true, 0.5).tok == 0);
        sp.temperature = 0.0f;
        CHECK(row(logits, sp, 4, w, true, 0.5).tok == 0);
    }
    // Parameters at their limits: top_p 0 keeps one token; top_p not finite, top_k above the vocabulary and
    // min_p above 1 behave as the plain rule.
    {
        const std::vector<float> logits = random_logits(64, 4.0f, false);
        const float tps[] = {0.0f, -1.0f, INFINITY, NAN, 2.0f};
        for (float tp : tps)
            for (int k : {0, 64, 1000, -5})
                for (float mp : {0.0f, 1.0f, 3.0f, -1.0f, INFINITY}) {
                    SamplingParams sp;
                    sp.temperature = 0.9f;
                    sp.top_p = tp;
                    sp.top_k = k;
                    sp.min_p = mp;
                    std::vector<float> ref, w;
                    compute_sampling_probs(logits.data(), 64, sp, ref);
                    const SsDesc d = row(logits, sp, 8, w);
                    bool ok = true;
                    for (int v = 0; v < 64; ++v) ok = ok && std::fabs(ss_prob(w[static_cast<size_t>(v)], v, d) - static_cast<double>(ref[static_cast<size_t>(v)])) < 2e-6;
                    CHECK(ok);
                }
    }
}

// One round of one stream on the host: drafts from q rows, target rows from p rows, the accept program.
struct Sim {
    int V = 0, nt = 4;
    std::vector<float> wp, wq;       // [8, V], [7, V]
    std::vector<SsDesc> dp, dq;      // [8], [7]
    Sim(int V_, int nt_) : V(V_), nt(nt_), wp(static_cast<size_t>(8) * V_), wq(static_cast<size_t>(7) * V_), dp(8), dq(7) {}
    void target(int r, const float* logits, const SsParams& prm) {
        SsRowJob job;
        job.prm = prm;
        job.active = 1;
        ss_row_host(SsSrcF32{logits}, wp.data() + static_cast<size_t>(r) * V, job, &dp[static_cast<size_t>(r)], V, nt, g_sh);
    }
    int32_t draft(int i, const float* logits, const SsParams& prm, double u) {
        SsRowJob job;
        job.prm = prm;
        job.active = 1;
        job.sample = 1;
        job.u = u;
        ss_row_host(SsSrcF32{logits}, wq.data() + static_cast<size_t>(i) * V, job, &dq[static_cast<size_t>(i)], V, nt, g_sh);
        return dq[static_cast<size_t>(i)].tok;
    }
    SsRunOut accept(const SsRun& run) {
        SsAcceptArgs a{wp.data(), dp.data(), wq.data(), dq.data(), V, 1};
        SsRunOut out;
        out.accepted = -7;
        ss_accept_host(a, run, &out, nt, g_sh);
        return out;
    }
};

// A random source that gives a fixed list of values.
struct ListSource final : RandomSource {
    std::vector<double> v;
    size_t at = 0;
    double uniform() override { return v.at(at++); }
};

// 3. The accept program against accept_sampling of spec/accept.hpp on the same distributions and uniform values.
void test_accept_rule() {
    int hist[8] = {}, bonus = 0, compared = 0;
    for (int c = 0; c < 4000; ++c) {
        const int V = 2 + static_cast<int>(g_rng.uniform() * 60.0);
        const int n = static_cast<int>(g_rng.uniform() * 8.0);
        Sim sim(V, 1 + static_cast<int>(g_rng.uniform() * 9.0));
        SamplingParams sp;
        sp.temperature = 0.6f + static_cast<float>(g_rng.uniform());
        if (c % 3 == 1) sp.top_p = 0.8f;
        if (c % 5 == 2) sp.top_k = 6;
        if (c % 7 == 3) sp.min_p = 0.05f;
        const SsParams prm = to_ss(sp);
        std::vector<std::vector<double>> p(static_cast<size_t>(n + 1), std::vector<double>(static_cast<size_t>(V))), q(static_cast<size_t>(n), std::vector<double>(static_cast<size_t>(V)));
        SsRun run;
        run.n = n;
        run.active = 1;
        const std::vector<float> base = random_logits(V, 3.0f, true);
        for (int i = 0; i <= n; ++i) {
            // The draft row is near the target row, so that accepts and rejections both occur.
            std::vector<float> pl = base, ql;
            for (float& x : pl) x += static_cast<float>(g_rng.uniform() - 0.5) * 2.0f;
            ql = pl;
            for (float& x : ql) x += static_cast<float>(g_rng.uniform() - 0.5) * (c % 2 ? 1.0f : 0.1f);
            sim.target(i, pl.data(), prm);
            for (int v = 0; v < V; ++v) p[static_cast<size_t>(i)][static_cast<size_t>(v)] = ss_prob(sim.wp[static_cast<size_t>(i) * V + v], v, sim.dp[static_cast<size_t>(i)]);
            if (i < n) {
                run.drafts[i] = sim.draft(i, ql.data(), to_draft(sp), g_rng.uniform());
                for (int v = 0; v < V; ++v) q[static_cast<size_t>(i)][static_cast<size_t>(v)] = ss_prob(sim.wq[static_cast<size_t>(i) * V + v], v, sim.dq[static_cast<size_t>(i)]);
                CHECK(q[static_cast<size_t>(i)][static_cast<size_t>(run.drafts[i])] > 0.0);
            }
        }
        for (double& u : run.u_acc) u = g_rng.uniform();
        for (double& u : run.u_fin) u = g_rng.uniform();
        const SsRunOut out = sim.accept(run);
        // Reference: the number of kept drafts decides which uniform values accept_sampling reads.
        int k = 0;
        while (k < n && run.u_acc[k] * q[static_cast<size_t>(k)][static_cast<size_t>(run.drafts[k])] < p[static_cast<size_t>(k)][static_cast<size_t>(run.drafts[k])]) ++k;
        ListSource src;
        for (int i = 0; i < std::min(k + 1, n); ++i) src.v.push_back(run.u_acc[i]);
        src.v.push_back(run.u_fin[k]);
        std::vector<const double*> pr, qr;
        for (const auto& x : p) pr.push_back(x.data());
        for (const auto& x : q) qr.push_back(x.data());
        const AcceptResult ref = accept_sampling(pr, qr, run.drafts, V, src);
        CHECK(src.at == src.v.size());
        CHECK(out.accepted == ref.accepted);
        // The token: equal unless the uniform value is at a boundary of the running sum (another sum order).
        double tot = 0.0, acc = 0.0;
        bool near = false;
        std::vector<double> wgt(static_cast<size_t>(V));
        for (int v = 0; v < V; ++v) {
            const double pv = p[static_cast<size_t>(k)][static_cast<size_t>(v)], qv = k < n ? q[static_cast<size_t>(k)][static_cast<size_t>(v)] : 0.0;
            wgt[static_cast<size_t>(v)] = pv > qv ? pv - qv : 0.0;
            tot += wgt[static_cast<size_t>(v)];
        }
        for (int v = 0; v < V; ++v) {
            acc += wgt[static_cast<size_t>(v)];
            near = near || std::fabs(run.u_fin[k] * tot - acc) < 1e-9 * tot;
        }
        if (!near && tot > 1e-9) {
            CHECK(out.token == ref.next_token);
            ++compared;
        }
        CHECK(out.token >= 0 && out.token < V && p[static_cast<size_t>(k)][static_cast<size_t>(out.token)] > 0.0);
        hist[out.accepted]++;
        bonus += ref.bonus ? 1 : 0;
    }
    std::printf("accept rule: kept drafts 0..7: %d %d %d %d %d %d %d %d, bonus %d, tokens compared %d\n", hist[0], hist[1], hist[2], hist[3], hist[4], hist[5], hist[6],
                hist[7], bonus, compared);
    CHECK(hist[0] > 50 && hist[7] > 5 && bonus > 100 && compared > 3900);

    // Special cases. Draft distribution equal to the target distribution: each draft stays (u < 1).
    {
        const int V = 9;
        Sim sim(V, 3);
        SamplingParams sp;
        sp.temperature = 1.0f;
        const std::vector<float> l = random_logits(V, 2.0f, false);
        SsRun run;
        run.n = 7;
        run.active = 1;
        for (int i = 0; i < 8; ++i) sim.target(i, l.data(), to_ss(sp));
        for (int i = 0; i < 7; ++i) run.drafts[i] = sim.draft(i, l.data(), to_ss(sp), g_rng.uniform());
        for (double& u : run.u_acc) u = 0.999999;
        for (double& u : run.u_fin) u = 0.5;
        CHECK(sim.accept(run).accepted == 7);
        // A draft token outside the kept set of the target (p = 0) does not stay, and the residual never gives it.
        SamplingParams one = sp;
        one.top_k = 1;
        sim.target(0, l.data(), to_ss(one));
        const int32_t best = static_cast<int32_t>(std::max_element(l.begin(), l.end()) - l.begin());
        run.drafts[0] = best == 0 ? 1 : 0;
        for (double& u : run.u_acc) u = 0.0;
        SsRunOut o = sim.accept(run);
        CHECK(o.accepted == 0 && o.token == best);
        // The residual has no mass (p == q and the test fails only with u = 1): the sample comes from p.
        sim.target(0, l.data(), to_ss(sp));
        run.drafts[0] = 2;
        for (double& u : run.u_acc) u = 1.0;
        o = sim.accept(run);
        CHECK(o.accepted == 0 && o.token >= 0 && o.token < V);
        // A draft id out of range does not stay; the token comes from p.
        run.drafts[0] = V + 3;
        for (double& u : run.u_acc) u = 0.0;
        o = sim.accept(run);
        CHECK(o.accepted == 0 && o.token >= 0 && o.token < V);
        // No drafts: one sample of the anchor row (plain sampling on the device).
        run.n = 0;
        o = sim.accept(run);
        CHECK(o.accepted == 0 && o.token >= 0 && o.token < V);
        // An inactive run and an inactive row are not computed.
        run.active = 0;
        CHECK(sim.accept(run).accepted == -7);
        SsRowJob off;
        SsDesc d;
        d.tok = 77;
        std::vector<float> w(V, -3.0f);
        ss_row_host(SsSrcF32{l.data()}, w.data(), off, &d, V, 2, g_sh);
        CHECK(d.tok == 77 && w[0] == -3.0f);
    }
    // A uniform value of 1 (above the range of the random source) is past the last running sum: the last kept
    // token (the rounding rule of sample_index). An unknown phase ends a program. Penalties are not supported.
    {
        const std::vector<float> l = {0.0f, 2.0f, 1.0f, -40.0f, 1.5f, -50.0f};
        SamplingParams sp;
        sp.temperature = 1.0f;
        std::vector<float> w;
        CHECK(row(l, sp, 3, w, true, 1.0).tok == 4);
        sp.top_k = 2;
        CHECK(row(l, sp, 3, w, true, 1.0).tok == 4);
        Sim sim(6, 3);
        sim.target(0, l.data(), to_ss(sp));
        SsRun run;
        run.active = 1;
        for (double& u : run.u_fin) u = 1.0;
        CHECK(sim.accept(run).token == 4);
        SsRowJob job;
        SsDesc d;
        SsRunOut o;
        g_sh.phase = 99;
        ss_row_work(g_sh, 0, 3, 6, SsSrcF32{l.data()}, w.data(), job.prm);
        ss_row_ctrl(g_sh, 3, job, &d);
        CHECK(g_sh.phase == kSsDone);
        g_sh.phase = 99;
        const SsAcceptArgs a{sim.wp.data(), sim.dp.data(), sim.wq.data(), sim.dq.data(), 6, 1};
        ss_accept_work(g_sh, 0, 3, a, run);
        ss_accept_ctrl(g_sh, 3, a, run, &o);
        CHECK(g_sh.phase == kSsDone);
        // Guards of states that the programs do not reach: no group has mass at the end of a row; a rank above the count.
        for (int g = 0; g < kSsMaxGroups; ++g) g_sh.gd[g] = 0.0, g_sh.gi[g] = g == 0 ? 2 : 0;
        for (int t = 0; t < 3; ++t) g_sh.i[t] = 0;
        job.sample = 1;
        job.u = 0.5;
        d.tok = 9;
        ss_row_finish(g_sh, 3, job, &d, 1.0);
        CHECK(g_sh.phase == kSsDone && d.tok == 0);
        int64_t rank = 2;
        CHECK(ss_pick_rank(g_sh, 3, rank, false) == -1);
        rank = 5;
        CHECK(ss_pick_rank(g_sh, 3, rank, true) == -1);
        CHECK(ss_supported(sp));
        sp.presence_penalty = 0.5f;
        CHECK(!ss_supported(sp));
        CHECK(ss_params(SamplingParams{}).inv_t == 0.0f && ss_draft_params(sp, 0.5f).inv_t == 2.0f && ss_params(sp).top_k == 2);
        CHECK(ss_params(sp).coarse == 0 && ss_draft_params(sp).coarse == kSsDraftCoarse && ss_draft_params(SamplingParams{}).inv_t == 0.0f);
    }
    // The draft logit source gives the logits of k_draft_pick_b.
    {
        const int V = 50;
        std::vector<uint16_t> base(V), fb(V);
        std::vector<float> bs(V), l(V), w, w2(V);
        for (int v = 0; v < V; ++v) {
            base[static_cast<size_t>(v)] = f32_to_bf16(static_cast<float>(g_rng.uniform() * 40.0 - 20.0));
            fb[static_cast<size_t>(v)] = f32_to_bf16(static_cast<float>(g_rng.uniform() - 0.5));
            bs[static_cast<size_t>(v)] = static_cast<float>(g_rng.uniform() * 4.0 - 2.0);
            l[static_cast<size_t>(v)] = bf16_to_f32(draft_logit(base[static_cast<size_t>(v)], bs[static_cast<size_t>(v)], fb[static_cast<size_t>(v)], 30.0f));
        }
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_p = 0.9f;
        const SsDesc a = row(l, sp, 4, w, true, 0.37);
        SsRowJob job;
        job.prm = to_ss(sp);
        job.active = job.sample = 1;
        job.u = 0.37;
        SsDesc b;
        ss_row_host(SsSrcDraft{base.data(), bs.data(), fb.data(), 30.0f}, w2.data(), job, &b, V, 4, g_sh);
        CHECK(a.tok == b.tok && a.norm == b.norm && a.wth == b.wth && a.ith == b.ith && w == w2);
    }
}

double tv_distance(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += std::fabs(a[i] - b[i]);
    return 0.5 * s;
}

// 4a. One position: the first token of a round against plain sampling.
void test_exact_one_position(const SamplingParams& sp_in, int V, float draft_noise, const char* name) {
    const std::vector<float> pl = random_logits(V, 2.5f, true);
    std::vector<float> ql = pl;
    for (float& x : ql) x += static_cast<float>(g_rng.uniform() - 0.5) * draft_noise;
    std::vector<float> exact_f;
    compute_sampling_probs(pl.data(), V, sp_in, exact_f);
    std::vector<double> exact(exact_f.begin(), exact_f.end());
    const int N = 6000000;
    std::vector<double> f_spec(static_cast<size_t>(V), 0.0), f_plain(f_spec), f_draft(f_spec), f_dev_plain(f_spec);
    Sim sim(V, 4);
    const SsParams prm = to_ss(sp_in);
    sim.target(0, pl.data(), prm);
    uint64_t kept = 0;
    for (int t = 0; t < N; ++t) {
        SamplingParams sp = sp_in;
        sp.seed = 1000 + static_cast<uint64_t>(t);
        const int64_t gen = t % 5;   // the token index of the position
        SsRun run;
        run.n = 1;
        run.active = 1;
        ss_run_keys(sp.seed, gen, run);
        run.drafts[0] = sim.draft(0, ql.data(), to_draft(sp_in), ss_draft_u(sp.seed, gen));
        const SsRunOut o = sim.accept(run);
        const int32_t tok = o.accepted ? run.drafts[0] : o.token;
        kept += static_cast<uint64_t>(o.accepted);
        f_spec[static_cast<size_t>(tok)] += 1.0 / N;
        f_draft[static_cast<size_t>(run.drafts[0])] += 1.0 / N;
        f_plain[static_cast<size_t>(sample_logits_host(pl.data(), V, sp, static_cast<uint64_t>(gen)))] += 1.0 / N;
        run.n = 0;   // plain sampling on the device: the sample of the anchor row
        f_dev_plain[static_cast<size_t>(sim.accept(run).token)] += 1.0 / N;
    }
    double overlap = 0.0;   // sum min(p, q) with the draft distribution of the kernel (the coarse form of the filters)
    for (int v = 0; v < V; ++v) overlap += std::min(exact[static_cast<size_t>(v)], ss_prob(sim.wq[static_cast<size_t>(v)], v, sim.dq[0]));
    const double tv_exact = tv_distance(f_spec, exact), tv_plain = tv_distance(f_spec, f_plain), tv_draft = tv_distance(f_draft, exact), tv_dev = tv_distance(f_dev_plain, exact);
    std::printf("one position (%s): N=%d TV(spec, exact plain probabilities)=%.5f TV(spec, plain samples)=%.5f TV(device plain, exact)=%.5f "
                "control TV(draft tokens, exact)=%.5f accept rate=%.4f (sum min(p, q)=%.4f)\n",
                name, N, tv_exact, tv_plain, tv_dev, tv_draft, static_cast<double>(kept) / N, overlap);
    CHECK(tv_exact <= 0.002);
    CHECK(tv_plain <= 0.002);
    CHECK(tv_dev <= 0.002);
    CHECK(tv_draft > 0.02);   // control: the draft distribution alone is not the target distribution
    CHECK(std::fabs(static_cast<double>(kept) / N - overlap) < 0.002);
}

// 4b. and 5. A generation loop of one stream: Markov target and Markov draft on V tokens, rounds of `drafts`
// drafts, random values keyed by (seed, token index). Returns the first `len` tokens.
struct MarkovModel {
    int V;
    std::vector<float> pl, ql;   // [V, V]: logits of the next token after token a
};
void generate(const MarkovModel& m, const SamplingParams& sp, int first_anchor, int drafts, int len, int nt, int32_t* out) {
    const SsParams prm = to_ss(sp), dprm = to_draft(sp);
    Sim sim(m.V, nt);
    int32_t anchor = first_anchor;
    int have = 0;
    while (have < len) {
        SsRun run;
        run.n = drafts;
        run.active = 1;
        ss_run_keys(sp.seed, have, run);
        int32_t prev = anchor;
        for (int i = 0; i < drafts; ++i) {
            run.drafts[i] = sim.draft(i, m.ql.data() + static_cast<size_t>(prev) * m.V, dprm, ss_draft_u(sp.seed, have + i));
            prev = run.drafts[i];
        }
        prev = anchor;
        for (int i = 0; i <= drafts; ++i) {
            sim.target(i, m.pl.data() + static_cast<size_t>(prev) * m.V, prm);
            if (i < drafts) prev = run.drafts[i];
        }
        const SsRunOut o = sim.accept(run);
        for (int i = 0; i <= o.accepted && have < len; ++i) {
            anchor = i < o.accepted ? run.drafts[i] : o.token;
            out[have++] = anchor;
        }
    }
}
void test_exact_sequence() {
    const int V = 3, L = 3, N = 4000000;
    MarkovModel m{V, random_logits(V * V, 1.5f, false), {}};
    m.ql = m.pl;
    for (float& x : m.ql) x += static_cast<float>(g_rng.uniform() - 0.5) * 1.6f;
    SamplingParams sp;
    sp.temperature = 1.0f;
    std::vector<std::vector<float>> p(static_cast<size_t>(V));
    for (int a = 0; a < V; ++a) compute_sampling_probs(m.pl.data() + static_cast<size_t>(a) * V, V, sp, p[static_cast<size_t>(a)]);
    std::vector<double> exact(27), freq(27, 0.0);
    for (int a = 0; a < V; ++a)
        for (int b = 0; b < V; ++b)
            for (int c = 0; c < V; ++c)
                exact[static_cast<size_t>(a * 9 + b * 3 + c)] = static_cast<double>(p[0][static_cast<size_t>(a)]) * p[static_cast<size_t>(a)][static_cast<size_t>(b)] * p[static_cast<size_t>(b)][static_cast<size_t>(c)];
    int32_t t[3];
    for (int i = 0; i < N; ++i) {
        sp.seed = 77000 + static_cast<uint64_t>(i);
        generate(m, sp, 0, 2, L, 2, t);
        freq[static_cast<size_t>(t[0] * 9 + t[1] * 3 + t[2])] += 1.0 / N;
    }
    const double tv = tv_distance(freq, exact);
    std::printf("sequence of 3 tokens, rounds of 2 drafts: N=%d TV(spec, exact joint probabilities)=%.5f\n", N, tv);
    CHECK(tv <= 0.002);
}

void test_determinism_and_independence() {
    const int V = 40;
    MarkovModel m{V, random_logits(V * V, 3.0f, true), {}};
    m.ql = m.pl;
    for (float& x : m.ql) x += static_cast<float>(g_rng.uniform() - 0.5) * 1.0f;
    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 0.9f;
    sp.seed = 4242;
    int32_t a[64], b[64], c[64];
    generate(m, sp, 5, 7, 64, 8, a);
    generate(m, sp, 5, 7, 64, 8, b);
    CHECK(std::equal(a, a + 64, b));   // a fixed seed gives fixed tokens
    sp.seed = 4243;
    generate(m, sp, 5, 7, 64, 8, c);
    CHECK(!std::equal(a, a + 64, c));
    // The keys: each (seed, token index, use) has its own value, in [0, 1).
    SsRun r1, r2;
    ss_run_keys(9, 100, r1);
    ss_run_keys(9, 101, r2);
    CHECK(r1.u_acc[1] == r2.u_acc[0] && r1.u_fin[1] == r2.u_fin[0] && r1.u_fin[7] != r1.u_fin[6]);
    CHECK(r1.u_acc[0] != r1.u_fin[0] && r1.u_acc[0] != ss_draft_u(9, 100) && ss_draft_u(9, 100) != r1.u_fin[0]);
    CHECK(ss_draft_u(9, 100) != ss_draft_u(10, 100) && ss_draft_u(9, 100) >= 0.0 && ss_draft_u(9, 100) < 1.0);

    // Three runs in one round (shared arrays, as on the device): the result of a run does not depend on the
    // other runs, on its place in the round or on its place in the draft arrays.
    const int S = 3, R = 24;
    auto round_of = [&](const int order[3], const uint64_t seeds[3], const float temps[3], SsRunOut* res) {
        std::vector<float> wp(static_cast<size_t>(R) * V), wq(static_cast<size_t>(7) * S * V);
        std::vector<SsDesc> dp(R), dq(7 * S);
        std::vector<SsRun> runs(S);
        for (int place = 0; place < S; ++place) {
            const int id = order[place];   // stream id at this place
            SamplingParams p2;
            p2.temperature = temps[id];
            p2.top_p = 0.95f;
            p2.seed = seeds[id];
            const SsParams prm = to_ss(p2), dprm = to_draft(p2);
            SsRun& run = runs[static_cast<size_t>(place)];
            run.n = 7;
            run.active = 1;
            run.row0 = place * 8;
            run.ds = S - 1 - place;
            ss_run_keys(p2.seed, 10 * id, run);
            int32_t prev = id + 1;
            for (int i = 0; i < 7; ++i) {
                SsRowJob job;
                job.prm = dprm;
                job.active = job.sample = 1;
                job.u = ss_draft_u(p2.seed, 10 * id + i);
                const size_t qr = static_cast<size_t>(i) * S + run.ds;
                ss_row_host(SsSrcF32{m.ql.data() + static_cast<size_t>(prev) * V}, wq.data() + qr * V, job, &dq[qr], V, 8, g_sh);
                run.drafts[i] = prev = dq[qr].tok;
            }
            prev = id + 1;
            for (int i = 0; i < 8; ++i) {
                SsRowJob job;
                job.prm = prm;
                job.active = 1;
                ss_row_host(SsSrcF32{m.pl.data() + static_cast<size_t>(prev) * V}, wp.data() + static_cast<size_t>(run.row0 + i) * V, job, &dp[static_cast<size_t>(run.row0 + i)], V, 8, g_sh);
                if (i < 7) prev = run.drafts[i];
            }
        }
        const SsAcceptArgs args{wp.data(), dp.data(), wq.data(), dq.data(), V, S};
        for (int place = 0; place < S; ++place) ss_accept_host(args, runs[static_cast<size_t>(place)], &res[order[place]], 8, g_sh);
    };
    const int o1[3] = {0, 1, 2}, o2[3] = {2, 0, 1};
    const uint64_t s1[3] = {11, 22, 33}, s2[3] = {11, 99, 98};
    const float t1[3] = {1.0f, 1.0f, 0.7f}, t2[3] = {1.0f, 1.9f, 0.3f};
    int diff_others = 0;
    for (uint64_t rep = 0; rep < 200; ++rep) {
        const uint64_t sa[3] = {s1[0] + rep * 1000, s1[1], s1[2]}, sb[3] = {s2[0] + rep * 1000, s2[1] + rep, s2[2] + rep};
        SsRunOut ra[3], rb[3];
        round_of(o1, sa, t1, ra);
        round_of(o2, sb, t2, rb);
        CHECK(ra[0].accepted == rb[0].accepted && ra[0].token == rb[0].token);
        diff_others += (ra[1].accepted != rb[1].accepted || ra[1].token != rb[1].token) ? 1 : 0;
    }
    CHECK(diff_others > 100);   // control: the other streams did change
}

}  // namespace

int main() {
    test_filters();
    test_accept_rule();
    SamplingParams t1;
    t1.temperature = 1.0f;
    test_exact_one_position(t1, 12, 2.0f, "temperature 1.0");
    SamplingParams f;
    f.temperature = 0.8f;
    f.top_p = 0.9f;
    f.top_k = 8;
    f.min_p = 0.02f;
    test_exact_one_position(f, 16, 2.0f, "temperature 0.8, top_p 0.9, top_k 8, min_p 0.02");
    SamplingParams tp;
    tp.temperature = 1.0f;
    tp.top_p = 0.9f;
    test_exact_one_position(tp, 12, 3.0f, "temperature 1.0, top_p 0.9");
    test_exact_sequence();
    test_determinism_and_independence();
    return test_result("test_spec_sample");
}
