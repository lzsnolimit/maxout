// Sampling on the device for speculative rounds (node S1): the filtered distribution of a logit row, a sample
// from it, and the exact accept rule of one run (docs/DECODE_PATH.md section 7; rules: docs/DRAFT_MODEL.md
// section 5). Host code and device code share this file: the kernels of kernels/spec_sample.cuh run the CTA
// programs below with one device thread per `tid`, and the host functions ss_row_host and ss_accept_host run the
// same statements in sequence. So a host test of these functions tests the arithmetic and the order of the kernels.
//
// Distribution of a row (the plain rule of src/core/sampling.hpp, `candidates`):
//   z_v = (logit_v - max) * (1 / temperature) in FP32; weight w_v = expf(z_v) when z_v > -18, else 0;
//   order of the tokens: weight descending, index ascending at equal weights;
//   top-k keeps the first k tokens of the order; min-p keeps the tokens with w >= min_p (the largest weight is 1);
//   top-p keeps the shortest prefix of the order whose sum is >= top_p * (sum of the tokens kept so far).
// Each filter keeps a prefix of the order, so the kept set is {w > wth} + {w == wth and index <= ith}: the
// descriptor SsDesc. The probability of a kept token is w / norm.
//
// A CTA program has phases, and a phase has 3 steps. Work step: each thread works on its own tokens and writes
// its own entry of the shared arrays. Reduce step: the first thread of each group of 32 threads adds the 32
// entries of its group. Control step: thread 0 reads the group results in ascending order and selects the next
// phase. Token ownership in a pass over the vocabulary: group g has the contiguous range [g * gs, (g + 1) * gs),
// gs = ceil(V / groups), and lane l of the group has the tokens r0 + l, r0 + l + 32, ...: the 32 lanes of a warp
// read 32 successive values in each step (one memory transaction; a contiguous segment per thread gave 32
// transactions per load and was the limiting factor of the second form; one thread that read 1,024 shared values
// in the control step was the limiting factor of the first form). A search in ascending token index (the sample,
// the rank of a tie) first selects the group from the group sums, then runs one more phase on the range of that
// group with a contiguous mini-segment per thread (about 7 tokens), then one thread walks its mini-segment.
// All sums are FP64 sums in a fixed order (ascending inside the tokens of a thread, ascending lane inside a
// group, ascending group), so the result does not depend on the timing of the threads. A sample is the inverse
// distribution function in ascending token index (the rule of spec/accept.hpp, sample_index).
#pragma once
#include <math.h>

#include <cstdint>

#include "core/hd.hpp"
#include "core/numeric.hpp"
#include "spec/draft_math.hpp"

namespace mx::spec {

inline constexpr int kSsMaxThreads = 1024;
inline constexpr int kSsGroup = 32;                  // threads per group of the reduce step
inline constexpr int kSsMaxGroups = kSsMaxThreads / kSsGroup;
inline constexpr float kSsMinZ = -18.0f;             // candidates have z > -18 (src/core/sampling.hpp)
inline constexpr uint32_t kSsLoBits = 0x322BCC77u;   // 1.0e-8f: below expf(-18) = 1.52e-8, so below each weight above 0
inline constexpr uint32_t kSsOneBits = 0x3F800000u;  // 1.0f: the largest weight
inline constexpr int32_t kSsAll = 0x7fffffff;

// Sampling parameters of one row. inv_t <= 0: greedy (the token is the index of the largest logit, the lowest
// index at a tie; no weights are written).
struct SsParams {
    float inv_t = 0.0f;    // 1.0f / temperature
    float top_p = 1.0f;    // >= 1: off
    float min_p = 0.0f;    // <= 0: off
    int32_t top_k = 0;     // <= 0: off
    // > 0: the bisection of top-k and of top-p stops after this number of passes and keeps all weights >= the
    // lower end of its interval: the kept set holds the exact set and some tokens just below it. For draft rows
    // only (the accept rule is exact for each draft distribution that the test knows); 0 for target rows.
    int32_t coarse = 0;
};

// The filtered distribution of one row: kept(v) = w_v > wth || (w_v == wth && v <= ith), with w_v > 0.
struct SsDesc {
    double norm = 0.0;     // sum of the kept weights
    float mx = 0.0f;       // largest logit
    float wth = 0.0f;
    int32_t ith = -1;
    int32_t tok = -1;      // the sampled token (or the greedy token) when the job asked for one
};

struct SsRowJob {
    SsParams prm;
    int32_t active = 0;    // 0: the row is not computed
    int32_t sample = 0;    // 1: SsDesc::tok = a sample with the uniform value u (or the greedy token)
    double u = 0.0;        // uniform value in [0, 1)
};

// One run of a verify round for the accept rule: the anchor row row0 of the target arrays and n draft tokens;
// target row row0 + i judges draft i; the draft arrays hold the distribution of draft i of draft stream ds at
// [i * q_streams + ds]. u_acc[i]: the uniform value of the test of draft i; u_fin[k]: the uniform value of the
// token after k kept drafts (the residual sample for k < n, the sample of target row row0 + n for k == n).
struct SsRun {
    double u_acc[7];
    double u_fin[8];
    int32_t drafts[7];
    int32_t row0 = 0;
    int32_t n = 0;
    int32_t ds = 0;
    int32_t active = 0;
    int32_t pad = 0;
};
struct SsRunOut {
    int32_t accepted = 0;   // kept drafts (0..n)
    int32_t token = 0;      // the token after the kept drafts
};

// Logit sources of a row.
struct SsSrcF32 {
    const float* p;
    MX_HD float operator()(int v) const { return p[v]; }
};
// Draft logits of one step and stream (kernels/draft_batch.cuh, k_draft_pick_b): base BF16 [V], bias_sum FP32 [V],
// fold_bias BF16 [V].
struct SsSrcDraft {
    const uint16_t* base;
    const float* bias_sum;
    const uint16_t* fold_bias;
    float cap;
    MX_HD float operator()(int v) const { return bf16_to_f32(draft_logit(base[v], bias_sum[v], fold_bias[v], cap)); }
};

MX_HD inline float ss_weight(float logit, float mx, float inv_t) {
    const float z = (logit - mx) * inv_t;
    return z > kSsMinZ ? expf(z) : 0.0f;
}
MX_HD inline bool ss_in(float w, int32_t v, float wth, int32_t ith) { return w > wth || (w == wth && v <= ith); }
// Kept weight of token v (0 when the token is not kept).
MX_HD inline float ss_kept(float w, int32_t v, const SsDesc& d) { return (w > 0.0f && ss_in(w, v, d.wth, d.ith)) ? w : 0.0f; }
MX_HD inline double ss_prob(float w, int32_t v, const SsDesc& d) { return static_cast<double>(ss_kept(w, v, d)) / d.norm; }

enum : int32_t { kSsDone = -1, kSsMax = 0, kSsArgIdx, kSsWeight, kSsStat, kSsTieCnt, kSsTieMini, kSsTieFind, kSsMini, kSsWalk, kSsTest, kSsSum };
enum : int32_t { kSsBisK = 0, kSsAboveK, kSsSurv, kSsBisP, kSsAboveP, kSsNorm };

// Shared state of one CTA.
struct SsShared {
    double d[kSsMaxThreads];
    int32_t i[kSsMaxThreads];
    float f[kSsMaxThreads];
    float f2[kSsMaxThreads];
    double gd[kSsMaxGroups];    // group results of the reduce step
    int32_t gi[kSsMaxGroups];
    float gf[kSsMaxGroups];
    float gf2[kSsMaxGroups];
    SsDesc dpk, dqk;            // accept program: the descriptors of the target row and the draft row of the last token
    double inv_p, inv_q;        // 1 / norm of these rows
    double total, surv, cutoff, s_above, target, acc0, acc_g;
    float mx, thr, wt, wth_cur;
    uint32_t lo, hi;
    int32_t phase, mode, ith_cur, ith_new, ncand, c_above, tie_seg, tie_rank, walk_seg, sel_g, tok, k, resid, use_p, passes;
};

MX_HD inline int ss_groups(int nt) { return (nt + kSsGroup - 1) / kSsGroup; }

// Token range of group g: [r0, r1).
MX_HD inline void ss_group_range(int g, int nt, int V, int& r0, int& r1) {
    const int ng = ss_groups(nt), gs = (V + ng - 1) / ng;
    r0 = g * gs < V ? g * gs : V;
    r1 = r0 + gs < V ? r0 + gs : V;
}
// Tokens of thread tid in a pass over the vocabulary: v0, v0 + step, ... below v1.
MX_HD inline void ss_own(int tid, int nt, int V, int& v0, int& v1, int& step) {
    const int g = tid / kSsGroup;
    int r0;
    ss_group_range(g, nt, V, r0, v1);
    step = (g + 1) * kSsGroup <= nt ? kSsGroup : nt - g * kSsGroup;
    v0 = r0 + (tid - g * kSsGroup);
}
// Mini-segment of thread tid in the range of group g: [v0, v1).
MX_HD inline void ss_mini(int tid, int nt, int V, int g, int& v0, int& v1) {
    int r0, r1;
    ss_group_range(g, nt, V, r0, r1);
    const int ms = (r1 - r0 + nt - 1) / nt;
    v0 = r0 + tid * ms < r1 ? r0 + tid * ms : r1;
    v1 = v0 + ms < r1 ? v0 + ms : r1;
}

// Reduce step of a phase: the first thread of group g adds the entries of the threads [32 g, 32 g + 32).
MX_HD inline void ss_reduce(SsShared& sh, int tid, int nt) {
    if (tid % kSsGroup != 0) return;
    const int g = tid / kSsGroup, t1 = tid + kSsGroup < nt ? tid + kSsGroup : nt;
    switch (sh.phase) {
    case kSsMax: {
        float m = -INFINITY;
        for (int t = tid; t < t1; ++t)
            if (sh.f[t] > m) m = sh.f[t];
        sh.gf[g] = m;
    } break;
    case kSsArgIdx: {
        int32_t b = kSsAll;
        for (int t = tid; t < t1; ++t)
            if (sh.i[t] < b) b = sh.i[t];
        sh.gi[g] = b;
    } break;
    case kSsStat: {
        double sum = 0.0;
        int32_t c = 0;
        float mx = -INFINITY, mn = INFINITY;
        for (int t = tid; t < t1; ++t) {
            sum += sh.d[t];
            c += sh.i[t];
            if (sh.f[t] > mx) mx = sh.f[t];
            if (sh.f2[t] < mn) mn = sh.f2[t];
        }
        sh.gd[g] = sum;
        sh.gi[g] = c;
        sh.gf[g] = mx;
        sh.gf2[g] = mn;
    } break;
    case kSsWeight:
    case kSsTieCnt:
    case kSsTieMini:
    case kSsMini:
    case kSsSum: {
        double sum = 0.0;
        int32_t c = 0;
        for (int t = tid; t < t1; ++t) {
            sum += sh.d[t];
            c += sh.i[t];
        }
        sh.gd[g] = sum;
        sh.gi[g] = c;
    } break;
    default:
        break;
    }
}

// Selects the group of the target value from the group sums of a pass: the first group with a sum above 0 whose
// running sum is above the target, else the last group with a sum above 0 (rounding of the sums). sel_g = -1:
// no group has a sum above 0. acc_g: the running sum before the group.
MX_HD inline void ss_pick_group(SsShared& sh, int nt) {
    double acc = 0.0, last_acc = 0.0;
    int32_t sel = -1, last = -1;
    const int ng = ss_groups(nt);
    for (int g = 0; g < ng; ++g) {
        if (!(sh.gd[g] > 0.0)) continue;
        last = g;
        last_acc = acc;
        if (sh.target < acc + sh.gd[g]) {
            sel = g;
            break;
        }
        acc += sh.gd[g];
    }
    if (sel < 0) {
        sel = last;
        acc = last_acc;
    }
    sh.sel_g = sel;
    sh.acc_g = acc;
}
// Selects the thread whose mini-segment holds the target value, from the sums of the mini-segment phase (the
// same rule, first over the groups of threads, then inside the group). The running sum starts at acc_g.
MX_HD inline void ss_pick_segment(SsShared& sh, int nt) {
    double acc = sh.acc_g, last_acc = sh.acc_g;
    int32_t sel = -1, last = -1;
    const int ng = ss_groups(nt);
    sh.tok = -1;
    sh.walk_seg = -1;
    sh.acc0 = acc;
    for (int g = 0; g < ng; ++g) {
        if (!(sh.gd[g] > 0.0)) continue;
        last = g;
        last_acc = acc;
        if (sh.target < acc + sh.gd[g]) {
            sel = g;
            break;
        }
        acc += sh.gd[g];
    }
    if (sel < 0) {
        sel = last;
        acc = last_acc;
    }
    if (sel < 0) return;   // no mass
    const int t0 = sel * kSsGroup, t1 = t0 + kSsGroup < nt ? t0 + kSsGroup : nt;
    int32_t seg = -1;
    last = -1;
    last_acc = acc;
    for (int t = t0; t < t1; ++t) {
        if (!(sh.d[t] > 0.0)) continue;
        last = t;
        last_acc = acc;
        if (sh.target < acc + sh.d[t]) {
            seg = t;
            break;
        }
        acc += sh.d[t];
    }
    if (seg < 0) {
        seg = last;
        acc = last_acc;
    }
    sh.walk_seg = seg;
    sh.acc0 = acc;
}
// Selects the entry that holds rank `rank` (1-based) of a count: the group from gi, then the thread from i.
// Returns the thread (-1: the rank is above the count) and leaves the rank inside the thread in `rank`.
MX_HD inline int32_t ss_pick_rank(const SsShared& sh, int nt, int64_t& rank, bool groups_only) {
    const int ng = ss_groups(nt);
    int64_t cum = 0;
    int gsel = -1;
    for (int g = 0; g < ng; ++g) {
        if (cum + sh.gi[g] >= rank) {
            gsel = g;
            break;
        }
        cum += sh.gi[g];
    }
    if (gsel < 0) return -1;
    if (groups_only) {
        rank -= cum;
        return gsel;
    }
    for (int t = gsel * kSsGroup; t < nt && t < (gsel + 1) * kSsGroup; ++t) {
        if (cum + sh.i[t] >= rank) {
            rank -= cum;
            return t;
        }
        cum += sh.i[t];
    }
    return -1;
}

// ---------------------------------------------------------------------------------------------------------------
// Row program: the descriptor of the row and, when the job asks for it, one token.
// w: [V] the weights of the row (output of the weight phase, input of the later phases).
template <class Src>
MX_HD inline void ss_row_work(SsShared& sh, int tid, int nt, int V, const Src& L, float* w, const SsParams& prm) {
    int v0, v1, step;
    ss_own(tid, nt, V, v0, v1, step);
    switch (sh.phase) {
    case kSsMax: {
        float m = -INFINITY;
        for (int v = v0; v < v1; v += step) {
            const float l = L(v);
            if (l > m) m = l;
        }
        sh.f[tid] = m;
    } break;
    case kSsArgIdx: {
        int32_t b = kSsAll;
        for (int v = v0; v < v1; v += step)
            if (L(v) == sh.mx) {
                b = v;
                break;
            }
        sh.i[tid] = b;
    } break;
    case kSsWeight: {
        double s = 0.0;
        int32_t c = 0;
        for (int v = v0; v < v1; v += step) {
            const float x = ss_weight(L(v), sh.mx, prm.inv_t);
            w[v] = x;
            if (x > 0.0f) {
                s += static_cast<double>(x);
                ++c;
            }
        }
        sh.d[tid] = s;
        sh.i[tid] = c;
    } break;
    case kSsStat: {
        // Sum and count of the kept weights >= thr. In a bisection also the smallest and the largest kept weight
        // in the present interval [lo, hi]: when they are equal, that weight is the threshold.
        double s = 0.0;
        int32_t c = 0;
        float mx = -INFINITY, mn = INFINITY;
        const bool bis = sh.mode == kSsBisK || sh.mode == kSsBisP;
        const float wlo = bits_to_f32(sh.lo), whi = bits_to_f32(sh.hi);
        for (int v = v0; v < v1; v += step) {
            const float x = w[v];
            if (!(x > 0.0f && ss_in(x, v, sh.wth_cur, sh.ith_cur))) continue;
            if (x >= sh.thr) {
                s += static_cast<double>(x);
                ++c;
            }
            if (bis && x >= wlo && x <= whi) {
                if (x > mx) mx = x;
                if (x < mn) mn = x;
            }
        }
        sh.d[tid] = s;
        sh.i[tid] = c;
        sh.f[tid] = mx;
        sh.f2[tid] = mn;
    } break;
    case kSsTieCnt: {
        int32_t c = 0;
        for (int v = v0; v < v1; v += step) {
            const float x = w[v];
            if (x == sh.wt && ss_in(x, v, sh.wth_cur, sh.ith_cur)) ++c;
        }
        sh.d[tid] = 0.0;
        sh.i[tid] = c;
    } break;
    case kSsTieMini: {
        ss_mini(tid, nt, V, sh.sel_g, v0, v1);
        int32_t c = 0;
        for (int v = v0; v < v1; ++v) {
            const float x = w[v];
            if (x == sh.wt && ss_in(x, v, sh.wth_cur, sh.ith_cur)) ++c;
        }
        sh.d[tid] = 0.0;
        sh.i[tid] = c;
    } break;
    case kSsTieFind: {
        if (tid != sh.tie_seg) break;
        ss_mini(tid, nt, V, sh.sel_g, v0, v1);
        int32_t r = sh.tie_rank;
        for (int v = v0; v < v1; ++v) {
            const float x = w[v];
            if (x == sh.wt && ss_in(x, v, sh.wth_cur, sh.ith_cur) && --r == 0) {
                sh.ith_new = v;
                break;
            }
        }
    } break;
    case kSsMini: {
        ss_mini(tid, nt, V, sh.sel_g, v0, v1);
        double s = 0.0;
        for (int v = v0; v < v1; ++v) {
            const float x = w[v];
            if (x > 0.0f && ss_in(x, v, sh.wth_cur, sh.ith_cur)) s += static_cast<double>(x);
        }
        sh.d[tid] = s;
        sh.i[tid] = 0;
    } break;
    case kSsWalk: {
        if (tid != sh.walk_seg) break;
        ss_mini(tid, nt, V, sh.sel_g, v0, v1);
        double acc = sh.acc0;
        int32_t last = -1, tok = -1;
        for (int v = v0; v < v1; ++v) {
            const float x = w[v];
            if (!(x > 0.0f && ss_in(x, v, sh.wth_cur, sh.ith_cur))) continue;
            acc += static_cast<double>(x);
            last = v;
            if (sh.target < acc) {
                tok = v;
                break;
            }
        }
        sh.tok = tok >= 0 ? tok : last;
    } break;
    default:
        break;
    }
}

MX_HD inline void ss_row_finish(SsShared& sh, int nt, const SsRowJob& job, SsDesc* out, double norm) {
    out->norm = norm;
    out->mx = sh.mx;
    out->wth = sh.wth_cur;
    out->ith = sh.ith_cur;
    if (!job.sample) {
        sh.phase = kSsDone;
        return;
    }
    sh.target = job.u * norm;
    ss_pick_group(sh, nt);   // gd[] holds the group sums of the kept weights
    if (sh.sel_g < 0) {
        out->tok = 0;
        sh.phase = kSsDone;
        return;
    }
    sh.phase = kSsMini;
}
MX_HD inline void ss_row_stat(SsShared& sh, int32_t mode, float thr) {
    sh.mode = mode;
    sh.thr = thr;
    sh.phase = kSsStat;
}
MX_HD inline void ss_row_bisect(SsShared& sh, int32_t mode) {
    sh.lo = kSsLoBits;
    sh.hi = kSsOneBits;
    sh.passes = 0;
    ss_row_stat(sh, mode, bits_to_f32(sh.lo + (sh.hi - sh.lo + 1u) / 2u));
}
// The filters after top-k: min-p, then top-p, then the norm.
MX_HD inline void ss_row_after_k(SsShared& sh, int nt, const SsRowJob& job, SsDesc* out) {
    const SsParams& prm = job.prm;
    if (prm.min_p > 0.0f && isfinite(prm.min_p)) {
        const float th = prm.min_p < 1.0f ? prm.min_p : 1.0f;
        if (th > sh.wth_cur) {
            sh.wth_cur = th;
            sh.ith_cur = kSsAll;
        }
    }
    const bool changed = sh.wth_cur > 0.0f;
    if (sh.use_p) {
        if (changed) {
            ss_row_stat(sh, kSsSurv, 0.0f);
        } else {
            sh.surv = sh.total;
            double tp = static_cast<double>(prm.top_p);
            if (tp < 1e-6) tp = 1e-6;
            sh.cutoff = tp * sh.surv;
            ss_row_bisect(sh, kSsBisP);
        }
    } else if (changed) {
        ss_row_stat(sh, kSsNorm, 0.0f);
    } else {
        ss_row_finish(sh, nt, job, out, sh.total);
    }
}

// Control step of the row program (thread 0, after the reduce step of each phase).
MX_HD inline void ss_row_ctrl(SsShared& sh, int nt, const SsRowJob& job, SsDesc* out) {
    const SsParams& prm = job.prm;
    const int ng = ss_groups(nt);
    switch (sh.phase) {
    case kSsMax: {
        float m = -INFINITY;
        for (int g = 0; g < ng; ++g)
            if (sh.gf[g] > m) m = sh.gf[g];
        sh.mx = m;
        sh.wth_cur = 0.0f;
        sh.ith_cur = -1;
        sh.lo = sh.hi = 0u;
        sh.mode = kSsNorm;
        sh.phase = prm.inv_t > 0.0f ? kSsWeight : kSsArgIdx;
    } break;
    case kSsArgIdx: {
        int32_t b = kSsAll;
        for (int g = 0; g < ng; ++g)
            if (sh.gi[g] < b) b = sh.gi[g];
        out->norm = 1.0;
        out->mx = sh.mx;
        out->wth = 0.0f;
        out->ith = -1;
        out->tok = b == kSsAll ? 0 : b;
        sh.phase = kSsDone;
    } break;
    case kSsWeight: {
        double total = 0.0;
        int32_t n = 0;
        for (int g = 0; g < ng; ++g) {
            total += sh.gd[g];
            n += sh.gi[g];
        }
        sh.total = total;
        sh.ncand = n;
        if (!(total > 0.0)) {   // no finite logit
            out->norm = 0.0;
            out->mx = sh.mx;
            out->wth = 0.0f;
            out->ith = -1;
            out->tok = 0;
            sh.phase = kSsDone;
            break;
        }
        sh.use_p = (isfinite(prm.top_p) && prm.top_p < 1.0f) ? 1 : 0;
        if (prm.top_k > 0 && prm.top_k < n) ss_row_bisect(sh, kSsBisK);
        else ss_row_after_k(sh, nt, job, out);
    } break;
    case kSsStat: {
        double S = 0.0;
        int32_t C = 0;
        for (int g = 0; g < ng; ++g) {
            S += sh.gd[g];
            C += sh.gi[g];
        }
        switch (sh.mode) {
        case kSsBisK:
        case kSsBisP: {
            const uint32_t mid = f32_to_bits(sh.thr);
            const bool pred = sh.mode == kSsBisK ? C >= prm.top_k : S >= sh.cutoff;
            float imx = -INFINITY, imn = INFINITY;
            for (int g = 0; g < ng; ++g) {
                if (sh.gf[g] > imx) imx = sh.gf[g];
                if (sh.gf2[g] < imn) imn = sh.gf2[g];
            }
            if (imn == imx) {   // one weight value is left in [lo, hi]: it is the largest threshold with a true test
                sh.lo = f32_to_bits(imx);
                sh.hi = sh.lo;
            } else if (pred) {
                sh.lo = mid;
            } else {
                sh.hi = mid - 1u;
            }
            if (sh.lo < sh.hi && prm.coarse > 0 && ++sh.passes >= prm.coarse) {
                // Coarse form (draft rows): the test is true at lo, so all kept weights >= lo hold the exact set.
                const float wlo = bits_to_f32(sh.lo);
                if (wlo > sh.wth_cur) {
                    sh.wth_cur = wlo;
                    sh.ith_cur = kSsAll;
                }
                if (sh.mode == kSsBisK) ss_row_after_k(sh, nt, job, out);
                else ss_row_stat(sh, kSsNorm, 0.0f);
                break;
            }
            if (sh.lo < sh.hi) {
                sh.thr = bits_to_f32(sh.lo + (sh.hi - sh.lo + 1u) / 2u);
                break;
            }
            sh.wt = bits_to_f32(sh.lo);
            if (sh.lo == kSsOneBits) {   // no weight is above 1
                sh.c_above = 0;
                sh.s_above = 0.0;
                sh.phase = kSsTieCnt;
            } else {
                ss_row_stat(sh, sh.mode == kSsBisK ? kSsAboveK : kSsAboveP, bits_to_f32(sh.lo + 1u));
            }
        } break;
        case kSsAboveK:
        case kSsAboveP:
            sh.c_above = C;
            sh.s_above = S;
            sh.phase = kSsTieCnt;
            break;
        case kSsSurv: {
            sh.surv = S;
            double tp = static_cast<double>(prm.top_p);
            if (tp < 1e-6) tp = 1e-6;
            sh.cutoff = tp * sh.surv;
            ss_row_bisect(sh, kSsBisP);
        } break;
        default:   // kSsNorm
            ss_row_finish(sh, nt, job, out, S);
            break;
        }
    } break;
    case kSsTieCnt: {
        int32_t nt_ties = 0;
        for (int g = 0; g < ng; ++g) nt_ties += sh.gi[g];
        int64_t m;
        if (sh.mode == kSsAboveK || sh.mode == kSsBisK) {
            m = static_cast<int64_t>(prm.top_k) - sh.c_above;
        } else {
            // The smallest m >= 1 with s_above + m * wt >= cutoff.
            const double wt = static_cast<double>(sh.wt);
            m = static_cast<int64_t>(ceil((sh.cutoff - sh.s_above) / wt));
            if (m < 1) m = 1;
            if (m > nt_ties) m = nt_ties;
            while (m > 1 && sh.s_above + static_cast<double>(m - 1) * wt >= sh.cutoff) --m;
            while (m < nt_ties && sh.s_above + static_cast<double>(m) * wt < sh.cutoff) ++m;
        }
        if (m < 1) m = 1;
        sh.tie_seg = -1;
        if (m >= nt_ties) {   // all tokens of this weight that the filters before kept stay
            sh.ith_new = sh.wt == sh.wth_cur ? sh.ith_cur : kSsAll;
            sh.phase = kSsTieFind;
            break;
        }
        // The m-th token of this weight in ascending index: its group, then the mini-segment phase of the group.
        sh.sel_g = ss_pick_rank(sh, nt, m, true);
        sh.tie_rank = static_cast<int32_t>(m);
        sh.phase = kSsTieMini;
    } break;
    case kSsTieMini: {
        int64_t m = sh.tie_rank;
        sh.tie_seg = ss_pick_rank(sh, nt, m, false);
        sh.tie_rank = static_cast<int32_t>(m);
        sh.phase = kSsTieFind;
    } break;
    case kSsTieFind: {
        const bool was_k = sh.mode == kSsAboveK || sh.mode == kSsBisK;
        sh.wth_cur = sh.wt;
        sh.ith_cur = sh.ith_new;
        if (was_k) ss_row_after_k(sh, nt, job, out);
        else ss_row_stat(sh, kSsNorm, 0.0f);
    } break;
    case kSsMini:
        ss_pick_segment(sh, nt);
        sh.phase = kSsWalk;
        break;
    case kSsWalk:
        out->tok = sh.tok < 0 ? 0 : sh.tok;
        sh.phase = kSsDone;
        break;
    default:
        sh.phase = kSsDone;
        break;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Accept program of one run. wp: target weights [rows, V]; dp: target descriptors [rows]; wq: draft weights
// [7 * q_streams, V]; dq: draft descriptors [7 * q_streams].
struct SsAcceptArgs {
    const float* wp;
    const SsDesc* dp;
    const float* wq;
    const SsDesc* dq;
    int32_t V;
    int32_t q_streams;
};

// Weight of token v in the last sample of the run: the residual max(p - q, 0), or p (sh.resid = 0).
MX_HD inline double ss_accept_weight(const SsShared& sh, const float* wp_row, const float* wq_row, int v) {
    const double p = static_cast<double>(ss_kept(wp_row[v], v, sh.dpk)) * sh.inv_p;
    if (!sh.resid) return p;
    const double q = static_cast<double>(ss_kept(wq_row[v], v, sh.dqk)) * sh.inv_q;
    return p > q ? p - q : 0.0;
}

MX_HD inline void ss_accept_work(SsShared& sh, int tid, int nt, const SsAcceptArgs& a, const SsRun& run) {
    if (sh.phase != kSsSum && sh.phase != kSsMini && !(sh.phase == kSsWalk && tid == sh.walk_seg)) return;
    const float* wp_row = a.wp + static_cast<int64_t>(run.row0 + sh.k) * a.V;
    const float* wq_row = sh.resid ? a.wq + (static_cast<int64_t>(sh.k) * a.q_streams + run.ds) * a.V : nullptr;
    if (sh.phase == kSsSum) {
        int v0, v1, step;
        ss_own(tid, nt, a.V, v0, v1, step);
        double s = 0.0;
        for (int v = v0; v < v1; v += step) {
            const double r = ss_accept_weight(sh, wp_row, wq_row, v);
            if (r > 0.0) s += r;
        }
        sh.d[tid] = s;
        sh.i[tid] = 0;
        return;
    }
    int v0, v1;
    ss_mini(tid, nt, a.V, sh.sel_g, v0, v1);
    if (sh.phase == kSsMini) {
        double s = 0.0;
        for (int v = v0; v < v1; ++v) {
            const double r = ss_accept_weight(sh, wp_row, wq_row, v);
            if (r > 0.0) s += r;
        }
        sh.d[tid] = s;
        sh.i[tid] = 0;
    } else {
        double acc = sh.acc0;
        int32_t last = -1, tok = -1;
        for (int v = v0; v < v1; ++v) {
            const double r = ss_accept_weight(sh, wp_row, wq_row, v);
            if (!(r > 0.0)) continue;
            acc += r;
            last = v;
            if (sh.target < acc) {
                tok = v;
                break;
            }
        }
        sh.tok = tok >= 0 ? tok : last;
    }
}

MX_HD inline void ss_accept_ctrl(SsShared& sh, int nt, const SsAcceptArgs& a, const SsRun& run, SsRunOut* out) {
    switch (sh.phase) {
    case kSsTest: {
        // Draft i stays if u * q(x) < p(x) (spec/accept.hpp, accept_sampling).
        int32_t k = 0;
        for (; k < run.n; ++k) {
            const int32_t x = run.drafts[k];
            if (x < 0 || x >= a.V) break;
            const int64_t pr = run.row0 + k, qr = static_cast<int64_t>(k) * a.q_streams + run.ds;
            const double p = ss_prob(a.wp[pr * a.V + x], x, a.dp[pr]);
            const double q = ss_prob(a.wq[qr * a.V + x], x, a.dq[qr]);
            if (!(run.u_acc[k] * q < p)) break;
        }
        sh.k = k;
        sh.resid = (k < run.n && run.drafts[k] >= 0 && run.drafts[k] < a.V) ? 1 : 0;
        sh.dpk = a.dp[run.row0 + k];
        sh.inv_p = 1.0 / sh.dpk.norm;
        if (sh.resid) {
            sh.dqk = a.dq[static_cast<int64_t>(k) * a.q_streams + run.ds];
            sh.inv_q = 1.0 / sh.dqk.norm;
        }
        sh.phase = kSsSum;
    } break;
    case kSsSum: {
        double total = 0.0;
        for (int g = 0; g < ss_groups(nt); ++g) total += sh.gd[g];
        if (!(total > 0.0)) {
            if (sh.resid) {   // the residual has no mass (rounding): the sample comes from p
                sh.resid = 0;
                break;
            }
            out->accepted = sh.k;
            out->token = 0;
            sh.phase = kSsDone;
            break;
        }
        sh.target = run.u_fin[sh.k] * total;
        ss_pick_group(sh, nt);
        sh.phase = kSsMini;
    } break;
    case kSsMini:
        ss_pick_segment(sh, nt);
        sh.phase = kSsWalk;
        break;
    case kSsWalk:
        out->accepted = sh.k;
        out->token = sh.tok < 0 ? 0 : sh.tok;
        sh.phase = kSsDone;
        break;
    default:
        sh.phase = kSsDone;
        break;
    }
}

#ifndef __CUDACC__
// The CTA programs on the host: the steps of `nt` threads in sequence (the statements of the kernels).
template <class Src>
inline void ss_row_host(const Src& src, float* w, const SsRowJob& job, SsDesc* desc, int V, int nt, SsShared& sh) {
    if (!job.active) return;
    sh.phase = kSsMax;
    while (sh.phase >= 0) {
        for (int tid = 0; tid < nt; ++tid) ss_row_work(sh, tid, nt, V, src, w, job.prm);
        for (int tid = 0; tid < nt; tid += kSsGroup) ss_reduce(sh, tid, nt);
        ss_row_ctrl(sh, nt, job, desc);
    }
}
inline void ss_accept_host(const SsAcceptArgs& a, const SsRun& run, SsRunOut* out, int nt, SsShared& sh) {
    if (!run.active) return;
    sh.phase = kSsTest;
    while (sh.phase >= 0) {
        for (int tid = 0; tid < nt; ++tid) ss_accept_work(sh, tid, nt, a, run);
        for (int tid = 0; tid < nt; tid += kSsGroup) ss_reduce(sh, tid, nt);
        ss_accept_ctrl(sh, nt, a, run, out);
    }
}
#endif

}  // namespace mx::spec
