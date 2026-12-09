// Lossless acceptance rules of speculative decoding. Host logic only (no device code).
// Rules and their sources: docs/DRAFT_MODEL.md, section 5.
//
// One stream, one verify round:
//   rows of the target:  row 0 = the anchor (the last accepted token), rows 1..n = the n draft tokens (n <= 7);
//   target row i gives the distribution p_i of the token after row i, so p_i is the judge of draft i + 1;
//   draft distribution q_i (i = 0..n - 1) is the distribution that draft token x_i was sampled from.
// Result: `accepted` = k (0..n) draft tokens are kept, and one more token `next_token` follows them:
//   k < n:  the replacement of the first rejected draft (greedy: the target argmax; sampling: the residual sample);
//   k == n: the bonus token from the last target row.
// So a round always gives k + 1 new tokens, and the target rows 0..k are valid.
#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace mx::spec {

inline constexpr int kBlock = 8;                 // block size of the draft model: 1 anchor + 7 masks
inline constexpr int kMaxDrafts = kBlock - 1;    // draft tokens of one block forward

// Injected source of random numbers. uniform() returns a value in the open interval (0, 1).
struct RandomSource {
    virtual ~RandomSource() = default;
    virtual double uniform() = 0;
};

// Deterministic source for tests and tools: SplitMix64, 53 random bits per value, never 0 and never 1.
class SplitMix64Source final : public RandomSource {
public:
    explicit SplitMix64Source(uint64_t seed) : s_(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() override { return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }

private:
    uint64_t s_;
};

struct AcceptResult {
    int accepted = 0;          // number of draft tokens kept (0..n)
    int32_t next_token = -1;   // the token after the kept drafts
    bool bonus = false;        // true: all drafts were kept and next_token comes from the last target row
};

// Index of the largest value; the lowest index wins a tie; NaN is never selected (an all-NaN row gives 0).
inline int32_t argmax_token(const float* v, int n) {
    int32_t best = 0;
    bool have = false;
    for (int i = 0; i < n; ++i) {
        if (v[i] != v[i]) continue;
        if (!have || v[i] > v[best]) {
            best = i;
            have = true;
        }
    }
    return best;
}

// Greedy rule: draft i is kept if and only if it is equal to the argmax of target row i, and all drafts before
// it were kept. target_argmax has n_drafts + 1 entries (one per target row).
inline AcceptResult accept_greedy(const int32_t* target_argmax, const int32_t* drafts, int n_drafts) {
    if (n_drafts < 0 || n_drafts > kMaxDrafts) throw std::invalid_argument("accept_greedy: draft count out of range");
    AcceptResult r;
    while (r.accepted < n_drafts && drafts[r.accepted] == target_argmax[r.accepted]) ++r.accepted;
    r.next_token = target_argmax[r.accepted];
    r.bonus = r.accepted == n_drafts;
    return r;
}

// Probabilities of one logit row at a temperature > 0, in double precision: softmax(logits / temperature).
inline std::vector<double> softmax_row(const float* logits, int n, double temperature) {
    if (n < 1) throw std::invalid_argument("softmax_row: empty row");
    if (!(temperature > 0.0)) throw std::invalid_argument("softmax_row: temperature must be above 0");
    double m = -INFINITY;
    for (int i = 0; i < n; ++i)
        if (logits[i] == logits[i] && static_cast<double>(logits[i]) > m) m = logits[i];
    if (!(m > -INFINITY)) throw std::invalid_argument("softmax_row: no finite logit");
    std::vector<double> p(static_cast<size_t>(n));
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double x = logits[i] == logits[i] ? std::exp((static_cast<double>(logits[i]) - m) / temperature) : 0.0;
        p[static_cast<size_t>(i)] = x;
        sum += x;
    }
    for (double& x : p) x /= sum;
    return p;
}

// Sample of an index from non-negative weights (not necessarily normalised) with one uniform value u in (0, 1):
// the lowest index i with u * total < w_0 + ... + w_i (sums in ascending index). Returns -1 if the total is not
// above 0.
inline int32_t sample_index(const double* w, int n, double u) {
    double total = 0.0;
    for (int i = 0; i < n; ++i) total += w[i];
    if (!(total > 0.0)) return -1;
    const double target = u * total;
    double acc = 0.0;
    int32_t last = -1;
    for (int i = 0; i < n; ++i) {
        if (!(w[i] > 0.0)) continue;
        acc += w[i];
        last = i;
        if (target < acc) return i;
    }
    return last;   // rounding of the running sum: the last index with a weight above 0
}

// Sample from the residual distribution max(p - q, 0) / sum(max(p - q, 0)). If the residual has no mass
// (possible only through rounding), the sample comes from p.
inline int32_t sample_residual(const double* p, const double* q, int vocab, double u) {
    std::vector<double> r(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) r[static_cast<size_t>(i)] = p[i] > q[i] ? p[i] - q[i] : 0.0;
    const int32_t t = sample_index(r.data(), vocab, u);
    return t >= 0 ? t : sample_index(p, vocab, u);
}

// Sampling rule (exact rejection sampling). p_rows: n + 1 target distributions; q_rows: n draft distributions;
// each row has `vocab` probabilities. drafts[i] was sampled from q_rows[i].
// For i = 0..n - 1: one uniform value u; draft i is kept if u * q_i(x_i) < p_i(x_i). At the first draft that is
// not kept, one more uniform value selects the replacement from the residual of p_i and q_i, and the round ends.
// If all drafts are kept, one uniform value selects the bonus token from p_n.
// A draft id outside 0..vocab - 1 is not kept and its replacement comes from p_i.
// The number and the order of the uniform values depend only on the result, so a fixed source gives a fixed output.
inline AcceptResult accept_sampling(const std::vector<const double*>& p_rows, const std::vector<const double*>& q_rows,
                                    const int32_t* drafts, int vocab, RandomSource& rng) {
    const int n = static_cast<int>(q_rows.size());
    if (n > kMaxDrafts) throw std::invalid_argument("accept_sampling: draft count out of range");
    if (p_rows.size() != q_rows.size() + 1) throw std::invalid_argument("accept_sampling: need one target row more than draft rows");
    if (vocab < 1) throw std::invalid_argument("accept_sampling: empty vocabulary");
    AcceptResult r;
    for (int i = 0; i < n; ++i) {
        const int32_t x = drafts[i];
        const double* p = p_rows[static_cast<size_t>(i)];
        const double* q = q_rows[static_cast<size_t>(i)];
        if (x < 0 || x >= vocab) {
            r.next_token = sample_index(p, vocab, rng.uniform());
            return r;
        }
        const double u = rng.uniform();
        if (u * q[x] < p[x]) {
            ++r.accepted;
            continue;
        }
        r.next_token = sample_residual(p, q, vocab, rng.uniform());
        return r;
    }
    r.next_token = sample_index(p_rows[static_cast<size_t>(n)], vocab, rng.uniform());
    r.bonus = true;
    return r;
}

}  // namespace mx::spec
