// Host tests of the acceptance rules of speculative decoding (src/spec/accept.hpp).
// The Monte Carlo tests use a fixed seed, so their result is the same in each run.
#include <cmath>
#include <deque>
#include <limits>
#include <vector>

#include "mini_test.hpp"
#include "spec/accept.hpp"

using namespace mx::spec;

namespace {

// Random source that returns a given list of values.
struct Script final : RandomSource {
    std::deque<double> values;
    int calls = 0;
    explicit Script(std::initializer_list<double> v) : values(v) {}
    double uniform() override {
        ++calls;
        if (values.empty()) throw std::runtime_error("Script: no more values");
        const double u = values.front();
        values.pop_front();
        return u;
    }
};

bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

void test_random_source() {
    SplitMix64Source a(7), b(7), c(8);
    bool same = true, differ = false;
    double lo = 1.0, hi = 0.0, sum = 0.0;
    const int n = 200000;
    for (int i = 0; i < n; ++i) {
        const double x = a.uniform(), y = b.uniform(), z = c.uniform();
        same = same && x == y;
        differ = differ || x != z;
        lo = std::fmin(lo, x);
        hi = std::fmax(hi, x);
        sum += x;
    }
    CHECK(same);
    CHECK(differ);
    CHECK(lo > 0.0 && hi < 1.0);
    CHECK(near(sum / n, 0.5, 0.005));   // standard error 0.00065
}

void test_argmax() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float a[5] = {1.0f, 3.0f, 3.0f, -2.0f, 0.0f};
    CHECK(argmax_token(a, 5) == 1);   // the lowest index wins a tie
    const float b[4] = {nan, -5.0f, nan, -4.0f};
    CHECK(argmax_token(b, 4) == 3);   // NaN is never selected
    const float c[2] = {nan, nan};
    CHECK(argmax_token(c, 2) == 0);
    const float d[1] = {2.0f};
    CHECK(argmax_token(d, 1) == 0);
}

void test_greedy() {
    const int32_t target[8] = {10, 11, 12, 13, 14, 15, 16, 17};
    {
        const int32_t drafts[7] = {10, 11, 12, 13, 14, 15, 16};
        const AcceptResult r = accept_greedy(target, drafts, 7);   // all kept: the bonus is the argmax of row 7
        CHECK(r.accepted == 7 && r.next_token == 17 && r.bonus);
    }
    {
        const int32_t drafts[7] = {10, 11, 99, 13, 14, 15, 16};
        const AcceptResult r = accept_greedy(target, drafts, 7);   // draft 2 is wrong; later equal drafts do not count
        CHECK(r.accepted == 2 && r.next_token == 12 && !r.bonus);
    }
    {
        const int32_t drafts[7] = {99, 11, 12, 13, 14, 15, 16};
        const AcceptResult r = accept_greedy(target, drafts, 7);
        CHECK(r.accepted == 0 && r.next_token == 10 && !r.bonus);
    }
    {
        const AcceptResult r = accept_greedy(target, nullptr, 0);   // no drafts: a plain decode step
        CHECK(r.accepted == 0 && r.next_token == 10 && r.bonus);
    }
    {
        const int32_t drafts[3] = {10, 11, 12};
        const AcceptResult r = accept_greedy(target, drafts, 3);   // short block
        CHECK(r.accepted == 3 && r.next_token == 13 && r.bonus);
    }
    const int32_t drafts[8] = {};
    CHECK_THROWS(accept_greedy(target, drafts, 8));
    CHECK_THROWS(accept_greedy(target, drafts, -1));
}

void test_softmax() {
    const float l[3] = {0.0f, std::log(2.0f), std::log(5.0f)};
    const std::vector<double> p = softmax_row(l, 3, 1.0);
    CHECK(near(p[0], 0.125, 1e-7) && near(p[1], 0.25, 1e-7) && near(p[2], 0.625, 1e-7));
    const std::vector<double> p2 = softmax_row(l, 3, 0.5);   // temperature 0.5 squares the ratios: 1 : 4 : 25
    CHECK(near(p2[0], 1.0 / 30, 1e-6) && near(p2[1], 4.0 / 30, 1e-6) && near(p2[2], 25.0 / 30, 1e-6));
    const float big[2] = {1000.0f, 999.0f};   // no overflow
    const std::vector<double> p3 = softmax_row(big, 2, 1.0);
    CHECK(near(p3[0] + p3[1], 1.0, 1e-12) && near(p3[0] / p3[1], std::exp(1.0), 1e-9));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float masked[3] = {nan, 0.0f, -inf};   // NaN and -infinity get probability 0
    const std::vector<double> p4 = softmax_row(masked, 3, 1.0);
    CHECK(p4[0] == 0.0 && p4[1] == 1.0 && p4[2] == 0.0);
    CHECK_THROWS(softmax_row(l, 0, 1.0));
    CHECK_THROWS(softmax_row(l, 3, 0.0));
    CHECK_THROWS(softmax_row(l, 3, -1.0));
    const float none[2] = {nan, -inf};
    CHECK_THROWS(softmax_row(none, 2, 1.0));
}

void test_sample_index() {
    const double w[4] = {0.125, 0.0, 0.5, 0.375};   // exact binary values
    CHECK(sample_index(w, 4, 0.05) == 0);
    CHECK(sample_index(w, 4, 0.125) == 2);   // u * total = 0.125 is not below the first sum
    CHECK(sample_index(w, 4, 0.62) == 2);
    CHECK(sample_index(w, 4, 0.63) == 3);
    CHECK(sample_index(w, 4, 0.999999) == 3);
    const double w2[3] = {2.0, 6.0, 2.0};    // weights that are not normalised
    CHECK(sample_index(w2, 3, 0.19) == 0 && sample_index(w2, 3, 0.21) == 1 && sample_index(w2, 3, 0.81) == 2);
    const double zero[3] = {0.0, 0.0, 0.0};
    CHECK(sample_index(zero, 3, 0.5) == -1);
    const double tail[3] = {0.5, 0.5, 0.0};  // a zero weight is never selected
    CHECK(sample_index(tail, 3, 0.9999999999999999) == 1);
    // Rounding of the running sum: u * total is not below the last sum, the last index with weight is returned.
    const double tiny[3] = {1.0, 1e-30, 0.0};
    CHECK(sample_index(tiny, 3, 1.0) == 1);
}

void test_sample_residual() {
    const double p[3] = {0.5, 0.3, 0.2};
    const double q[3] = {0.2, 0.7, 0.1};
    // residual: 0.3, 0, 0.1 -> 0.75, 0, 0.25
    CHECK(sample_residual(p, q, 3, 0.7) == 0);
    CHECK(sample_residual(p, q, 3, 0.8) == 2);
    CHECK(sample_residual(p, p, 3, 0.6) == 1);   // no residual mass: the sample comes from p
}

void test_sampling_rule() {
    const double p0[3] = {0.5, 0.3, 0.2}, p1[3] = {0.1, 0.1, 0.8}, p2[3] = {0.2, 0.2, 0.6};
    const double q0[3] = {0.2, 0.7, 0.1}, q1[3] = {0.3, 0.3, 0.4};
    const std::vector<const double*> P = {p0, p1, p2}, Q = {q0, q1};
    {
        // Draft 0 = token 1: p / q = 3 / 7. u = 0.4 keeps it. Draft 1 = token 2: p >= q, always kept. Bonus from p2.
        const int32_t d[2] = {1, 2};
        Script rng{0.4, 0.99, 0.5};
        const AcceptResult r = accept_sampling(P, Q, d, 3, rng);
        CHECK(r.accepted == 2 && r.bonus && r.next_token == 2 && rng.calls == 3);
    }
    {
        // u = 0.45 > 3 / 7: draft 0 is not kept; the replacement comes from the residual (0.75, 0, 0.25).
        const int32_t d[2] = {1, 2};
        Script rng{0.45, 0.8};
        const AcceptResult r = accept_sampling(P, Q, d, 3, rng);
        CHECK(r.accepted == 0 && !r.bonus && r.next_token == 2 && rng.calls == 2);
    }
    {
        // Draft 0 kept, draft 1 = token 0: p / q = 1 / 3; u = 0.5 rejects. Residual of row 1: (0, 0, 0.4) -> token 2.
        const int32_t d[2] = {0, 0};
        Script rng{0.9, 0.5, 0.1};
        const AcceptResult r = accept_sampling(P, Q, d, 3, rng);
        CHECK(r.accepted == 1 && !r.bonus && r.next_token == 2 && rng.calls == 3);
    }
    {
        // The test is strict: u * q == p is a rejection. p = 0.25, q = 0.5, u = 0.5.
        const double pe[2] = {0.25, 0.75}, qe[2] = {0.5, 0.5}, pn[2] = {1.0, 0.0};
        const int32_t d[1] = {0};
        Script rng{0.5, 0.5};
        const AcceptResult r = accept_sampling({pe, pn}, {qe}, d, 2, rng);
        CHECK(r.accepted == 0 && r.next_token == 1);
    }
    {
        // A draft id outside the vocabulary is not kept; the replacement comes from the target row.
        const int32_t d[2] = {-1, 2};
        Script rng{0.6};
        const AcceptResult r = accept_sampling(P, Q, d, 3, rng);
        CHECK(r.accepted == 0 && !r.bonus && r.next_token == 1 && rng.calls == 1);
        const int32_t d2[2] = {3, 2};
        Script rng2{0.9};
        CHECK(accept_sampling(P, Q, d2, 3, rng2).next_token == 2);
    }
    {
        // One-hot draft distribution (greedy draft, sampled target): keep with probability p(x); the residual is
        // p without the draft token.
        const double onehot[3] = {0.0, 1.0, 0.0};
        const int32_t d[1] = {1};
        Script keep{0.29, 0.5};
        CHECK(accept_sampling({p0, p1}, {onehot}, d, 3, keep).accepted == 1);
        Script drop{0.31, 0.99};
        const AcceptResult r = accept_sampling({p0, p1}, {onehot}, d, 3, drop);
        CHECK(r.accepted == 0 && r.next_token == 2);
    }
    {
        // No drafts: one sample from the target row.
        Script rng{0.6};
        const AcceptResult r = accept_sampling({p0}, {}, nullptr, 3, rng);
        CHECK(r.accepted == 0 && r.bonus && r.next_token == 1);
    }
    SplitMix64Source rng(1);
    const int32_t d[2] = {0, 0};
    CHECK_THROWS(accept_sampling({p0, p1}, {q0, q1}, d, 3, rng));          // one target row is missing
    CHECK_THROWS(accept_sampling(P, Q, d, 0, rng));
    const std::vector<const double*> P9(9, p0), Q8(8, q0);
    const int32_t d8[8] = {};
    CHECK_THROWS(accept_sampling(P9, Q8, d8, 3, rng));                     // more than 7 drafts
}

// Monte Carlo, one position. Claim: the first token of a round has the target distribution p, for any draft
// distribution q. Bound: 400,000 trials; the standard error of a frequency is at most sqrt(0.25 / 400,000)
// = 0.00079; the test bound is 0.004 (more than 5 standard errors).
void test_monte_carlo_one_position() {
    const int V = 6, N = 400000;
    const double p[V] = {0.05, 0.30, 0.10, 0.25, 0.20, 0.10};
    const double q[V] = {0.30, 0.05, 0.25, 0.10, 0.10, 0.20};
    const double p_next[V] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const double bound = 0.004;
    SplitMix64Source rng(20261209);
    std::vector<int> count(V, 0), draft_count(V, 0);
    int kept = 0;
    for (int i = 0; i < N; ++i) {
        const int32_t x = sample_index(q, V, rng.uniform());
        ++draft_count[static_cast<size_t>(x)];
        const AcceptResult r = accept_sampling({p, p_next}, {q}, &x, V, rng);
        kept += r.accepted;
        ++count[static_cast<size_t>(r.accepted == 1 ? x : r.next_token)];
    }
    double worst = 0.0, worst_draft = 0.0, min_pq = 0.0;
    for (int v = 0; v < V; ++v) {
        worst = std::fmax(worst, std::fabs(static_cast<double>(count[static_cast<size_t>(v)]) / N - p[v]));
        worst_draft = std::fmax(worst_draft, std::fabs(static_cast<double>(draft_count[static_cast<size_t>(v)]) / N - p[v]));
        min_pq += std::fmin(p[v], q[v]);
    }
    std::printf("monte carlo, one position: max |frequency - p| = %.5f (bound %.3f); drafts alone: %.5f\n", worst, bound, worst_draft);
    CHECK(worst < bound);
    CHECK(worst_draft > 10 * bound);   // control: the draft tokens alone do not have the target distribution
    CHECK(near(static_cast<double>(kept) / N, min_pq, bound));   // acceptance rate = sum of min(p, q) = 0.5
}

// Monte Carlo, sequences. A Markov target p(. | previous token) and a Markov draft q(. | previous token), rounds
// with 3 drafts. Claim: the first 4 generated tokens have the joint target distribution (256 sequences).
// Bound: 400,000 sequences, 0.004 on each sequence frequency (largest sequence probability 0.024: standard error
// below 0.00025).
void test_monte_carlo_sequences() {
    const int V = 4, LEN = 4, N = 400000, DRAFTS = 3;
    const double P[V][V] = {{0.10, 0.20, 0.30, 0.40}, {0.40, 0.10, 0.25, 0.25}, {0.05, 0.50, 0.15, 0.30}, {0.30, 0.30, 0.30, 0.10}};
    const double Q[V][V] = {{0.25, 0.25, 0.25, 0.25}, {0.10, 0.40, 0.40, 0.10}, {0.30, 0.20, 0.10, 0.40}, {0.05, 0.15, 0.60, 0.20}};
    const double bound = 0.004;
    SplitMix64Source rng(99);
    std::vector<int> count(256, 0);
    uint64_t rounds = 0, kept_total = 0;
    for (int i = 0; i < N; ++i) {
        int32_t anchor = 0;
        int code = 0, len = 0;
        while (len < LEN) {
            int32_t d[DRAFTS];
            std::vector<const double*> p_rows = {P[anchor]}, q_rows;
            int32_t prev = anchor;
            for (int k = 0; k < DRAFTS; ++k) {
                q_rows.push_back(Q[prev]);
                d[k] = sample_index(Q[prev], V, rng.uniform());
                prev = d[k];
                p_rows.push_back(P[prev]);
            }
            const AcceptResult r = accept_sampling(p_rows, q_rows, d, V, rng);
            ++rounds;
            kept_total += static_cast<uint64_t>(r.accepted);
            for (int k = 0; k <= r.accepted && len < LEN; ++k) {
                anchor = k < r.accepted ? d[k] : r.next_token;
                code = code * V + anchor;
                ++len;
            }
        }
        ++count[static_cast<size_t>(code)];
    }
    double worst = 0.0, largest = 0.0;
    for (int code = 0; code < 256; ++code) {
        const int t[LEN] = {code / 64, (code / 16) % 4, (code / 4) % 4, code % 4};
        double pr = P[0][t[0]];
        for (int k = 1; k < LEN; ++k) pr *= P[t[k - 1]][t[k]];
        largest = std::fmax(largest, pr);
        worst = std::fmax(worst, std::fabs(static_cast<double>(count[static_cast<size_t>(code)]) / N - pr));
    }
    std::printf("monte carlo, sequences: max |frequency - p| = %.5f (bound %.3f); largest p = %.4f; kept drafts per round = %.3f\n",
                worst, bound, largest, static_cast<double>(kept_total) / static_cast<double>(rounds));
    CHECK(worst < bound);
    CHECK(kept_total > 0 && kept_total < rounds * DRAFTS);   // both results of the test occur
}

}  // namespace

int main(int, char**) {
    test_random_source();
    test_argmax();
    test_greedy();
    test_softmax();
    test_sample_index();
    test_sample_residual();
    test_sampling_rule();
    test_monte_carlo_one_position();
    test_monte_carlo_sequences();
    return test_result("spec_accept");
}
