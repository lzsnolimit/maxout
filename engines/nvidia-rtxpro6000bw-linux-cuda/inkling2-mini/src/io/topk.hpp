// Top-k and log-sum-exp of one logit row on the host.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace mx {

// Indices of the k largest values in descending value; equal values are in ascending index.
inline std::vector<int32_t> topk_indices(const float* v, int n, int k) {
    k = std::min(k, n);
    std::vector<int32_t> idx(static_cast<size_t>(n));
    std::iota(idx.begin(), idx.end(), 0);
    auto before = [v](int32_t a, int32_t b) { return v[a] > v[b] || (v[a] == v[b] && a < b); };
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), before);
    idx.resize(static_cast<size_t>(k));
    return idx;
}

// log(sum(exp(v))) in double precision.
inline double log_sum_exp(const float* v, int n) {
    double m = v[0];
    for (int i = 1; i < n; ++i) m = std::max(m, static_cast<double>(v[i]));
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += std::exp(static_cast<double>(v[i]) - m);
    return m + std::log(s);
}

}  // namespace mx
