#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ink4060 {

// Host-side draft policy helpers for the fused (2-4 way) speculative path. Pure functions, no CUDA.

// Prompt lookup: find the most recent earlier occurrence of the last n tokens of `hist` (n = 4, then 3)
// within the last `window` tokens and copy up to `max_out` tokens that followed it. Returns the count.
inline int ngram_propose(const std::vector<int32_t>& hist, int max_out, int32_t* out, int window = 32768) {
    const int L = static_cast<int>(hist.size());
    const int lo = std::max(0, L - window);
    for (int n = 4; n >= 3; --n) {
        if (L < n + 1) continue;
        const int32_t* key = hist.data() + (L - n);
        for (int i = L - n - 1; i >= lo; --i) {
            if (hist[static_cast<size_t>(i)] != key[0]) continue;
            if (!std::equal(key, key + n, hist.data() + i)) continue;
            int k = 0;
            while (k < max_out && i + n + k < L) {
                out[k] = hist[static_cast<size_t>(i + n + k)];
                ++k;
            }
            if (k > 0) return k;
        }
    }
    return 0;
}

// Fused-path draft length from the chain acceptance estimate p: keep draft position k while p^k is worth
// a verify row.
inline int multi_ns_for_p(float p) {
    if (p >= 0.62f) return 3;
    if (p >= 0.45f) return 2;
    return 1;
}

}  // namespace ink4060
