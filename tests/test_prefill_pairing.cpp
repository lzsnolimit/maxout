// CPU tests of the INK4060_MOE_PF_BATCH pairing rules (src/server/prefill_pairing.hpp).
#include "server/prefill_pairing.hpp"

#include <cstdio>
#include <vector>

using namespace ink4060;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            return 1;                                                              \
        }                                                                          \
    } while (0)

namespace {
PrefillPeek chunk(int rows, size_t dblocks = 0) {
    PrefillPeek p{};
    p.prefilling = true;
    p.plain = true;
    p.rows = rows;
    p.dspark_blocks = dblocks;
    return p;
}
PrefillPeek decoder(bool fused) {
    PrefillPeek p{};
    p.fused = fused;
    return p;
}
// The (i, k) pairs and the single jobs of one pass, as the scheduler loop walks them.
struct Walk {
    std::vector<std::pair<size_t, size_t>> pairs;
    std::vector<size_t> singles;
};
Walk walk(const std::vector<PrefillPeek>& jobs, int max_chunk, bool enabled, size_t dfree) {
    Walk w;
    for (size_t i = 0; i < jobs.size();) {
        if (jobs[i].fused) {
            ++i;
            continue;
        }
        const size_t k = prefill_pair_partner(jobs, i, max_chunk, enabled, dfree);
        if (k != kNoPrefillPartner) {
            w.pairs.push_back({i, k});
            i = prefill_pair_next_index(k, 0);
        } else {
            w.singles.push_back(i);
            ++i;
        }
    }
    return w;
}
}  // namespace

int main() {
    const int MC = 1024;
    // one chunk alone
    CHECK(prefill_chunk_pairable(chunk(1024), MC));
    CHECK(prefill_chunk_pairable(chunk(13), MC));
    CHECK(!prefill_chunk_pairable(chunk(12), MC));      // 1..12 rows use other MoE kernels in the single call
    CHECK(!prefill_chunk_pairable(chunk(1025), MC));
    {
        PrefillPeek p = chunk(64);
        p.is_final = true;
        CHECK(!prefill_chunk_pairable(p, MC));          // logits and first token
        p = chunk(64);
        p.plain = false;
        CHECK(!prefill_chunk_pairable(p, MC));          // cancel, images, restart
        p = chunk(64);
        p.fused = true;
        CHECK(!prefill_chunk_pairable(p, MC));
        p = chunk(64);
        p.prefilling = false;
        CHECK(!prefill_chunk_pairable(p, MC));
    }
    // 2 streams
    {
        const std::vector<PrefillPeek> j = {chunk(1024), chunk(1024)};
        CHECK(prefill_pair_partner(j, 0, MC, true, 0) == 1);
        CHECK(prefill_pair_partner(j, 1, MC, true, 0) == kNoPrefillPartner);   // no job after it
        CHECK(prefill_pair_partner(j, 2, MC, true, 0) == kNoPrefillPartner);   // index out of range
        CHECK(prefill_pair_partner(j, 0, MC, false, 0) == kNoPrefillPartner);  // switch off or quantum 8
        const Walk w = walk(j, MC, true, 0);
        CHECK(w.pairs.size() == 1 && w.singles.empty());
        const Walk off = walk(j, MC, false, 0);
        CHECK(off.pairs.empty() && off.singles.size() == 2);
    }
    // 3 streams: one pair, the third alone. 4 streams: two pairs.
    {
        const Walk w3 = walk({chunk(1024), chunk(1024), chunk(1024)}, MC, true, 0);
        CHECK(w3.pairs.size() == 1 && w3.pairs[0].first == 0 && w3.pairs[0].second == 1);
        CHECK(w3.singles.size() == 1 && w3.singles[0] == 2);
        const Walk w4 = walk({chunk(1024), chunk(1024), chunk(1024), chunk(280)}, MC, true, 0);
        CHECK(w4.pairs.size() == 2 && w4.pairs[1].first == 2 && w4.pairs[1].second == 3 && w4.singles.empty());
    }
    // a tail chunk (1..12 rows) or a final chunk runs alone and does not stop a later pair
    {
        PrefillPeek fin = chunk(5);
        fin.is_final = true;
        const Walk w = walk({chunk(1024), fin, chunk(1024), chunk(1024)}, MC, true, 0);
        CHECK(w.pairs.size() == 1 && w.pairs[0].first == 2 && w.pairs[0].second == 3);
        CHECK(w.singles.size() == 2 && w.singles[0] == 0 && w.singles[1] == 1);
        const Walk w2 = walk({chunk(7), chunk(1024), chunk(1024)}, MC, true, 0);
        CHECK(w2.pairs.size() == 1 && w2.pairs[0].first == 1 && w2.singles.size() == 1 && w2.singles[0] == 0);
    }
    // a stream that decodes: in the fused round (no action in the pass) it is passed over; with a single decode
    // step in the pass it is between the two jobs in the action order, so they do not pair
    {
        const std::vector<PrefillPeek> fused_between = {chunk(1024), decoder(true), decoder(true), chunk(1024)};
        CHECK(prefill_pair_partner(fused_between, 0, MC, true, 0) == 3);
        const Walk w = walk(fused_between, MC, true, 0);
        CHECK(w.pairs.size() == 1 && w.singles.empty());
        const std::vector<PrefillPeek> single_between = {chunk(1024), decoder(false), chunk(1024)};
        CHECK(prefill_pair_partner(single_between, 0, MC, true, 0) == kNoPrefillPartner);
        const std::vector<PrefillPeek> fused_first = {decoder(true), chunk(1024), chunk(1024)};
        CHECK(prefill_pair_partner(fused_first, 0, MC, true, 0) == kNoPrefillPartner);
        CHECK(prefill_pair_partner(fused_first, 1, MC, true, 0) == 2);
        const std::vector<PrefillPeek> only_fused_after = {chunk(1024), decoder(true)};
        CHECK(prefill_pair_partner(only_fused_after, 0, MC, true, 0) == kNoPrefillPartner);
    }
    // drafter blocks for the two tap ingests together
    {
        const std::vector<PrefillPeek> j = {chunk(1024, 65), chunk(1024, 65)};
        CHECK(prefill_pair_partner(j, 0, MC, true, 130) == 1);
        CHECK(prefill_pair_partner(j, 0, MC, true, 129) == kNoPrefillPartner);
        const std::vector<PrefillPeek> one = {chunk(1024, 65), chunk(1024, 0)};
        CHECK(prefill_pair_partner(one, 0, MC, true, 65) == 1);
    }
    // index after a pair when 0, 1 or 2 of its jobs left the active list
    CHECK(prefill_pair_next_index(1, 0) == 2);
    CHECK(prefill_pair_next_index(1, 1) == 1);
    CHECK(prefill_pair_next_index(1, 2) == 0);
    CHECK(prefill_pair_next_index(3, 1) == 3);
    std::printf("[PASS] prefill pairing rules\n");
    return 0;
}
