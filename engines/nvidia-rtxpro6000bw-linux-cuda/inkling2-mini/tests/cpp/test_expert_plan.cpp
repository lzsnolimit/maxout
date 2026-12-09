// Host tests of the expert row sort and the GEMM tiles (src/engine/expert_plan.hpp).
#include <set>
#include <vector>

#include "engine/expert_plan.hpp"
#include "mini_test.hpp"

using namespace mx;

static void check_case(int tokens, int topk, int experts, uint64_t seed, int max_expert) {
    std::vector<int32_t> ids(static_cast<size_t>(tokens) * topk);
    for (auto& x : ids) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        x = static_cast<int32_t>((seed >> 33) % static_cast<uint64_t>(max_expert));
    }
    ExpertRows r;
    sort_rows_by_expert(ids.data(), tokens, topk, experts, r);
    const int rows = tokens * topk;
    CHECK(static_cast<int>(r.offs.size()) == experts + 1 && r.offs[0] == 0 && r.offs.back() == rows);
    std::set<int32_t> seen;
    for (int e = 0; e < experts; ++e) {
        CHECK(r.offs[e + 1] >= r.offs[e]);
        for (int d = r.offs[e]; d < r.offs[e + 1]; ++d) {
            const int32_t flat = r.rowflat[d];
            CHECK(ids[flat] == e);                       // the row belongs to the expert of its range
            CHECK(r.rowtok[d] == flat / topk);           // the token of the row
            CHECK(r.src2dst[flat] == d);                 // inverse map
            if (d > r.offs[e]) CHECK(r.rowflat[d - 1] < flat);   // order of the flat index inside one expert
            seen.insert(flat);
        }
    }
    CHECK(static_cast<int>(seen.size()) == rows);        // each flat row one time

    std::vector<float> scale(static_cast<size_t>(experts));
    for (int e = 0; e < experts; ++e) scale[e] = 0.5f + static_cast<float>(e);
    std::vector<GemmTile> tiles;
    std::vector<int32_t> slot_expert;
    const int slots = make_tiles(r.offs, scale.data(), tiles, slot_expert);
    CHECK(slots == static_cast<int>(slot_expert.size()));
    int next_row = 0, last_slot = -1;
    for (const GemmTile& t : tiles) {
        CHECK(t.rows >= 1 && t.rows <= 16);
        CHECK(t.slot == last_slot || t.slot == last_slot + 1);
        last_slot = t.slot;
        const int e = slot_expert[t.slot];
        CHECK(t.row0 == next_row || t.row0 == r.offs[e]);                 // tiles follow each other with no gap
        CHECK(t.row0 >= r.offs[e] && t.row0 + t.rows <= r.offs[e + 1]);   // a tile holds rows of one expert only
        CHECK(t.scale == scale[e]);
        // Only the last tile of an expert can be short.
        if (t.rows < 16) CHECK(t.row0 + t.rows == r.offs[e + 1]);
        next_row = t.row0 + t.rows;
    }
    CHECK(next_row == rows);
    for (size_t s = 1; s < slot_expert.size(); ++s) CHECK(slot_expert[s] > slot_expert[s - 1]);
    for (int e = 0; e < experts; ++e) {
        const bool has_rows = r.offs[e + 1] > r.offs[e];
        bool listed = false;
        for (int32_t x : slot_expert) listed = listed || x == e;
        CHECK(has_rows == listed);
    }
    // Without a scale table the factor is 1.
    make_tiles(r.offs, nullptr, tiles, slot_expert);
    for (const GemmTile& t : tiles) CHECK(t.scale == 1.0f);
}

int main(int, char**) {
    check_case(1, 8, 128, 1, 128);       // decode: 8 rows
    check_case(256, 8, 128, 2, 128);     // prefill chunk
    check_case(64, 8, 128, 3, 5);        // few experts, many rows each (several tiles per expert)
    check_case(16, 8, 128, 4, 1);        // all rows on expert 0: 128 rows = 8 full tiles
    check_case(3, 2, 4, 5, 4);
    // A fixed small case.
    const int32_t ids[6] = {2, 0, 2, 1, 0, 2};
    ExpertRows r;
    sort_rows_by_expert(ids, 3, 2, 3, r);
    CHECK(r.offs == std::vector<int32_t>({0, 2, 3, 6}));
    CHECK(r.rowflat == std::vector<int32_t>({1, 4, 3, 0, 2, 5}));
    CHECK(r.rowtok == std::vector<int32_t>({0, 2, 1, 0, 1, 2}));
    CHECK(r.src2dst == std::vector<int32_t>({3, 0, 4, 2, 1, 5}));
    // Bad ids.
    const int32_t bad1[2] = {0, 3};
    const int32_t bad2[2] = {-1, 0};
    CHECK_THROWS(sort_rows_by_expert(bad1, 1, 2, 3, r));
    CHECK_THROWS(sort_rows_by_expert(bad2, 1, 2, 3, r));
    // No rows.
    sort_rows_by_expert(ids, 0, 2, 3, r);
    std::vector<GemmTile> tiles;
    std::vector<int32_t> slot_expert;
    CHECK(make_tiles(r.offs, nullptr, tiles, slot_expert) == 0 && tiles.empty());
    return test_result("test_expert_plan");
}
