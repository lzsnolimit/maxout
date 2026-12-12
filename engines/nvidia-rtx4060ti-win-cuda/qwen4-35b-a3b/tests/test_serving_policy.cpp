// CPU-only unit test of tools/serving_policy.hpp (no GPU, no model files).
#include "../tools/serving_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace qwen4::serving;

namespace {

int g_fail = 0;

void check(bool ok, const char* what, int line) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, what);
        ++g_fail;
    }
}
#define CHECK(x) check((x), #x, __LINE__)

std::string show(const std::vector<CkptTarget>& t) {
    std::string s;
    for (const auto& x : t) {
        s += std::to_string(x.pos);
        s += (x.kind == CkptKind::kRoot) ? "R " : (x.kind == CkptKind::kMilestone) ? "M " : "T ";
    }
    return s;
}

void test_common_prefix() {
    CHECK(common_prefix_len({}, {}) == 0);
    CHECK(common_prefix_len({1, 2, 3}, {1, 2, 3}) == 3);
    CHECK(common_prefix_len({1, 2, 3}, {1, 2, 4, 5}) == 2);
    CHECK(common_prefix_len({1, 2}, {1, 2, 4, 5}) == 2);
    CHECK(common_prefix_len({9}, {1}) == 0);
}

void test_ckpt_old_rule() {
    // Cold chat prompt: first boundary at 32 or more, then the last boundary.
    CHECK(show(build_ckpt_targets({20, 4000, 4500, 9000}, 9004, 0, 0)) == "4000R 9000R ");
    // No boundary at 32 or more: the first one is used.
    CHECK(show(build_ckpt_targets({20}, 30, 0, 0)) == "20R ");
    // Warm turn: two checkpoints (first boundary after the cursor and the last one).
    CHECK(show(build_ckpt_targets({20, 4000, 4500, 9000, 9100, 9600}, 9604, 9000, 0)) == "9100R 9600R ");
    // Long cold prompt: 16K milestones between.
    CHECK(show(build_ckpt_targets({100, 10000, 20000, 30000, 40000, 50000}, 50004, 0, 0)) ==
          "100R 20000M 40000M 50000R ");
    // Nothing after the cursor.
    CHECK(build_ckpt_targets({100, 200}, 204, 200, 0).empty());
    // One boundary after the cursor: one checkpoint.
    CHECK(show(build_ckpt_targets({100, 200, 300}, 304, 200, 0)) == "300R ");
}

void test_ckpt_new_rule() {
    // Cold chat prompt: root + tail.
    CHECK(show(build_ckpt_targets({20, 4000, 4500, 9000}, 9004, 0, 1)) == "4000R 9000T ");
    // The root hint (end of the leading system messages) wins over the first boundary.
    CHECK(show(build_ckpt_targets({20, 4000, 4500, 9000}, 9004, 0, 1, 4500)) == "4500R 9000T ");
    // A hint below 32 tokens or outside the prompt is not used.
    CHECK(show(build_ckpt_targets({20, 4000, 9000}, 9004, 0, 1, 8)) == "4000R 9000T ");
    CHECK(show(build_ckpt_targets({20, 4000, 9000}, 9004, 0, 1, 9004)) == "4000R 9000T ");
    // Warm turn: only the tail.
    CHECK(show(build_ckpt_targets({20, 4000, 4500, 9000, 9100, 9600}, 9604, 9000, 1, 4500)) == "9600T ");
    // Cursor inside the root part (a shorter shared prefix was restored): the root is still made.
    CHECK(show(build_ckpt_targets({20, 4000, 4500, 9000}, 9004, 4000, 1, 4500)) == "4500R 9000T ");
    // Long cold prompt: root, milestones, tail.
    CHECK(show(build_ckpt_targets({100, 10000, 20000, 30000, 40000, 50000}, 50004, 0, 1)) ==
          "100R 20000M 40000M 50000T ");
    // Long warm remainder: milestones count from the cursor.
    CHECK(show(build_ckpt_targets({100, 10000, 20000, 30000, 40000, 50000}, 50004, 10000, 1)) ==
          "30000M 50000T ");
    // The prompt has one boundary and it is the root: one root checkpoint, no tail.
    CHECK(show(build_ckpt_targets({4000}, 4004, 0, 1)) == "4000R ");
    // Root only below 32 tokens: the tail alone.
    CHECK(show(build_ckpt_targets({20}, 30, 0, 1)) == "20T ");
    // Nothing after the cursor.
    CHECK(build_ckpt_targets({100, 200}, 204, 200, 1).empty());
}

void test_ckpt_raw_prompt() {
    CHECK(build_ckpt_targets({}, 100, 0, 1).empty());
    CHECK(show(build_ckpt_targets({}, 300, 0, 1)) == "299T ");
    CHECK(show(build_ckpt_targets({}, 40000, 0, 0)) == "16384M 32768M 39999T ");
    CHECK(show(build_ckpt_targets({}, 40000, 20000, 1)) == "32768M 39999T ");
    CHECK(build_ckpt_targets({}, 300, 299, 1).empty());
}

void test_prefill_pick() {
    CHECK(pick_prefill_slot({}, true, 0.0).slot_id == -1);
    CHECK(pick_prefill_slot({}, false, 0.0).slot_id == -1);
    const std::vector<PrefillCand> c = {{0, 60000, 10.0, 90.0}, {2, 400, 50.0, 50.0}, {3, 400, 40.0, 40.0}};
    // Old rule: the first slot.
    auto p0 = pick_prefill_slot(c, false, 100.0);
    CHECK(p0.slot_id == 0 && !p0.aged && !p0.reordered);
    // New rule: fewest remaining tokens; a tie goes to the earliest admission.
    auto p1 = pick_prefill_slot(c, true, 100.0);
    CHECK(p1.slot_id == 3 && !p1.aged && p1.reordered);
    // A slot that waited more than 5 s goes first (the longest wait).
    const std::vector<PrefillCand> d = {{0, 60000, 10.0, 90.0}, {1, 70000, 5.0, 20.0}, {2, 400, 50.0, 5500.0}};
    auto p2 = pick_prefill_slot(d, true, 5600.0);
    CHECK(p2.slot_id == 1 && p2.aged && p2.reordered);
    // The aged slot is also the shortest one: not counted as aged.
    const std::vector<PrefillCand> e = {{0, 100, 10.0, 90.0}, {1, 70000, 5.0, 5500.0}};
    auto p3 = pick_prefill_slot(e, true, 5600.0);
    // Below the limit no slot is aged.
    CHECK(!pick_prefill_slot(d, true, 1600.0).aged && pick_prefill_slot(d, true, 1600.0).slot_id == 2);
    CHECK(p3.slot_id == 0 && !p3.aged && !p3.reordered);
    // One candidate.
    auto p4 = pick_prefill_slot({{2, 5, 0.0, 0.0}}, true, 10.0);
    CHECK(p4.slot_id == 2 && !p4.reordered);
}

void test_choose_slots() {
    const std::vector<int32_t> h_a = {1, 2, 3, 4};          // conversation A, state after 4 tokens
    const std::vector<int32_t> h_b = {1, 2, 9, 9, 9};       // conversation B
    const std::vector<int32_t> empty;
    const std::vector<int32_t> p_a = {1, 2, 3, 4, 5, 6};    // next turn of A
    const std::vector<int32_t> p_c = {7, 7, 7};             // new conversation
    const std::vector<int32_t> p_a_fork = {1, 2, 3, 8, 8};  // diverges inside the state of A

    // No parked slot (old behaviour): requests take the idle slots in id order.
    {
        std::vector<SlotView> s = {{0, true, false, 0, &empty}, {1, false, false, 0, &empty}, {2, false, false, 0, &empty}};
        auto c = choose_slots(s, {{&p_c, 0}, {&p_a, 0}});
        CHECK(c[0].slot_id == 1 && !c[0].park_hit && c[1].slot_id == 2 && !c[1].park_hit);
        CHECK(c[0].cand_slot == -1 && c[0].cand_lcp == 0);
    }
    // The next turn takes its parked slot, also when it is later in the queue; the other request takes a free slot.
    {
        std::vector<SlotView> s = {{0, false, true, 5, &h_b}, {1, false, true, 6, &h_a}, {2, false, false, 0, &empty}};
        auto c = choose_slots(s, {{&p_c, 0}, {&p_a, 0}});
        CHECK(c[1].slot_id == 1 && c[1].park_hit && c[1].cand_lcp == 4 && c[1].cand_slot == 1);
        CHECK(c[0].slot_id == 2 && !c[0].park_hit);
    }
    // All idle slots are parked and none matches: the oldest park is dropped.
    {
        std::vector<SlotView> s = {{0, false, true, 9, &h_b}, {1, false, true, 6, &h_a}, {2, true, false, 0, &empty}};
        auto c = choose_slots(s, {{&p_c, 0}});
        CHECK(c[0].slot_id == 1 && !c[0].park_hit);
    }
    // A checkpoint longer than the parked state wins: no park hit (the request then restores the checkpoint).
    {
        std::vector<SlotView> s = {{0, false, true, 9, &h_a}, {1, false, false, 0, &empty}};
        auto c = choose_slots(s, {{&p_a, 5}});
        CHECK(c[0].slot_id == 1 && !c[0].park_hit && c[0].cand_lcp == 4);
        auto c2 = choose_slots(s, {{&p_a, 4}});
        CHECK(c2[0].slot_id == 0 && c2[0].park_hit);
    }
    // The prompt diverges inside the parked state: no hit (the state cannot go back).
    {
        std::vector<SlotView> s = {{0, false, true, 9, &h_a}, {1, false, false, 0, &empty}};
        auto c = choose_slots(s, {{&p_a_fork, 0}});
        CHECK(c[0].slot_id == 1 && !c[0].park_hit && c[0].cand_lcp == 3 && c[0].cand_slot == 0);
    }
    // The parked state is the whole prompt (nothing left to prefill): no hit, one token must be computed.
    {
        std::vector<SlotView> s = {{0, false, true, 9, &h_a}};
        auto c = choose_slots(s, {{&h_a, 0}});
        CHECK(c[0].slot_id == 0 && !c[0].park_hit);
    }
    // Two requests fit the same parked slot: the first one in the queue gets it.
    {
        std::vector<SlotView> s = {{0, false, true, 9, &h_a}, {1, false, false, 0, &empty}};
        auto c = choose_slots(s, {{&p_a, 0}, {&p_a, 0}});
        CHECK(c[0].slot_id == 0 && c[0].park_hit && c[1].slot_id == 1 && !c[1].park_hit);
    }
    // More requests than idle slots: the extra request gets no slot.
    {
        std::vector<SlotView> s = {{0, true, false, 0, &empty}, {1, false, false, 0, &empty}};
        auto c = choose_slots(s, {{&p_c, 0}, {&p_a, 0}});
        CHECK(c[0].slot_id == 1 && c[1].slot_id == -1);
    }
    // A parked slot without a history pointer is never a hit.
    {
        std::vector<SlotView> s = {{0, false, true, 3, nullptr}};
        auto c = choose_slots(s, {{&p_a, 0}});
        CHECK(c[0].slot_id == 0 && !c[0].park_hit);
    }
    // A longer parked history wins over a shorter one.
    {
        const std::vector<int32_t> h_short = {1, 2};
        std::vector<SlotView> s = {{0, false, true, 3, &h_short}, {1, false, true, 2, &h_a}};
        auto c = choose_slots(s, {{&p_a, 0}});
        CHECK(c[0].slot_id == 1 && c[0].park_hit);
    }
}

void test_fed_tokens() {
    std::vector<int32_t> fed;
    append_fed_tokens(fed, 5, nullptr, 0);            // plain step: only the input token
    CHECK(fed == std::vector<int32_t>({5}));
    const int32_t one[] = {6};
    append_fed_tokens(fed, 9, one, 1);                // one emitted token: it is the next input
    CHECK(fed == std::vector<int32_t>({5, 9}));
    const int32_t em[] = {10, 11, 12};
    append_fed_tokens(fed, 6, em, 3);                 // speculative round: 2 accepted drafts + 1 new token
    CHECK(fed == std::vector<int32_t>({5, 9, 6, 10, 11}));
}

}  // namespace

int main() {
    test_common_prefix();
    test_ckpt_old_rule();
    test_ckpt_new_rule();
    test_ckpt_raw_prompt();
    test_prefill_pick();
    test_choose_slots();
    test_fed_tokens();
    if (g_fail == 0) std::printf("[PASS] test_serving_policy\n");
    return g_fail == 0 ? 0 : 1;
}
