// Serving policy of the Qwen4 HTTP server: pure decisions of the scheduler, with no GPU and no socket code, so
// that tests/test_serving_policy.cpp can run them on any host.
//   - where a request makes prefix checkpoints,
//   - which prefilling slot gets the next prefill chunk,
//   - which slot a new request takes (a parked slot that holds the state of its conversation, or another one).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4::serving {

// Root: system + tools prefix that many conversations share. Milestone: each 16K tokens of a long cold prompt.
// Tail: the last turn boundary of a prompt, right before the assistant header; the next turn starts from it.
enum class CkptKind : uint8_t { kRoot = 0, kMilestone = 1, kTail = 2 };

struct CkptTarget {
    int pos = 0;
    CkptKind kind = CkptKind::kRoot;
};

inline constexpr int kMilestoneStride = 16384;
inline constexpr int kMinRootTokens = 32;

inline size_t common_prefix_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// Checkpoint positions of one request, in rising order, all in (cursor, total_p).
//   turn_boundaries: end position of each message of a chat prompt (rising); empty for a raw completion prompt.
//   policy 0 (old rule): the first boundary after the cursor (the first one at 32 tokens or more, if there is one),
//     16K milestones, the last boundary. A warm turn makes two checkpoints.
//   policy 1: the root (first boundary of the whole prompt at 32 tokens or more) only when the cursor is before
//     it, 16K milestones, the tail. A warm turn makes one checkpoint.
//     root_hint > 0 names the root (the end of the leading system messages); else the first boundary at 32
//     tokens or more is the root.
inline std::vector<CkptTarget> build_ckpt_targets(
    const std::vector<int>& turn_boundaries, int total_p, int cursor, int policy, int root_hint = -1
) {
    std::vector<CkptTarget> out;
    if (turn_boundaries.empty()) {
        // Raw completion prompt: every 16K tokens and the position before the last token.
        if (total_p >= 256 && total_p - 1 > cursor) {
            int m = ((cursor / kMilestoneStride) + 1) * kMilestoneStride;
            while (m < total_p - 1) {
                out.push_back({m, CkptKind::kMilestone});
                m += kMilestoneStride;
            }
            out.push_back({total_p - 1, CkptKind::kTail});
        }
        return out;
    }

    std::vector<int> eligible;
    for (int b : turn_boundaries) {
        if (b > cursor && b < total_p) eligible.push_back(b);
    }
    if (eligible.empty()) return out;

    if (policy == 0) {
        int first_b = eligible.front();
        for (int b : eligible) {
            if (b >= kMinRootTokens) { first_b = b; break; }
        }
        out.push_back({first_b, CkptKind::kRoot});
        int last_kept = first_b;
        for (size_t i = 0; i + 1 < eligible.size(); ++i) {
            if (eligible[i] >= last_kept + kMilestoneStride) {
                out.push_back({eligible[i], CkptKind::kMilestone});
                last_kept = eligible[i];
            }
        }
        if (eligible.back() > last_kept) out.push_back({eligible.back(), CkptKind::kRoot});
        return out;
    }

    int root_b = -1;
    if (root_hint >= kMinRootTokens && root_hint < total_p) {
        root_b = root_hint;
    } else {
        for (int b : turn_boundaries) {
            if (b >= kMinRootTokens && b < total_p) { root_b = b; break; }
        }
    }
    const int tail_b = eligible.back();
    int last_kept = cursor;
    if (root_b > cursor) {
        out.push_back({root_b, CkptKind::kRoot});
        last_kept = root_b;
    }
    for (int b : eligible) {
        if (b <= last_kept || b == tail_b) continue;
        if (b >= last_kept + kMilestoneStride) {
            out.push_back({b, CkptKind::kMilestone});
            last_kept = b;
        }
    }
    if (out.empty() || tail_b > out.back().pos) out.push_back({tail_b, CkptKind::kTail});
    return out;
}

// One slot that is in the prefill phase. Candidates are given in slot-id order.
struct PrefillCand {
    int slot_id = 0;
    int remaining = 0;          // prompt tokens still to prefill
    double start_ms = 0.0;      // admission time
    double last_chunk_ms = 0.0; // time of its last prefill chunk (admission time before the first one)
};

struct PrefillPick {
    int slot_id = -1;    // -1: no candidate
    bool aged = false;   // picked because it got no chunk for age_limit_ms
    bool reordered = false;  // not the first candidate (the old rule would pick another slot)
};

// srpt == false (old rule): the first candidate. srpt == true: the candidate with the fewest remaining tokens
// (ties: the earliest admission), so a short warm turn does not wait behind a long cold prompt. A candidate that
// got no chunk for more than age_limit_ms goes first (the one that waited longest), so a long prompt cannot starve.
inline PrefillPick pick_prefill_slot(
    const std::vector<PrefillCand>& cands, bool srpt, double now_ms, double age_limit_ms = 1000.0
) {
    PrefillPick pick;
    if (cands.empty()) return pick;
    if (!srpt) {
        pick.slot_id = cands.front().slot_id;
        return pick;
    }
    const PrefillCand* best = &cands.front();
    const PrefillCand* aged = nullptr;
    for (const auto& c : cands) {
        if (c.remaining < best->remaining || (c.remaining == best->remaining && c.start_ms < best->start_ms)) {
            best = &c;
        }
        const double waited = now_ms - c.last_chunk_ms;
        if (waited > age_limit_ms && (!aged || waited > now_ms - aged->last_chunk_ms)) aged = &c;
    }
    if (aged && aged != best) {
        best = aged;
        pick.aged = true;
    }
    pick.slot_id = best->slot_id;
    pick.reordered = (best->slot_id != cands.front().slot_id);
    return pick;
}

// One slot at admission time.
struct SlotView {
    int slot_id = 0;
    bool busy = false;
    bool parked = false;                        // holds the model state of an ended request
    uint64_t park_tick = 0;                     // LRU clock value of the park
    const std::vector<int32_t>* hist = nullptr; // tokens in the parked state
};

// One request at admission time.
struct ReqView {
    const std::vector<int32_t>* prompt = nullptr;
    size_t ckpt_len = 0;   // longest prefix that the checkpoint cache can restore for this prompt
};

struct SlotChoice {
    int slot_id = -1;        // -1: no idle slot is left
    bool park_hit = false;   // the slot holds a state that is an exact prefix of the prompt: continue from it
    size_t cand_lcp = 0;     // diagnosis: longest common prefix of the prompt with a parked slot
    int cand_slot = -1;      //   that slot
};

// Slot choice for the requests of one admission step (requests in queue order).
//   Pass 1: a request takes the parked slot whose whole history is a strict prefix of its prompt (the longest
//           one), when that history is not shorter than the best checkpoint.
//   Pass 2: each other request takes the first idle slot that is not parked; when there is none, the parked
//           slot with the oldest park (its state is dropped).
inline std::vector<SlotChoice> choose_slots(const std::vector<SlotView>& slots, const std::vector<ReqView>& reqs) {
    std::vector<SlotChoice> out(reqs.size());
    std::vector<char> reserved(slots.size(), 0);
    for (size_t r = 0; r < reqs.size(); ++r) {
        const auto& prompt = *reqs[r].prompt;
        size_t best_len = 0;
        int best_idx = -1;
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto& sv = slots[i];
            if (sv.busy || !sv.parked || reserved[i] || sv.hist == nullptr) continue;
            const size_t lcp = common_prefix_len(*sv.hist, prompt);
            if (lcp > out[r].cand_lcp) {
                out[r].cand_lcp = lcp;
                out[r].cand_slot = sv.slot_id;
            }
            if (lcp == sv.hist->size() && lcp < prompt.size() && lcp > best_len) {
                best_len = lcp;
                best_idx = static_cast<int>(i);
            }
        }
        if (best_idx >= 0 && best_len >= reqs[r].ckpt_len) {
            out[r].slot_id = slots[static_cast<size_t>(best_idx)].slot_id;
            out[r].park_hit = true;
            reserved[static_cast<size_t>(best_idx)] = 1;
        }
    }
    for (size_t r = 0; r < reqs.size(); ++r) {
        if (out[r].slot_id >= 0) continue;
        int pick = -1;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].busy || slots[i].parked || reserved[i]) continue;
            pick = static_cast<int>(i);
            break;
        }
        if (pick < 0) {
            uint64_t best_tick = UINT64_MAX;
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i].busy || reserved[i]) continue;
                if (pick < 0 || slots[i].park_tick < best_tick) {
                    best_tick = slots[i].park_tick;
                    pick = static_cast<int>(i);
                }
            }
        }
        if (pick >= 0) {
            out[r].slot_id = slots[static_cast<size_t>(pick)].slot_id;
            reserved[static_cast<size_t>(pick)] = 1;
        }
    }
    return out;
}

// Tokens in the model state of a slot after a decode call: the token that was fed first, then all emitted tokens
// but the last one (the last one is the input of the next call).
inline void append_fed_tokens(std::vector<int32_t>& fed, int32_t fed_first, const int32_t* emitted, size_t n_emitted) {
    fed.push_back(fed_first);
    for (size_t i = 0; i + 1 < n_emitted; ++i) fed.push_back(emitted[i]);
}

}  // namespace qwen4::serving
