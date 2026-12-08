#pragma once
// INK4060_MOE_PF_BATCH: which prefilling jobs of one scheduler pass run their next chunk as a pair
// (ModelRunner::prefill_pair_with_taps). Pure functions, no scheduler state: tested in tests/test_prefill_pairing.cpp.
//
// Rules:
// - A pair is two jobs that are next to each other in the action order of the round-robin pass (jobs of the fused
//   decode round take no action in the pass and are passed over). So each prefilling job still gets exactly one
//   chunk for each pass, in the same pass as without the switch.
// - Each chunk must be pairable alone (prefill_chunk_pairable) and the drafter must have the context blocks for
//   the two tap ingests together.
// - 3 prefilling jobs: the first two are a pair, the third runs alone. 4: two pairs. A job that cannot pair (tail
//   chunk, final chunk, images, restart, cancel) runs alone and does not stop a later pair.
#include <cstddef>
#include <vector>

namespace ink4060 {

// Next prefill chunk of one job, from a read-only look at the job.
struct PrefillPeek {
    bool prefilling = false;   // the job is in prefill (or resumes a prefill)
    bool fused = false;        // the job was in the fused decode round of this pass: no action in the pass
    bool plain = false;        // no cancel, no images, not a restart from position 0, a chunk remains
    bool is_final = false;     // the chunk ends the prompt (logits and the first token)
    int rows = 0;              // rows of the chunk
    size_t dspark_blocks = 0;  // drafter blocks that the tap ingest of the chunk can need (0: no drafter)
};

// A chunk can be one half of a pair: it uses the 64-row-tile MoE prefill kernels in its own call (more than 12
// rows), it needs no logits, and the job has no special case.
inline bool prefill_chunk_pairable(const PrefillPeek& p, int max_chunk) {
    return p.prefilling && !p.fused && p.plain && !p.is_final && p.rows > 12 && p.rows <= max_chunk;
}

constexpr size_t kNoPrefillPartner = static_cast<size_t>(-1);

// Partner of job i for this pass, or kNoPrefillPartner. `enabled` = switch on and quantum 1 (each active job has
// a resident local slot).
inline size_t prefill_pair_partner(const std::vector<PrefillPeek>& jobs, size_t i, int max_chunk, bool enabled,
                                   size_t drafter_free_blocks) {
    if (!enabled || i >= jobs.size() || !prefill_chunk_pairable(jobs[i], max_chunk)) return kNoPrefillPartner;
    for (size_t k = i + 1; k < jobs.size(); ++k) {
        if (jobs[k].fused) continue;
        if (!prefill_chunk_pairable(jobs[k], max_chunk)) return kNoPrefillPartner;
        if (jobs[i].dspark_blocks + jobs[k].dspark_blocks > drafter_free_blocks) return kNoPrefillPartner;
        return k;
    }
    return kNoPrefillPartner;
}

// Index of the next job to look at after a pair (i, k), k > i, when `removed` of the two left the active list.
inline size_t prefill_pair_next_index(size_t k, int removed) { return k + 1 - static_cast<size_t>(removed); }

}  // namespace ink4060
