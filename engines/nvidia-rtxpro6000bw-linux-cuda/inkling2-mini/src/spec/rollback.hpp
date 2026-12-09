// Exact rollback of the state of one stream after a verify round with a partial accept. Host bookkeeping only:
// this file gives positions, slots and sources; the engine owns the device buffers.
// Rules and proofs: docs/DRAFT_MODEL.md, section 6.
//
// Terms. Before the round the stream has `pos0` committed positions (0..pos0 - 1). The round has `rows` rows at
// positions pos0..pos0 + rows - 1 (row 0 = the anchor). After the accept rule, `kept` rows stay (1 <= kept <= rows):
// rows 0..kept - 1. The state after the rollback must be equal, bit for bit, to the state of a plain forward of
// the kept rows only.
//
// Two engine designs are covered:
//   deferred commit: the round reads its own keys from the round buffer and writes nothing to the caches; after the
//                    accept rule the engine commits the kept rows (CommitPlan). Nothing is restored.
//   eager write:     the forward wrote all rows to the caches (the stage 1 reference path does this). The engine
//                    saves the ring slots of ring_saves() before the write and restores ring_restores() after the
//                    accept rule; the convolution state is built again from the saved state and the round inputs.
#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace mx::spec {

inline void check_round(int64_t pos0, int rows, int kept) {
    if (pos0 < 0 || rows < 1 || kept < 1 || kept > rows) throw std::invalid_argument("rollback: bad round geometry");
}

// ---------------------------------------------------------------------------------------------------------------
// Window ring of one local layer application: `cap` slots, slot = position mod cap.
struct RingSlot {
    int row;           // round row that writes the slot
    int64_t slot;      // slot index in the ring
    int64_t old_pos;   // position that the slot held before the round
};

// Slots that hold a committed position before the round and that the round overwrites (eager write).
// Row r overwrites position pos0 + r - cap when that position exists. The engine must save these entries
// (K and V of each local application) before the cache write of the round. rows <= cap is necessary: with more
// rows, two rows of the round have the same slot.
inline std::vector<RingSlot> ring_saves(int64_t pos0, int rows, int64_t cap) {
    check_round(pos0, rows, 1);
    if (cap < 1 || rows > cap) throw std::invalid_argument("rollback: a round must not have more rows than ring slots");
    std::vector<RingSlot> v;
    for (int r = 0; r < rows; ++r) {
        const int64_t old_pos = pos0 + r - cap;
        if (old_pos >= 0) v.push_back({r, (pos0 + r) % cap, old_pos});
    }
    return v;
}

// Slots to restore from the saved entries after the accept rule: the slots of the rows that are not kept.
// After the restore the ring content is equal to the ring content of a plain forward of the kept rows.
// (A slot of a not-kept row whose old position does not exist keeps the rejected entry. No later query reads it
// before a kept row of a later round overwrites it: the slot belongs to a position >= pos0 + kept, and each query
// reads only positions below its own from the ring.)
inline std::vector<RingSlot> ring_restores(int64_t pos0, int rows, int kept, int64_t cap) {
    check_round(pos0, rows, kept);
    std::vector<RingSlot> v;
    for (const RingSlot& s : ring_saves(pos0, rows, cap))
        if (s.row >= kept) v.push_back(s);
    return v;
}

// True when a query of a later round can read old_pos from the ring (window = number of positions that a query
// reads, the query position included). Used by the tests to show that a restore is necessary.
constexpr bool ring_entry_is_live(int64_t old_pos, int64_t next_query_pos, int window) {
    return old_pos >= 0 && old_pos + window - 1 >= next_query_pos;
}

// ---------------------------------------------------------------------------------------------------------------
// Convolution state of one layer application and one of its 4 convolutions: the inputs of the last 3 positions,
// oldest first (kernel k_state_update of kernels/ref_kernels.cuh).
struct ConvSource {
    bool from_round;   // true: input of round row `index`; false: entry `index` of the state before the round
    int index;
    constexpr bool operator==(const ConvSource& o) const { return from_round == o.from_round && index == o.index; }
};
inline constexpr int kConvState = 3;

// Sources of the 3 state entries after a round of which `kept` rows stay. The engine keeps the state from before
// the round and the convolution inputs of all rows of the round until the accept rule is done.
constexpr std::array<ConvSource, kConvState> conv_state_sources(int kept) {
    std::array<ConvSource, kConvState> s{};
    for (int i = 0; i < kConvState; ++i) {
        const int t = kept - kConvState + i;   // round row of state entry i
        s[static_cast<size_t>(i)] = t >= 0 ? ConvSource{true, t} : ConvSource{false, i + kept};
    }
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// Everything that changes in the state of one stream when `kept` rows of a round are committed.
struct CommitPlan {
    int kept = 0;                  // rows 0..kept - 1 are committed
    int64_t new_len = 0;           // committed positions after the round: pos0 + kept
    // Target, global applications (8): append K and V of the kept rows at positions pos0..new_len - 1.
    // Eager write: the entries of the not-kept rows are above new_len; no query reads them (a query reads
    // positions below its own from the cache) and the next round overwrites them. Nothing is restored.
    int64_t global_first = 0, global_rows = 0;
    int64_t global_dead_first = 0, global_dead_rows = 0;
    // Target, local applications (40): write the ring slots of the kept rows (deferred commit), or restore
    // ring_restores() (eager write).
    // Target, convolution state (48 applications x 4): conv_state_sources(kept).
    std::array<ConvSource, kConvState> conv{};
    // Draft model: write the context K/V of its 3 layers for the kept rows (from the target features of these
    // rows), positions pos0..new_len - 1; the recurrent context f_rnn comes from the features of row kept - 1.
    // The K/V of the draft block itself stay in the block buffer and are never committed. The state of the
    // recurrent head starts at zero in each draft step. So the draft model has nothing to restore.
    int64_t draft_ctx_first = 0, draft_ctx_rows = 0;
    int f_rnn_row = 0;
};

inline CommitPlan commit_plan(int64_t pos0, int rows, int kept) {
    check_round(pos0, rows, kept);
    CommitPlan p;
    p.kept = kept;
    p.new_len = pos0 + kept;
    p.global_first = pos0;
    p.global_rows = kept;
    p.global_dead_first = p.new_len;
    p.global_dead_rows = rows - kept;
    p.conv = conv_state_sources(kept);
    p.draft_ctx_first = pos0;
    p.draft_ctx_rows = kept;
    p.f_rnn_row = kept - 1;
    return p;
}

// Bytes that an eager-write engine must save per stream and round for an exact rollback (BF16 K and V of
// 8 heads x 128 values per position and application = 4,096 B; convolution state as in src/cache/kv_pool.hpp).
struct UndoBytes {
    int64_t ring = 0;         // saved ring slots of the 40 local applications
    int64_t conv_state = 0;   // state before the round, 48 applications
    int64_t conv_inputs = 0;  // convolution inputs of the round rows, 48 applications
    int64_t total() const { return ring + conv_state + conv_inputs; }
};
inline UndoBytes undo_bytes(int rows) {
    constexpr int64_t kApp = 4096, kLocalApps = 40, kApps = 48;
    constexpr int64_t kConvRow = 2 * (2 * 1024 + 2 * 2304);   // K, V, attention output, expert output; BF16
    UndoBytes u;
    u.ring = kLocalApps * rows * kApp;
    u.conv_state = kApps * kConvState * kConvRow;
    u.conv_inputs = kApps * rows * kConvRow;
    return u;
}

}  // namespace mx::spec
