// Index rules of the lossless BF16 KV cache of one layer application.
// A global application keeps every position (slot = position). A local application keeps a ring of `capacity`
// slots (slot = position mod capacity). During a chunk the keys of the chunk itself are read from the chunk
// buffer, so the ring is written after the attention of the chunk and holds only earlier positions when it is read.
#pragma once
#include <cstdint>

#include "core/hd.hpp"

namespace mx {

struct KeyRange {
    int64_t lo;   // first key position (inclusive)
    int64_t hi;   // last key position (inclusive) = position of the query
};

// Keys that the query at `pos` reads. window == 0: all positions 0..pos. window > 0: the last `window` positions.
MX_HD constexpr KeyRange key_range(int64_t pos, int window) {
    const int64_t lo = (window > 0 && pos >= window) ? pos - (window - 1) : 0;
    return {lo, pos};
}

// Slot of a position in the cache. capacity is the ring size (local) or the total capacity (global).
MX_HD constexpr int64_t cache_slot(int64_t pos, int64_t capacity) { return pos % capacity; }

// True when the key at `key_pos` comes from the chunk buffer (the chunk starts at chunk_pos0).
MX_HD constexpr bool key_in_chunk(int64_t key_pos, int64_t chunk_pos0) { return key_pos >= chunk_pos0; }

// First row of a chunk of `rows` rows that must be written to a cache of `capacity` slots. Earlier rows of the
// chunk would be overwritten by later rows of the same chunk.
MX_HD constexpr int64_t first_row_to_write(int64_t rows, int64_t capacity) { return rows > capacity ? rows - capacity : 0; }

// True when a ring of `capacity` slots is large enough for a window of `window` positions.
// The oldest key of a query at chunk_pos0 + r that is not in the chunk is at most `window - 1` positions before
// the query, and the ring was last written with positions < chunk_pos0, so capacity >= window - 1 is enough.
MX_HD constexpr bool ring_holds_window(int64_t capacity, int window) { return capacity >= window - 1; }

}  // namespace mx
