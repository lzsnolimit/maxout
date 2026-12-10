// Layout of the state of N streams on the device (node N1). Host arithmetic only: sizes and byte offsets.
// The engine (src/engine/batch_engine.cuh) owns the device memory.
//
// Two regions, each with a fixed stride per stream slot, so a kernel finds the state of the stream of a row
// with one byte offset per row (kernels/decode_round.cuh):
//   slab region    slot s at s * slab_stride: the 40 local rings, then the convolution state of the 48
//                  applications (the layout of src/cache/kv_pool.hpp: ring_offset, conv_offset).
//   global region  slot s at s * glob_stride: for each global application (8) and side (K, V) one contiguous
//                  array [stream_ctx][8 heads][128] BF16. So position p of a stream is at slot p of the array
//                  and each attention kernel that reads a contiguous cache works with no change.
// The global region is virtual address space. The page pool (src/cache/kv_pool.hpp) gives physical pages: a
// pool page holds page_tokens positions of the 8 applications and 2 sides = 16 blocks of page_tokens x 2,048 B.
// A block is mapped at its place in the arrays of the stream when the pool gives the page to the stream.
// With page_tokens = 1,024 a block is 2 MiB (the mapping granularity of the device).
#pragma once
#include <cstdint>
#include <stdexcept>

#include "cache/kv_pool.hpp"
#include "core/config.hpp"

namespace mx {

struct StreamLayout {
    int streams = 0;
    int64_t stream_ctx = 0;     // most positions of one stream (capacity of its global arrays)
    int64_t page_tokens = 0;
    int64_t slab_stride = 0;    // bytes
    int64_t glob_stride = 0;    // bytes: 16 arrays of stream_ctx positions

    static constexpr int kBlocksPerPage = KvGeometry::kGlobalApps * 2;   // 16
    static constexpr int64_t kBlockAlign = 2 * 1024 * 1024;

    // stream_ctx is rounded up to a multiple of page_tokens.
    static StreamLayout make(int streams, int64_t stream_ctx, int64_t page_tokens) {
        if (streams < 1 || stream_ctx < 1 || page_tokens < 1) throw std::invalid_argument("StreamLayout: bad size");
        if ((page_tokens * KvGeometry::kSideBytes) % kBlockAlign != 0)
            throw std::invalid_argument("StreamLayout: page_tokens must be a multiple of 1024 (a block must be a multiple of 2 MiB)");
        StreamLayout l;
        l.streams = streams;
        l.page_tokens = page_tokens;
        l.stream_ctx = round_up(stream_ctx, page_tokens);
        l.slab_stride = stream_slab_bytes(kBlockAlign);
        l.glob_stride = kBlocksPerPage * l.side_bytes();
        return l;
    }

    int64_t side_bytes() const { return stream_ctx * KvGeometry::kSideBytes; }       // one array
    int64_t block_bytes() const { return page_tokens * KvGeometry::kSideBytes; }
    int64_t pages_per_stream() const { return stream_ctx / page_tokens; }
    int64_t slab_bytes() const { return static_cast<int64_t>(streams) * slab_stride; }
    int64_t glob_bytes() const { return static_cast<int64_t>(streams) * glob_stride; }

    int64_t slab_off(int slot) const { return check_slot(slot) * slab_stride; }
    int64_t glob_off(int slot) const { return check_slot(slot) * glob_stride; }

    // Offsets inside one slot.
    // Cache of application `visit`, side 0 (K) or 1 (V): in the slab (local) or in the global region (global).
    int64_t cache_off(int visit, int side) const {
        check_visit(visit, side);
        return visit_is_global(visit) ? (static_cast<int64_t>(global_app_index(visit)) * 2 + side) * side_bytes()
                                      : ring_offset(local_app_index(visit), side);
    }
    int64_t cache_cap(int visit) const { return visit_is_global(visit) ? stream_ctx : Model::kWindow; }
    // Convolution state of application `visit` in the slab. which: 0 K, 1 V, 2 attention output, 3 expert output.
    int64_t conv_off(int visit, int which) const {
        check_visit(visit, 0);
        if (which < 0 || which > 3) throw std::invalid_argument("StreamLayout: bad convolution index");
        const int64_t kv = 3 * 2 * static_cast<int64_t>(Model::kKvDim), hid = 3 * 2 * static_cast<int64_t>(Model::kHidden);
        const int64_t in_app[4] = {0, kv, 2 * kv, 2 * kv + hid};
        return conv_offset(visit) + in_app[which];
    }
    static constexpr int64_t conv_bytes(int which) { return 3 * 2 * static_cast<int64_t>(which < 2 ? Model::kKvDim : Model::kHidden); }

    // Block (app, side) of the page that holds positions [index * page_tokens, (index + 1) * page_tokens) of a
    // stream: offset in the global region of the slot.
    int64_t block_off(int app, int side, int64_t index) const {
        if (app < 0 || app >= KvGeometry::kGlobalApps || side < 0 || side > 1 || index < 0 || index >= pages_per_stream())
            throw std::invalid_argument("StreamLayout: bad block");
        return (static_cast<int64_t>(app) * 2 + side) * side_bytes() + index * block_bytes();
    }
    // Physical block of pool page `page`: index of its memory handle.
    static int64_t handle_index(int32_t page, int app, int side) { return static_cast<int64_t>(page) * kBlocksPerPage + app * 2 + side; }

private:
    int64_t check_slot(int slot) const {
        if (slot < 0 || slot >= streams) throw std::invalid_argument("StreamLayout: bad slot");
        return slot;
    }
    static void check_visit(int visit, int side) {
        if (visit < 0 || visit >= Model::kVisits || side < 0 || side > 1) throw std::invalid_argument("StreamLayout: bad application");
    }
};

// Device memory of the batch engine that does not hold weights, and the pool that fits below a limit.
struct BatchMemPlan {
    int64_t slab_bytes = 0;
    int64_t pool_bytes = 0;
    int64_t pages = 0;
    int64_t pool_tokens = 0;
    bool ok = false;
};
// limit_bytes: most device memory of the engine; used_bytes: weights and work buffers (measured after their
// allocation); reserve_bytes: kept free. want_tokens > 0 asks for a pool of this size (ok = false when it does
// not fit); 0 asks for the largest pool.
inline BatchMemPlan plan_batch_memory(const StreamLayout& l, int64_t limit_bytes, int64_t used_bytes, int64_t reserve_bytes, int64_t want_tokens) {
    BatchMemPlan p;
    p.slab_bytes = l.slab_bytes();
    const int64_t page = page_bytes(l.page_tokens);
    const int64_t left = limit_bytes - used_bytes - p.slab_bytes - reserve_bytes;
    const int64_t fit = left > 0 ? left / page : 0;
    const int64_t most = static_cast<int64_t>(l.streams) * l.pages_per_stream();   // more pages can not be mapped
    int64_t pages = fit < most ? fit : most;
    if (want_tokens > 0) {
        const int64_t want = (want_tokens + l.page_tokens - 1) / l.page_tokens;
        if (want > pages) return p;
        pages = want;
    }
    if (pages < 1) return p;
    p.pages = pages;
    p.pool_bytes = pages * page;
    p.pool_tokens = pages * l.page_tokens;
    p.ok = true;
    return p;
}

}  // namespace mx
