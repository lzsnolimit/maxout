// Checkpoint and rewind of one stream slot of the multi-stream engine (node C1; request N-A1-1 of the server).
// Included by src/engine/batch_engine.cuh before BatchCore (the hooks have the mark "C1 hook").
//
// State of a slot and what a checkpoint does with it:
//   slab            the 40 local rings and the convolution state of the 48 applications: copied to a shadow slab
//                   (one per slot, allocated only with BatchOptions::checkpoints)
//   global arrays   not copied. Position p of a stream is at slot p of its arrays, a row reads only positions
//                   below its own position, and a row writes only its own position. So after a rewind to
//                   position P the positions below P are those of the checkpoint and the next rows write the
//                   positions from P again.
//   position        kept in the checkpoint
//   pool            rewind keeps the pages of the positions below P (the same physical pages at the same
//                   addresses), gives the pages above them back to the pool (mapped backend: they are unmapped)
//                   and sets a new reservation
//   draft model     (node D2, when a batched draft model is attached) the 2 local rings and f_rnn of the slot:
//                   copied to a shadow that is allocated at the first checkpoint; its global layer is as the
//                   global arrays above
// No forward statement changes and no launch graph depends on a checkpoint: a round gets the positions and the
// offsets of its rows as arguments.
//
// The file has two parts. The first part is host arithmetic on the page pool (tests/cpp/test_stream_ckpt.cpp).
// The second part is a template on the engine core, so the same statements run in the host test with a core
// that has host memory. The device calls are the two macros below.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "cache/kv_pool.hpp"
#include "engine/stream_layout.hpp"

// Device copy and wait. A host test defines both macros before it includes this file.
#ifndef MX_CKPT_COPY
#define MX_CKPT_COPY(dst, src, bytes) cu(cudaMemcpy((dst), (src), static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice), "checkpoint copy")
#define MX_CKPT_SYNC() cu(cudaDeviceSynchronize(), "checkpoint")
#endif

namespace mx {

// ---------------------------------------------------------------------------------------------------------------
// Part 1: the page pool.
//
// Sets pool stream `stream` to `keep_tokens` committed positions (not more than it has) and to a reservation of
// max(reserve_tokens, keep_tokens). The pages of the kept positions stay the same pages in the same order. The
// pages above them go back to the pool. Returns false and changes nothing when the pool can not promise the
// reservation. *new_stream gets the stream number in the pool after the call (it can change).
//
// KvPool has no function that changes a reservation, so this function uses its public functions only:
// truncate(stream, 0) gives the pages back from the last to the first, close_stream drops the reservation,
// open_stream makes the new one and append takes the pages of the kept positions. The pool gives out the page
// that came back last first, so the kept pages come back in their old order. The function checks this and
// throws std::logic_error when a pool does not keep the order (the global arrays would then hold other pages).
// Pool is KvPool (a template argument so that a test can give a pool that breaks the order).
template <class Pool>
bool ckpt_pool_rewind(Pool& pool, int stream, int64_t keep_tokens, int64_t reserve_tokens, int* new_stream) {
    if (keep_tokens < 0 || reserve_tokens < 0 || keep_tokens > pool.tokens(stream)) throw std::invalid_argument("checkpoint: pool rewind out of range");
    const std::vector<int32_t> old = pool.page_table(stream);
    for (int32_t p : old)
        if (pool.refcount(p) != 1) throw std::logic_error("checkpoint: a page of the stream is shared");
    const int64_t held = static_cast<int64_t>(old.size());
    const int64_t reserved = pool.reserved_tokens(stream) / pool.page_tokens();
    const int64_t promise = reserved > held ? reserved - held : 0;
    const int64_t want_tokens = std::max(reserve_tokens, keep_tokens);
    // After the stream gives back its pages and its promise, the new reservation must be admissible.
    if (pool.pages_for(want_tokens) > pool.pages_admissible() + held + promise) return false;
    const int64_t keep_pages = pool.pages_for(keep_tokens);
    pool.truncate(stream, 0);
    pool.close_stream(stream);
    const int ns = pool.open_stream(want_tokens);
    if (ns < 0 || !pool.append(ns, keep_tokens)) throw std::logic_error("checkpoint: the pool refused a reservation that was admissible");
    const std::vector<int32_t>& now = pool.page_table(ns);
    if (static_cast<int64_t>(now.size()) != keep_pages || !std::equal(now.begin(), now.end(), old.begin()))
        throw std::logic_error("checkpoint: the pool did not give the kept pages back in their order");
    *new_stream = ns;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Part 2: the engine. BC is BatchCore of src/engine/batch_engine.cuh (members used: opt, lay, slots, slab, glob,
// mapped, vmm, pool, core.alloc, draft, runs, runs_open, open_slot, slot).
struct BatchCkpt {
    using Clock = std::chrono::steady_clock;
    bool on = false;
    int streams = 0;
    int64_t slab_copy = 0;              // bytes of a slab that hold state (the rings and the convolution state)
    int64_t slab_stride = 0;
    int64_t shadow_bytes = 0;           // device memory of the shadow slabs (all slots)
    int64_t draft_shadow_bytes = 0;     // device memory of the draft model shadows (0 until the first checkpoint with a draft model)
    char* shadow = nullptr;             // [streams] x slab_stride
    uint16_t *d_loc = nullptr, *d_frnn = nullptr;   // draft model: [streams][local rings], [streams][hidden]
    std::vector<int64_t> pos;           // position of the checkpoint of each slot, -1: none
    std::vector<char> with_draft;       // the checkpoint of the slot holds the state of the draft model
    uint64_t checkpoints = 0, rewinds = 0, refused = 0, unmapped_blocks = 0;
    double checkpoint_ms = 0, rewind_ms = 0;        // sums since the start
    double last_checkpoint_ms = 0, last_rewind_ms = 0;

    // Allocates the shadow slabs. Call it before the memory plan of the engine reads core.alloc_bytes, so the
    // KV pool is planned below the limit with the shadow slabs.
    template <class Core>
    void init(Core& core, const StreamLayout& lay) {
        streams = lay.streams;
        slab_stride = lay.slab_stride;
        slab_copy = KvGeometry::kRingBytes + KvGeometry::kConvBytes;
        shadow_bytes = static_cast<int64_t>(streams) * slab_stride;
        shadow = reinterpret_cast<char*>(core.template alloc<uint8_t>(static_cast<size_t>(shadow_bytes)));
        pos.assign(static_cast<size_t>(streams), -1);
        with_draft.assign(static_cast<size_t>(streams), 0);
        on = true;
    }

    int64_t position(int s) const {
        if (s < 0 || s >= streams) return -1;
        return pos[static_cast<size_t>(s)];
    }
    // release(slot) of the engine: the slot has no checkpoint after it.
    void drop(int s) {
        if (!on || s < 0 || s >= streams) return;
        pos[static_cast<size_t>(s)] = -1;
        with_draft[static_cast<size_t>(s)] = 0;
    }

    template <class BC>
    static bool in_open_run(const BC& b, int s) {
        if (!b.runs_open) return false;
        for (const auto& r : b.runs)
            if (r.slot == s) return true;
        return false;
    }

    // Copies the state of slot s to its shadow and keeps the position. A new call replaces the checkpoint.
    template <class BC>
    void checkpoint(BC& b, int s) {
        if (!on) throw std::runtime_error("BatchEngine: checkpoint needs BatchOptions::checkpoints");
        const auto& sl = b.open_slot(s);
        if (in_open_run(b, s)) throw std::runtime_error("BatchEngine: checkpoint between verify_round and commit_round of the slot");
        const auto t0 = Clock::now();
        MX_CKPT_SYNC();   // the caller can be another thread than the one that runs the rounds
        MX_CKPT_COPY(shadow + static_cast<int64_t>(s) * slab_stride, b.slab + b.lay.slab_off(s), slab_copy);
        with_draft[static_cast<size_t>(s)] = 0;
        if (b.draft) {
            using DB = typename BC::DraftBatch;
            const int64_t loc_n = DB::kLocalSlot, hid_n = DB::DD;
            if (!d_loc) {
                d_loc = b.core.template alloc<uint16_t>(static_cast<size_t>(streams) * static_cast<size_t>(loc_n));
                d_frnn = b.core.template alloc<uint16_t>(static_cast<size_t>(streams) * static_cast<size_t>(hid_n));
                draft_shadow_bytes = static_cast<int64_t>(streams) * (loc_n + hid_n) * 2;
            }
            MX_CKPT_COPY(d_loc + s * loc_n, b.draft->loc + s * loc_n, loc_n * 2);
            MX_CKPT_COPY(d_frnn + s * hid_n, b.draft->frnn + s * hid_n, hid_n * 2);
            with_draft[static_cast<size_t>(s)] = 1;
        }
        MX_CKPT_SYNC();
        pos[static_cast<size_t>(s)] = sl.pos;
        ++checkpoints;
        last_checkpoint_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        checkpoint_ms += last_checkpoint_ms;
    }

    // Puts slot s back to its checkpoint and sets its reservation to max(reserve_tokens, checkpoint position).
    // False and no change: the reservation is above stream_ctx or the pool can not promise it. The checkpoint
    // stays, so a slot can be put back many times.
    template <class BC>
    bool rewind(BC& b, int s, int64_t reserve_tokens) {
        if (!on) throw std::runtime_error("BatchEngine: rewind needs BatchOptions::checkpoints");
        auto& sl = b.open_slot(s);
        const int64_t P = pos[static_cast<size_t>(s)];
        if (P < 0) throw std::runtime_error("BatchEngine: the slot has no checkpoint");
        if (reserve_tokens < 0) throw std::runtime_error("BatchEngine: negative reservation");
        if (sl.pos < P) throw std::logic_error("BatchEngine: the slot is below its checkpoint");
        if (in_open_run(b, s)) throw std::runtime_error("BatchEngine: rewind between verify_round and commit_round of the slot");
        if (b.draft && !with_draft[static_cast<size_t>(s)]) throw std::runtime_error("BatchEngine: the checkpoint is older than the draft model");
        const auto t0 = Clock::now();
        int ns = sl.stream;
        if (reserve_tokens > b.lay.stream_ctx || !ckpt_pool_rewind(*b.pool, sl.stream, P, reserve_tokens, &ns)) {
            ++refused;
            return false;
        }
        sl.stream = ns;
        MX_CKPT_SYNC();   // no kernel reads the slot now
        const int64_t keep_pages = b.pool->pages_for(P);
        if (b.mapped) {
            for (int64_t i = keep_pages; i < sl.mapped; ++i)
                for (int k = 0; k < StreamLayout::kBlocksPerPage; ++k) {
                    if (!b.vmm.unmap(b.glob + b.lay.glob_off(s) + b.lay.block_off(k / 2, k % 2, i), b.lay.block_bytes()))
                        throw std::runtime_error("BatchEngine: " + b.vmm.why());
                    ++unmapped_blocks;
                }
            sl.mapped = std::min<int64_t>(sl.mapped, keep_pages);
        }
        MX_CKPT_COPY(b.slab + b.lay.slab_off(s), shadow + static_cast<int64_t>(s) * slab_stride, slab_copy);
        if (b.draft) {
            using DB = typename BC::DraftBatch;
            const int64_t loc_n = DB::kLocalSlot, hid_n = DB::DD;
            MX_CKPT_COPY(b.draft->loc + s * loc_n, d_loc + s * loc_n, loc_n * 2);
            MX_CKPT_COPY(b.draft->frnn + s * hid_n, d_frnn + s * hid_n, hid_n * 2);
        }
        MX_CKPT_SYNC();
        sl.pos = P;
        ++rewinds;
        last_rewind_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        rewind_ms += last_rewind_ms;
        return true;
    }
};

}  // namespace mx
