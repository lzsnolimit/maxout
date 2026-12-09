// KV pool of the product path: host-side bookkeeping for N streams. No device code and no device memory here:
// this file gives sizes, offsets and page numbers; the engine owns the device buffers.
// Design and numbers: docs/PRODUCT_PATH.md, sections 2 and 3.
//
// Device memory of the KV state:
//   - Global KV (the 8 global layer applications): one pool of pages. A page holds `page_tokens` positions of all
//     8 applications (K and V, BF16). Pages have reference counts, so streams with the same prefix share pages.
//   - Per stream slot: 40 local window rings of 1,024 slots (index rules: cache/kv_ring.hpp) and the convolution
//     state of the 48 applications.
// Positions of a running round are not in the pool: a round reads its own keys from the round buffer (as the
// reference path does for a chunk) and commits accepted positions with append(). So a rejected speculative row
// needs no rollback in the pool.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/config.hpp"

namespace mx {

// ---------------------------------------------------------------------------------------------------------------
// Fixed sizes (docs/MODEL_FACTS.md, "KV cache at BF16").
struct KvGeometry {
    static constexpr int kGlobalApps = 8;
    static constexpr int kLocalApps = 40;
    static constexpr int64_t kSideBytes = static_cast<int64_t>(Model::kKvDim) * 2;                  // K or V, one position: 2,048
    static constexpr int64_t kAppTokenBytes = 2 * kSideBytes;                                        // 4,096
    static constexpr int64_t kGlobalTokenBytes = kGlobalApps * kAppTokenBytes;                       // 32,768
    static constexpr int64_t kRingBytes = static_cast<int64_t>(kLocalApps) * Model::kWindow * kAppTokenBytes;   // 167,772,160
    // Convolution state of one application: the last 3 inputs of K (1,024), V (1,024), attention output (2,304)
    // and expert output (2,304), BF16.
    static constexpr int64_t kConvAppBytes =
        3 * 2 * (2 * static_cast<int64_t>(Model::kKvDim) + 2 * static_cast<int64_t>(Model::kHidden));          // 39,936
    static constexpr int64_t kConvBytes = Model::kVisits * kConvAppBytes;                                       // 1,916,928
};

// Number of global applications before application `visit` (0..47). For a global application this is its index
// in a page (0..7).
constexpr int global_apps_before(int visit) {
    int n = 0;
    for (int v = 0; v < visit; ++v) n += layer_is_global(kVisits[static_cast<size_t>(v)].layer) ? 1 : 0;
    return n;
}
constexpr bool visit_is_global(int visit) { return layer_is_global(kVisits[static_cast<size_t>(visit)].layer); }
constexpr int global_app_index(int visit) { return global_apps_before(visit); }           // valid for a global application
constexpr int local_app_index(int visit) { return visit - global_apps_before(visit); }    // valid for a local application

// Byte offset inside one page of the K (side 0) or V (side 1) row of `token_in_page` for global application `app`.
// One application and side is contiguous: [page_tokens][8 heads][128] BF16.
constexpr int64_t page_side_offset(int app, int side, int64_t token_in_page, int64_t page_tokens) {
    return ((static_cast<int64_t>(app) * 2 + side) * page_tokens + token_in_page) * KvGeometry::kSideBytes;
}
constexpr int64_t page_bytes(int64_t page_tokens) { return page_tokens * KvGeometry::kGlobalTokenBytes; }

// Per-stream slab: the 40 rings, then the convolution state, rounded up to `align` bytes.
constexpr int64_t round_up(int64_t v, int64_t align) { return (v + align - 1) / align * align; }
constexpr int64_t stream_slab_bytes(int64_t align) { return round_up(KvGeometry::kRingBytes + KvGeometry::kConvBytes, align); }
// Offset in the slab of the K (side 0) or V (side 1) ring of local application `local_app`: [1,024][8][128] BF16.
constexpr int64_t ring_offset(int local_app, int side) {
    return (static_cast<int64_t>(local_app) * 2 + side) * Model::kWindow * KvGeometry::kSideBytes;
}
// Offset in the slab of the convolution state of application `visit`. Order inside: K, V, attention, experts.
constexpr int64_t conv_offset(int visit) { return KvGeometry::kRingBytes + static_cast<int64_t>(visit) * KvGeometry::kConvAppBytes; }

// ---------------------------------------------------------------------------------------------------------------
// Pool size from the free device memory (docs/PRODUCT_PATH.md, section 2.2).
struct PoolBudget {
    int64_t free_bytes = 0;          // memory that the process can allocate, before any engine allocation
    int64_t weight_bytes = 0;        // main weights on the device
    int64_t draft_bytes = 0;         // draft model
    int streams = 0;                 // stream slots (N)
    int64_t chunk_rows = 0;          // largest prefill chunk (rows)
    int64_t round_rows = 0;          // largest decode round (rows)
    int64_t row_scratch_bytes = 0;   // work buffers per row
    int64_t logit_row_bytes = 0;     // FP32 logits per decode row
    int64_t fixed_scratch_bytes = 0; // scratch that does not grow with the rows
    int64_t reserve_bytes = 0;       // not used by the plan (allocator loss, later buffers)
    int64_t page_tokens = 0;         // positions per page
    int64_t token_bytes = KvGeometry::kGlobalTokenBytes;   // bytes per position in a page
    int64_t slab_align = 2 * 1024 * 1024;
};
struct PoolPlan {
    bool ok = false;                 // false: the fixed parts do not fit
    int64_t stream_bytes = 0;        // all stream slabs
    int64_t scratch_bytes = 0;
    int64_t fixed_bytes = 0;         // weights + draft + slabs + scratch + reserve
    int64_t pool_bytes = 0;          // bytes of all pages
    int64_t page_bytes = 0;
    int64_t pages = 0;
    int64_t tokens = 0;              // pages * page_tokens
};
inline PoolPlan plan_pool(const PoolBudget& b) {
    if (b.streams < 1 || b.page_tokens < 1 || b.token_bytes < 1 || b.slab_align < 1 || b.chunk_rows < 0 || b.round_rows < 0)
        throw std::invalid_argument("plan_pool: bad budget");
    PoolPlan p;
    p.stream_bytes = static_cast<int64_t>(b.streams) * stream_slab_bytes(b.slab_align);
    p.scratch_bytes = std::max(b.chunk_rows, b.round_rows) * b.row_scratch_bytes + b.round_rows * b.logit_row_bytes + b.fixed_scratch_bytes;
    p.fixed_bytes = b.weight_bytes + b.draft_bytes + p.stream_bytes + p.scratch_bytes + b.reserve_bytes;
    p.page_bytes = b.page_tokens * b.token_bytes;
    const int64_t left = b.free_bytes - p.fixed_bytes;
    if (left < p.page_bytes) return p;
    p.pages = left / p.page_bytes;
    p.pool_bytes = p.pages * p.page_bytes;
    p.tokens = p.pages * b.page_tokens;
    p.ok = true;
    return p;
}

// ---------------------------------------------------------------------------------------------------------------
// Page allocator with reference counts, page tables and admission.
//
// Admission rule: a stream is opened with a reservation in tokens. The pool promises the pages of each
// reservation that the stream does not hold yet. A request is admitted when
//     pages_needed <= free pages - promised pages.
// So an admitted stream can always grow to its reservation. Growth above the reservation uses pages that are
// free and not promised; when there are none, append() fails and changes nothing (pool full).
struct KvPoolCounters {
    int64_t pages_total = 0;
    int64_t pages_free = 0;
    int64_t pages_promised = 0;      // reserved for open streams, not allocated yet
    int64_t pages_shared = 0;        // pages with a reference count above 1
    int64_t pages_used_peak = 0;
    int64_t tokens = 0;              // sum of the committed positions of all open streams (shared positions count per stream)
    int streams_open = 0;
    uint64_t page_allocs = 0;
    uint64_t page_frees = 0;
    uint64_t admitted = 0;
    uint64_t rejected = 0;           // open_stream or fork refused by the admission rule or by the slot count
    uint64_t pool_full = 0;          // append refused
    uint64_t forks = 0;
    uint64_t shared_page_refs = 0;   // page references made by fork (pages that were not allocated again)
    uint64_t copy_pages = 0;         // pages that needed a device copy (partial page of a fork, copy on write)
};

// A device copy that the caller must do: the first `tokens` positions of page `src` to page `dst`, all
// 8 applications, K and V. src < 0: no copy.
struct PageCopy {
    int32_t src = -1;
    int32_t dst = -1;
    int64_t tokens = 0;
};

class KvPool {
public:
    KvPool(int64_t pages, int64_t page_tokens, int max_streams)
        : page_tokens_(page_tokens), refs_(checked_pages(pages, page_tokens, max_streams), 0), streams_(static_cast<size_t>(max_streams)) {
        free_.reserve(static_cast<size_t>(pages));
        // Pages are given out in ascending order from an empty pool.
        for (int64_t p = pages - 1; p >= 0; --p) free_.push_back(static_cast<int32_t>(p));
        c_.pages_total = pages;
        c_.pages_free = pages;
    }

    int64_t page_tokens() const { return page_tokens_; }
    int max_streams() const { return static_cast<int>(streams_.size()); }
    const KvPoolCounters& counters() const { return c_; }
    int64_t pages_for(int64_t tokens) const { return (tokens + page_tokens_ - 1) / page_tokens_; }
    // Pages that a new request can get now.
    int64_t pages_admissible() const { return c_.pages_free - c_.pages_promised; }
    // Largest reservation in tokens that open_stream accepts now (0 when no slot is free).
    int64_t tokens_admissible() const { return has_free_slot() ? pages_admissible() * page_tokens_ : 0; }

    bool is_open(int s) const { return s >= 0 && s < max_streams() && streams_[static_cast<size_t>(s)].open; }
    int64_t tokens(int s) const { return stream(s).tokens; }
    int64_t reserved_tokens(int s) const { return stream(s).reserve_pages * page_tokens_; }
    const std::vector<int32_t>& page_table(int s) const { return stream(s).pages; }
    int refcount(int32_t page) const { return refs_.at(static_cast<size_t>(page)); }
    // Page and position inside the page of a committed position.
    int32_t page_of(int s, int64_t pos) const {
        const Stream& st = stream(s);
        if (pos < 0 || pos >= st.tokens) throw std::out_of_range("KvPool: position is not committed");
        return st.pages[static_cast<size_t>(pos / page_tokens_)];
    }
    int64_t token_in_page(int64_t pos) const { return pos % page_tokens_; }

    // Opens a stream with a reservation. Returns the stream slot, or -1 when the request is refused.
    int open_stream(int64_t reserve_tokens) {
        if (reserve_tokens < 0) throw std::invalid_argument("KvPool: negative reservation");
        const int64_t need = pages_for(reserve_tokens);
        const int s = free_slot();
        if (s < 0 || need > pages_admissible()) {
            c_.rejected++;
            return -1;
        }
        Stream& st = streams_[static_cast<size_t>(s)];
        st = Stream{};
        st.open = true;
        st.reserve_pages = need;
        c_.pages_promised += need;
        c_.streams_open++;
        c_.admitted++;
        return s;
    }

    // Releases all pages and the reservation of a stream.
    void close_stream(int s) {
        Stream& st = stream(s);
        c_.pages_promised -= promise(st);
        for (int32_t p : st.pages) unref(p);
        c_.tokens -= st.tokens;
        st = Stream{};
        c_.streams_open--;
    }

    // Commits `count` more positions. Returns false and changes nothing when the pool is full (only possible
    // above the reservation). When the last page is partial and shared, a new page takes its place and *copy
    // tells the caller to copy the committed part (copy on write).
    bool append(int s, int64_t count, PageCopy* copy = nullptr) {
        if (count < 0) throw std::invalid_argument("KvPool: negative count");
        if (copy) *copy = PageCopy{};
        Stream& st = stream(s);
        const int64_t new_tokens = st.tokens + count;
        const int64_t held = static_cast<int64_t>(st.pages.size());
        const int64_t in_last = st.tokens - (held - 1) * page_tokens_;   // committed positions in the last page
        const bool cow = count > 0 && held > 0 && in_last < page_tokens_ && refs_[static_cast<size_t>(st.pages.back())] > 1;
        const int64_t fresh = pages_for(new_tokens) > held ? pages_for(new_tokens) - held : 0;
        const int64_t alloc = fresh + (cow ? 1 : 0);
        // Pages of this request that the reservation of the stream does not cover.
        const int64_t covered = std::min(promise(st), fresh);
        if (alloc - covered > pages_admissible()) {
            c_.pool_full++;
            return false;
        }
        c_.pages_promised -= promise(st);
        if (cow) {
            const int32_t old = st.pages.back();
            const int32_t np = take();
            if (copy) *copy = PageCopy{old, np, in_last};
            c_.copy_pages++;
            st.pages.back() = np;
            unref(old);
        }
        for (int64_t i = 0; i < fresh; ++i) st.pages.push_back(take());
        c_.pages_promised += promise(st);
        c_.tokens += count;
        st.tokens = new_tokens;
        return true;
    }

    // Keeps the first `tokens` positions and releases the pages above them. The reservation stays when the
    // released pages come back to the pool. A released page that another stream still uses does not come back:
    // then the reservation becomes smaller, so that each promised page has a free page behind it.
    void truncate(int s, int64_t tokens) {
        Stream& st = stream(s);
        if (tokens < 0 || tokens > st.tokens) throw std::invalid_argument("KvPool: truncate out of range");
        const int64_t keep = pages_for(tokens);
        c_.pages_promised -= promise(st);
        while (static_cast<int64_t>(st.pages.size()) > keep) {
            unref(st.pages.back());
            st.pages.pop_back();
        }
        const int64_t backed = c_.pages_free - c_.pages_promised;   // free pages that no other stream was promised
        if (promise(st) > backed) st.reserve_pages = static_cast<int64_t>(st.pages.size()) + backed;
        c_.pages_promised += promise(st);
        c_.tokens -= st.tokens - tokens;
        st.tokens = tokens;
    }

    // Opens a stream that starts with the first `tokens` positions of stream `src` (prefix cache hit).
    // Full pages are shared. A partial last page is not shared: the new stream gets its own page and *copy tells
    // the caller to copy the positions. Returns the slot, or -1 when the request is refused.
    int fork(int src, int64_t tokens, int64_t reserve_tokens, PageCopy* copy = nullptr) {
        if (copy) *copy = PageCopy{};
        const Stream& from = stream(src);
        if (tokens < 0 || tokens > from.tokens || reserve_tokens < 0) throw std::invalid_argument("KvPool: fork out of range");
        const int64_t full = tokens / page_tokens_;
        const int64_t tail = tokens - full * page_tokens_;
        const int64_t reserve_pages = std::max(pages_for(reserve_tokens), pages_for(tokens));
        // Shared pages need no new page. All other pages of the reservation must be admissible now.
        const int64_t need = reserve_pages - full;
        const int s = free_slot();
        if (s < 0 || need > pages_admissible()) {
            c_.rejected++;
            return -1;
        }
        Stream st;
        st.open = true;
        st.reserve_pages = reserve_pages;
        st.tokens = tokens;
        for (int64_t i = 0; i < full; ++i) {
            const int32_t p = from.pages[static_cast<size_t>(i)];
            if (++refs_[static_cast<size_t>(p)] == 2) c_.pages_shared++;
            st.pages.push_back(p);
            c_.shared_page_refs++;
        }
        if (tail > 0) {
            const int32_t np = take();
            if (copy) *copy = PageCopy{from.pages[static_cast<size_t>(full)], np, tail};
            c_.copy_pages++;
            st.pages.push_back(np);
        }
        c_.pages_promised += promise(st);
        c_.tokens += tokens;
        c_.streams_open++;
        c_.admitted++;
        c_.forks++;
        streams_[static_cast<size_t>(s)] = std::move(st);
        return s;
    }

    // Consistency check of all counters against the tables (tests and debug builds).
    bool check() const {
        std::vector<int> refs(refs_.size(), 0);
        int64_t promised = 0, tokens = 0;
        int open = 0;
        for (const Stream& st : streams_) {
            if (!st.open) {
                if (!st.pages.empty() || st.tokens != 0) return false;
                continue;
            }
            ++open;
            tokens += st.tokens;
            promised += promise(st);
            if (static_cast<int64_t>(st.pages.size()) != pages_for(st.tokens)) return false;
            for (int32_t p : st.pages) refs[static_cast<size_t>(p)]++;
        }
        int64_t shared = 0, used = 0;
        for (size_t p = 0; p < refs.size(); ++p) {
            if (refs[p] != refs_[p]) return false;
            shared += refs[p] > 1 ? 1 : 0;
            used += refs[p] > 0 ? 1 : 0;
        }
        std::vector<char> is_free(refs_.size(), 0);
        for (int32_t p : free_) {
            if (refs_[static_cast<size_t>(p)] != 0 || is_free[static_cast<size_t>(p)]) return false;
            is_free[static_cast<size_t>(p)] = 1;
        }
        return used + static_cast<int64_t>(free_.size()) == c_.pages_total && static_cast<int64_t>(free_.size()) == c_.pages_free &&
               shared == c_.pages_shared && promised == c_.pages_promised && tokens == c_.tokens && open == c_.streams_open &&
               c_.pages_promised <= c_.pages_free && c_.page_allocs - c_.page_frees == static_cast<uint64_t>(used);
    }

private:
    struct Stream {
        bool open = false;
        int64_t tokens = 0;
        int64_t reserve_pages = 0;
        std::vector<int32_t> pages;
    };

    static size_t checked_pages(int64_t pages, int64_t page_tokens, int max_streams) {
        if (pages < 1 || pages > INT32_MAX || page_tokens < 1 || max_streams < 1) throw std::invalid_argument("KvPool: bad size");
        return static_cast<size_t>(pages);
    }
    const Stream& stream(int s) const {
        if (!is_open(s)) throw std::invalid_argument("KvPool: stream is not open");
        return streams_[static_cast<size_t>(s)];
    }
    Stream& stream(int s) {
        if (!is_open(s)) throw std::invalid_argument("KvPool: stream is not open");
        return streams_[static_cast<size_t>(s)];
    }
    // Pages of the reservation that the stream does not hold.
    static int64_t promise(const Stream& st) {
        const int64_t held = static_cast<int64_t>(st.pages.size());
        return st.reserve_pages > held ? st.reserve_pages - held : 0;
    }
    bool has_free_slot() const {
        for (const Stream& st : streams_)
            if (!st.open) return true;
        return false;
    }
    int free_slot() const {
        for (size_t i = 0; i < streams_.size(); ++i)
            if (!streams_[i].open) return static_cast<int>(i);
        return -1;
    }
    int32_t take() {
        if (free_.empty()) throw std::logic_error("KvPool: no free page (admission rule broken)");
        const int32_t p = free_.back();
        free_.pop_back();
        refs_[static_cast<size_t>(p)] = 1;
        c_.pages_free--;
        c_.page_allocs++;
        c_.pages_used_peak = std::max(c_.pages_used_peak, c_.pages_total - c_.pages_free);
        return p;
    }
    void unref(int32_t p) {
        int& r = refs_[static_cast<size_t>(p)];
        if (r == 2) c_.pages_shared--;
        if (--r == 0) {
            free_.push_back(p);
            c_.pages_free++;
            c_.page_frees++;
        }
    }

    int64_t page_tokens_;
    std::vector<int> refs_;
    std::vector<int32_t> free_;
    std::vector<Stream> streams_;
    KvPoolCounters c_;
};

}  // namespace mx
