#include "sched/scheduler.hpp"

#include <algorithm>
#include <stdexcept>

namespace mx {

namespace {
// The stored first token of a parked stream is valid for a request only when both have no penalties and are
// both greedy, or both sampled with the same parameters and seed (the first token is the sample of index 0).
bool same_first(const SamplingParams& a, const SamplingParams& b) {   // A4 hook (was: both plain greedy)
    if (a.has_penalties() || b.has_penalties() || a.greedy() != b.greedy()) return false;
    return a.greedy() || (a.temperature == b.temperature && a.top_p == b.top_p && a.top_k == b.top_k && a.min_p == b.min_p && a.seed == b.seed);
}

int64_t timed_sum(const SchedCounters& c) {
    return c.ns_intake + c.ns_cancel + c.ns_admit + c.ns_prefill + c.ns_decode + c.ns_emit;
}
}  // namespace

void SchedConfig::validate() const {
    if (max_streams < 1 || max_streams > kMaxStreams) throw std::invalid_argument("max_streams must be in 1..64");
    if (chunk_tokens < 1) throw std::invalid_argument("chunk_tokens must be >= 1");
    if (chunks_per_step < 1) throw std::invalid_argument("chunks_per_step must be >= 1");
    if (max_queue < 0) throw std::invalid_argument("max_queue must be >= 0");
    if (max_new_per_row < 1) throw std::invalid_argument("max_new_per_row must be >= 1");
    if (prefix_extend && !prefix_cache) throw std::invalid_argument("prefix_extend needs prefix_cache");
    if (first_burst < 0) throw std::invalid_argument("first_burst must be >= 0");
    if (chunk_tokens_idle != 0 && chunk_tokens_idle <= chunk_tokens) throw std::invalid_argument("chunk_tokens_idle must be 0 or above chunk_tokens");   // S1 hook
}

const char* finish_reason_name(FinishReason r) {
    switch (r) {
        case FinishReason::Length: return "length";
        case FinishReason::Stop: return "stop";
        case FinishReason::Cancelled: return "cancelled";
        case FinishReason::Error: return "error";
    }
    return "unknown";
}

Scheduler::Scheduler(SchedConfig cfg, Engine& engine, KvPool& pool)
    : cfg_(cfg), engine_(engine), pool_(pool), t0_(std::chrono::steady_clock::now()) {
    cfg_.validate();
    slots_.resize(static_cast<size_t>(cfg_.max_streams));
    parked_.resize(static_cast<size_t>(cfg_.max_streams));
    lost_.assign(static_cast<size_t>(cfg_.max_streams), 0);
    c_.kv_total = c_.kv_free = pool_.tokens_total();
    shared_ = c_;
}

Scheduler::~Scheduler() { stop(); }

int64_t Scheduler::now_ns() const {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0_).count();
}

Scheduler::Submit Scheduler::submit(std::shared_ptr<StreamRequest> r) {
    if (!r || r->prompt.empty() || r->max_tokens < 1) return Submit::BadRequest;
    const int64_t need = static_cast<int64_t>(r->prompt.size()) + r->max_tokens;
    std::lock_guard<std::mutex> lk(mu_);
    if (stopping_) return Submit::Stopped;
    if (need > pool_.tokens_total()) {
        ++shared_.refused;
        return Submit::TooLarge;
    }
    if (static_cast<int64_t>(inbox_.size()) + shared_.queued >= cfg_.max_queue) {
        ++shared_.refused;
        return Submit::QueueFull;
    }
    inbox_.emplace_back(std::move(r), now_ns());
    ++shared_.submitted;
    cv_.notify_one();
    return Submit::Ok;
}

void Scheduler::evict(int slot) {
    engine_.release(slot);
    pool_.release(slot);
    parked_[static_cast<size_t>(slot)] = Parked{};
    ++c_.cache_evictions;
}

void Scheduler::lose(int slot) {
    // A throw of Engine::rewind can leave the slot half rewound (review R6-N1: a failed unmap, or a broken pool
    // order). Its engine state is unknown, so the slot is not used again (one slot less until the restart). The
    // engine and pool releases are tried; a second throw is dropped. Only the request at the queue head is
    // affected: it runs as a cache miss on another slot. Before this, the throw left step() and every active
    // stream ended with an error, in every step again.
    try {
        engine_.release(slot);
    } catch (const std::exception&) {
    }
    try {
        pool_.release(slot);
    } catch (const std::exception&) {
    }
    parked_[static_cast<size_t>(slot)] = Parked{};
    lost_[static_cast<size_t>(slot)] = 1;
    ++c_.slots_lost;
}

int Scheduler::oldest_parked() const {
    int best = -1;
    for (size_t i = 0; i < parked_.size(); ++i)
        if (parked_[i].valid && !slots_[i].req && (best < 0 || parked_[i].seq < parked_[static_cast<size_t>(best)].seq))
            best = static_cast<int>(i);
    return best;
}

void Scheduler::finish(Active& a, FinishReason why, const std::string& err) {
    if (cfg_.prefix_cache && a.checkpointed && why != FinishReason::Error) {
        // Park: the engine state and the pool promise of the slot stay for a request with the same prompt.
        Parked& p = parked_[static_cast<size_t>(a.slot)];
        p.valid = true;
        p.prompt = a.req->prompt;
        p.sp = a.req->sp;
        p.first = a.first;
        p.seq = park_seq_++;
        ++c_.cache_parks;
    } else {
        engine_.release(a.slot);
        pool_.release(a.slot);
    }
    a.times.finish = now_ns();
    switch (why) {
        case FinishReason::Length: ++c_.finished_length; break;
        case FinishReason::Stop: ++c_.finished_stop; break;
        case FinishReason::Cancelled: ++c_.cancelled; break;
        case FinishReason::Error: ++c_.errors; break;
    }
    FinishInfo fi;
    fi.reason = why;
    fi.prompt_tokens = static_cast<int64_t>(a.req->prompt.size());
    fi.completion_tokens = a.generated;
    fi.cached_tokens = a.cached;
    fi.times = a.times;
    fi.error = err;
    auto req = std::move(a.req);
    a = Active{};
    if (req->on_finish) req->on_finish(fi);
}

bool Scheduler::deliver(Active& a, int32_t tok) {
    ++a.generated;
    a.last = tok;
    if (a.generated == 1) a.times.first_token = now_ns();
    const bool go_on = a.req->on_token ? a.req->on_token(tok) : true;
    if (!go_on) {
        finish(a, FinishReason::Stop);
        return false;
    }
    if (a.generated >= a.req->max_tokens) {
        finish(a, FinishReason::Length);
        return false;
    }
    return true;
}

bool Scheduler::step() {
    using Clk = std::chrono::steady_clock;
    const auto t_step = Clk::now();
    auto lap = [](Clk::time_point& t) {
        const auto n = Clk::now();
        const int64_t d = std::chrono::duration_cast<std::chrono::nanoseconds>(n - t).count();
        t = n;
        return d;
    };
    Clk::time_point t = t_step;
    const int64_t timed_before = timed_sum(c_);
    int64_t emit_ns = 0;
    bool work = false;

    // 1. Intake.
    {
        std::lock_guard<std::mutex> lk(mu_);
        c_.submitted = shared_.submitted;
        c_.refused = shared_.refused;
        while (!inbox_.empty()) {
            queue_.push_back(std::move(inbox_.front()));
            inbox_.pop_front();
            work = true;
        }
    }
    c_.queue_peak = std::max<int64_t>(c_.queue_peak, static_cast<int64_t>(queue_.size()));
    c_.ns_intake += lap(t);

    // 2. Cancel.
    for (auto it = queue_.begin(); it != queue_.end();) {
        if (it->first->cancel.load()) {
            auto req = it->first;
            FinishInfo fi;
            fi.reason = FinishReason::Cancelled;
            fi.prompt_tokens = static_cast<int64_t>(req->prompt.size());
            fi.times.submit = it->second;
            fi.times.finish = now_ns();
            it = queue_.erase(it);
            ++c_.cancelled;
            if (req->on_finish) req->on_finish(fi);
            work = true;
        } else {
            ++it;
        }
    }
    for (auto& a : slots_)
        if (a.req && a.req->cancel.load()) {
            finish(a, FinishReason::Cancelled);
            work = true;
        }
    c_.ns_cancel += lap(t);

    // 3. Admission (FIFO, no overtaking).
    while (!queue_.empty()) {
        auto& head = queue_.front();
        const int64_t need = static_cast<int64_t>(head.first->prompt.size()) + head.first->max_tokens;
        int slot = -1;
        bool hit = false, extend = false;
        int32_t hit_first = -1;   // exact hit: the first token of this request
        if (cfg_.prefix_cache) {
            // Prefix cache: a parked slot with the same prompt and a first token for the sampling rule of this
            // request (the stored one for an equal rule; else Engine::first_token, which draws it from the kept
            // logit row as a cold prefill does: any rule and seed, worker A6); else (prefix_extend) the parked slot
            // with the longest prompt that is a prefix of this prompt.
            const std::vector<int32_t>& pr = head.first->prompt;
            int ext = -1;
            size_t ext_len = 0;
            for (size_t i = 0; i < parked_.size() && slot < 0; ++i) {
                if (!parked_[i].valid || slots_[i].req) continue;
                const std::vector<int32_t>& pp = parked_[i].prompt;
                if (pp == pr) {
                    const int32_t f = same_first(parked_[i].sp, head.first->sp) ? parked_[i].first
                                                                                : engine_.first_token(static_cast<int>(i), head.first->sp);
                    if (f >= 0) {
                        slot = static_cast<int>(i);
                        hit_first = f;
                        continue;
                    }
                }
                if (cfg_.prefix_extend && pp.size() < pr.size() && pp.size() > ext_len && std::equal(pp.begin(), pp.end(), pr.begin())) {
                    ext = static_cast<int>(i);
                    ext_len = pp.size();
                }
            }
            if (slot < 0 && ext >= 0) {
                slot = ext;
                extend = true;
            }
            if (slot >= 0) {
                int r = 0;   // 1: rewound; 0: refused (evict); -1: threw (lose)
                try {
                    r = pool_.resize(slot, need) && engine_.rewind(slot, need) ? 1 : 0;
                } catch (const std::exception&) {
                    r = -1;
                }
                if (r == 1) {
                    hit = true;
                } else {
                    if (r < 0) lose(slot);
                    else evict(slot);
                    slot = -1;
                    extend = false;
                }
            }
        }
        if (!hit) {
            // The lowest free slot that is not parked; when there is none, the oldest parked slot is released.
            for (size_t i = 0; i < slots_.size() && slot < 0; ++i)
                if (!slots_[i].req && !parked_[i].valid && !lost_[i]) slot = static_cast<int>(i);
            if (slot < 0) {
                slot = oldest_parked();
                if (slot < 0) {
                    if (std::count(lost_.begin(), lost_.end(), 1) == static_cast<long>(lost_.size())) {
                        // Every slot is lost (review R7-N5): no slot can come free, so the head ends with an error
                        // instead of waiting forever; the requests behind it follow in this loop.
                        auto req = std::move(head.first);
                        const int64_t submitted = head.second;
                        queue_.pop_front();
                        ++c_.errors;
                        work = true;
                        FinishInfo fi;
                        fi.reason = FinishReason::Error;
                        fi.prompt_tokens = static_cast<int64_t>(req->prompt.size());
                        fi.times.submit = submitted;
                        fi.times.finish = now_ns();
                        fi.error = "no usable slot: every slot was taken out of use after an engine fault";
                        if (req->on_finish) req->on_finish(fi);
                        continue;
                    }
                    break;
                }
                evict(slot);
            }
            bool ok = pool_.reserve(slot, need);
            while (!ok) {
                const int victim = oldest_parked();   // parked slots hold pool tokens: release them, oldest first
                if (victim < 0) break;
                evict(victim);
                ok = pool_.reserve(slot, need);
            }
            if (!ok) {
                ++c_.admit_waits;
                break;
            }
        }
        Active& a = slots_[static_cast<size_t>(slot)];
        a.req = std::move(head.first);
        a.slot = slot;
        a.admit_seq = seq_++;
        a.times.submit = head.second;
        a.times.admit = now_ns();
        queue_.pop_front();
        ++c_.admitted;
        work = true;
        if (hit && extend) {
            // The slot is at the end of the parked prompt: prefill the new tokens only (step 4).
            Parked& p = parked_[static_cast<size_t>(slot)];
            a.prefilled = a.cached = static_cast<int64_t>(p.prompt.size());
            p = Parked{};
            ++c_.cache_hits;
            c_.cache_hit_tokens += a.cached;
        } else if (hit) {
            Parked& p = parked_[static_cast<size_t>(slot)];
            a.prefilled = a.cached = static_cast<int64_t>(a.req->prompt.size());
            a.decoding = a.checkpointed = true;
            a.first = hit_first;
            p = Parked{};
            ++c_.cache_hits;
            c_.cache_hit_tokens += a.cached;
            (void)deliver(a, a.first);   // the first token of the stream, with no engine work
        }
    }
    c_.ns_admit += lap(t);

    // 4. Prefill chunks, oldest admitted stream first.
    int chunk_budget = cfg_.chunks_per_step;
    if (cfg_.first_burst > 0)
        for (const auto& a : slots_)
            if (a.req && a.decoding && a.generated < cfg_.first_burst) chunk_budget = 1;
    for (int k = 0; k < chunk_budget; ++k) {
        Active* p = nullptr;
        for (auto& a : slots_)
            if (a.req && !a.decoding && (!p || a.admit_seq < p->admit_seq)) p = &a;
        if (!p) break;
        const int64_t total = static_cast<int64_t>(p->req->prompt.size());
        // S1 hook begin (prefill node S1): the larger chunk while no stream decodes.
        bool any_decoding = false;
        for (const auto& a : slots_) any_decoding = any_decoding || (a.req && a.decoding);
        any_decoding = any_decoding && !cfg_.chunk_idle_busy;
        // The chunk fits in the chunks that this step has left, so the tokens of a step do not grow.
        const int64_t limit = std::min<int64_t>(prefill_chunk_limit(cfg_.chunk_tokens, cfg_.chunk_tokens_idle, any_decoding),
                                                static_cast<int64_t>(chunk_budget - k) * cfg_.chunk_tokens);
        const int n = static_cast<int>(std::min<int64_t>(limit, total - p->prefilled));
        k += prefill_chunk_cost(n, cfg_.chunk_tokens) - 1;
        // S1 hook end
        PrefillChunk ch;
        ch.slot = p->slot;
        ch.ids = p->req->prompt.data() + p->prefilled;
        ch.n = n;
        ch.pos0 = p->prefilled;
        ch.last = p->prefilled + n == total;
        ch.sp = &p->req->sp;
        ch.sample_salt = 0;
        int32_t tok = -1;
        try {
            tok = engine_.prefill_chunk(ch);
            if (ch.last && cfg_.prefix_cache) p->checkpointed = engine_.checkpoint(p->slot);   // A4 hook: every request
        } catch (const std::exception& e) {
            c_.ns_prefill += lap(t);
            finish(*p, FinishReason::Error, e.what());
            work = true;
            continue;
        }
        p->prefilled += n;
        ++c_.prefill_chunks;
        c_.prefill_tokens += n;
        // S1 hook (prefill node S1)
        if (n > cfg_.chunk_tokens) {
            ++c_.prefill_idle_chunks;
            c_.prefill_idle_tokens += n;
        } else if (cfg_.chunk_tokens_idle > cfg_.chunk_tokens && any_decoding && total - (p->prefilled - n) > cfg_.chunk_tokens) {
            ++c_.prefill_busy_chunks;
        }
        work = true;
        c_.ns_prefill += lap(t);
        if (ch.last) {
            p->decoding = true;
            p->first = tok;
            (void)deliver(*p, tok);
            emit_ns += lap(t);
            if (cfg_.first_burst > 0) break;  // the round of this step gives the stream its next token now
        }
    }

    // 5. Decode round.
    std::vector<DecodeRow> rows;
    std::vector<Active*> owners;
    for (auto& a : slots_)
        if (a.req && a.decoding) {
            DecodeRow r;
            r.slot = a.slot;
            r.token = a.last;
            r.pos = a.req->prompt.size() + a.generated - 1;
            r.sp = &a.req->sp;
            r.sample_salt = static_cast<uint64_t>(a.generated);
            r.max_new = static_cast<int>(std::min<int64_t>(cfg_.max_new_per_row, a.req->max_tokens - a.generated));
            rows.push_back(r);
            owners.push_back(&a);
        }
    if (!rows.empty()) {
        std::vector<std::vector<int32_t>> out;
        bool ok = true;
        std::string err;
        try {
            engine_.decode_round(rows, out);
            if (out.size() != rows.size()) throw std::runtime_error("decode_round: wrong output count");
        } catch (const std::exception& e) {
            ok = false;
            err = e.what();
        }
        c_.ns_decode += lap(t);
        ++c_.rounds;
        c_.rows += static_cast<int64_t>(rows.size());
        ++c_.rows_hist[std::min<size_t>(rows.size(), kMaxStreams)];
        for (size_t i = 0; i < rows.size(); ++i) {
            Active& a = *owners[i];
            if (!ok || out[i].empty()) {
                finish(a, FinishReason::Error, ok ? "decode_round: no token for a row" : err);
                continue;
            }
            for (int32_t tok : out[i]) {
                ++c_.decode_tokens;
                if (!deliver(a, tok)) break;
            }
        }
        work = true;
        emit_ns += lap(t);
    }
    c_.ns_emit += emit_ns;

    ++c_.steps;
    int64_t active = 0, pre = 0, dec = 0, parked = 0;
    for (size_t i = 0; i < parked_.size(); ++i) parked += parked_[i].valid && !slots_[i].req;
    c_.parked = parked;
    for (const auto& a : slots_)
        if (a.req) {
            ++active;
            (a.decoding ? dec : pre) += 1;
        }
    c_.active_peak = std::max(c_.active_peak, active);
    c_.queued = static_cast<int64_t>(queue_.size());
    c_.prefilling = pre;
    c_.decoding = dec;
    c_.kv_free = pool_.tokens_free();
    c_.kv_total = pool_.tokens_total();
    const int64_t step_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clk::now() - t_step).count();
    const int64_t timed = timed_sum(c_) - timed_before;
    c_.ns_other += step_ns - timed;  // time of this step outside the timed phases (bookkeeping, gauges)
    publish();
    return work;
}

void Scheduler::fail_active(const std::string& err) {
    for (auto& a : slots_)
        if (a.req) {
            a.checkpointed = false;   // released, not parked
            try {
                finish(a, FinishReason::Error, err);
            } catch (const std::exception&) {
                // finish() has released the slot before the callback; a second fault of the callback is dropped
            }
        }
    c_.decoding = c_.prefilling = 0;
    c_.kv_free = pool_.tokens_free();
    publish();
}

void Scheduler::publish() {
    std::lock_guard<std::mutex> lk(mu_);
    const int64_t submitted = shared_.submitted, refused = shared_.refused, idle = shared_.ns_idle;
    shared_ = c_;
    shared_.submitted = submitted;
    shared_.refused = refused;
    shared_.ns_idle = idle;
}

SchedCounters Scheduler::counters() const {
    std::lock_guard<std::mutex> lk(mu_);
    return shared_;
}

void Scheduler::start() {
    if (th_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stopping_ = false;
    }
    th_ = std::thread([this]() {
        for (;;) {
            bool busy = false;
            try {
                busy = step();
            } catch (const std::exception& e) {
                // A callback threw in the middle of a step: a stream can have lost tokens that the engine made, so
                // its engine state (position, last token) no longer matches. Every active stream ends with an error.
                fail_active(std::string("scheduler step failed: ") + e.what());
                busy = true;
            }
            std::unique_lock<std::mutex> lk(mu_);
            if (stopping_) break;
            if (!busy && inbox_.empty()) {
                // Idle: nothing admitted can run. Wake on a new request, on stop, or every 20 ms to look at the
                // cancel flags of queued requests.
                const auto w0 = std::chrono::steady_clock::now();
                cv_.wait_for(lk, std::chrono::milliseconds(20), [this]() { return stopping_ || !inbox_.empty(); });
                shared_.ns_idle +=
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - w0).count();
                if (stopping_) break;
            }
        }
        // Stop: every request ends as Cancelled.
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (!inbox_.empty()) {
                queue_.push_back(std::move(inbox_.front()));
                inbox_.pop_front();
            }
        }
        for (auto& q : queue_) q.first->cancel.store(true);
        for (auto& a : slots_)
            if (a.req) a.req->cancel.store(true);
        step();
    });
}

void Scheduler::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    // The scheduler thread has ended: the parked slots go back to the engine and the pool.
    for (size_t i = 0; i < parked_.size(); ++i)
        if (parked_[i].valid && !slots_[i].req) evict(static_cast<int>(i));
}

}  // namespace mx
