#include "sched/scheduler.hpp"

#include <algorithm>
#include <stdexcept>

namespace mx {

namespace {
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

void Scheduler::finish(Active& a, FinishReason why, const std::string& err) {
    engine_.release(a.slot);
    pool_.release(a.slot);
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
        auto free_it = std::find_if(slots_.begin(), slots_.end(), [](const Active& a) { return !a.req; });
        if (free_it == slots_.end()) break;
        auto& head = queue_.front();
        const int64_t need = static_cast<int64_t>(head.first->prompt.size()) + head.first->max_tokens;
        const int slot = static_cast<int>(free_it - slots_.begin());
        if (!pool_.reserve(slot, need)) {
            ++c_.admit_waits;
            break;
        }
        Active& a = *free_it;
        a.req = std::move(head.first);
        a.slot = slot;
        a.admit_seq = seq_++;
        a.times.submit = head.second;
        a.times.admit = now_ns();
        queue_.pop_front();
        ++c_.admitted;
        work = true;
    }
    c_.ns_admit += lap(t);

    // 4. Prefill chunks, oldest admitted stream first.
    for (int k = 0; k < cfg_.chunks_per_step; ++k) {
        Active* p = nullptr;
        for (auto& a : slots_)
            if (a.req && !a.decoding && (!p || a.admit_seq < p->admit_seq)) p = &a;
        if (!p) break;
        const int64_t total = static_cast<int64_t>(p->req->prompt.size());
        const int n = static_cast<int>(std::min<int64_t>(cfg_.chunk_tokens, total - p->prefilled));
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
        } catch (const std::exception& e) {
            c_.ns_prefill += lap(t);
            finish(*p, FinishReason::Error, e.what());
            work = true;
            continue;
        }
        p->prefilled += n;
        ++c_.prefill_chunks;
        c_.prefill_tokens += n;
        work = true;
        c_.ns_prefill += lap(t);
        if (ch.last) {
            p->decoding = true;
            (void)deliver(*p, tok);
            emit_ns += lap(t);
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
    int64_t active = 0, pre = 0, dec = 0;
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
            } catch (const std::exception&) {
                busy = false;  // a callback threw; the step state is kept and the loop goes on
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
}

}  // namespace mx
