// Scheduler rules with the deterministic fake engine: admission against the pool, FIFO queue without
// overtaking, slots, prefill chunks interleaved with decode rounds, round composition, join and leave, cancel,
// stop, multi-token rows, engine errors, counters and timers, and the threaded loop.
#include <atomic>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mini_test.hpp"
#include "sched/fake_engine.hpp"
#include "sched/scheduler.hpp"

using namespace mx;

namespace {

FakeEngineConfig fake_cfg(int slots) {
    FakeEngineConfig c;
    c.slots = slots;
    c.text_ids = {11, 22, 33, 44, 55, 66, 77};
    return c;
}

struct Probe {
    std::vector<int32_t> toks;
    std::atomic<bool> finished{false};  // set by the scheduler thread in the threaded test
    FinishInfo fi;
    int stop_after = 0;  // > 0: on_token returns false at this token count
};

std::shared_ptr<StreamRequest> req(Probe& p, int prompt_len, int max_tokens, int32_t base = 1) {
    auto r = std::make_shared<StreamRequest>();
    for (int i = 0; i < prompt_len; ++i) r->prompt.push_back(base + i);
    r->max_tokens = max_tokens;
    r->on_token = [&p](int32_t t) {
        p.toks.push_back(t);
        return !(p.stop_after > 0 && static_cast<int>(p.toks.size()) >= p.stop_after);
    };
    r->on_finish = [&p](const FinishInfo& fi) {
        p.finished = true;
        p.fi = fi;
    };
    return r;
}

std::vector<int32_t> prompt_of(int len, int32_t base = 1) {
    std::vector<int32_t> v;
    for (int i = 0; i < len; ++i) v.push_back(base + i);
    return v;
}

class ThrowingEngine : public FakeEngine {
public:
    using FakeEngine::FakeEngine;
    int throw_slot = -1;
    int32_t prefill_chunk(const PrefillChunk& c) override {
        if (c.slot == throw_slot) throw std::runtime_error("device fault");
        return FakeEngine::prefill_chunk(c);
    }
};

}  // namespace

int main() {
    // Configuration.
    {
        SchedConfig c;
        c.max_streams = 0;
        CHECK_THROWS(c.validate());
        c.max_streams = kMaxStreams + 1;
        CHECK_THROWS(c.validate());
        c.max_streams = 16;
        c.chunk_tokens = 0;
        CHECK_THROWS(c.validate());
        c.chunk_tokens = 1;
        c.chunks_per_step = 0;
        CHECK_THROWS(c.validate());
        c.chunks_per_step = 1;
        c.validate();
        CHECK(std::string(finish_reason_name(FinishReason::Cancelled)) == "cancelled");
        CHECK_THROWS(CountingKvPool(0));
    }

    // One stream: chunks 4, 4, 2 back to back (no decode yet), first token with the last chunk, then rounds.
    {
        SchedConfig sc;
        sc.max_streams = 1;
        sc.chunk_tokens = 4;
        FakeEngine eng(fake_cfg(1));
        CountingKvPool pool(1000);
        Scheduler s(sc, eng, pool);
        Probe p;
        CHECK(s.submit(req(p, 10, 5)) == Scheduler::Submit::Ok);
        CHECK(s.step());  // chunk 1
        CHECK(eng.chunks == 1 && eng.rounds == 0 && p.toks.empty());
        CHECK(pool.tokens_free() == 1000 - 15);
        s.step();         // chunk 2
        s.step();         // chunk 3 (last): first token, and the stream joins this step's round
        CHECK(eng.chunks == 3 && eng.prefill_tokens == 10);
        CHECK(p.toks.size() == 2 && eng.rounds == 1);
        while (!p.finished) s.step();
        CHECK(p.fi.reason == FinishReason::Length);
        CHECK(p.fi.completion_tokens == 5 && p.fi.prompt_tokens == 10);
        CHECK(p.toks == eng.expected_output(prompt_of(10), 5));
        CHECK(pool.tokens_free() == 1000);
        CHECK(eng.releases == 1 && !eng.slot_in_use(0));
        CHECK(!s.step());  // nothing to do
        const auto c = s.counters();
        CHECK(c.prefill_chunks == 3 && c.prefill_tokens == 10 && c.rounds == 4 && c.decode_tokens == 4);
        CHECK(c.admitted == 1 && c.finished_length == 1 && c.submitted == 1);
        CHECK(c.ns_other >= 0 && c.ns_decode >= 0 && c.ns_prefill >= 0);
        CHECK(p.fi.times.submit <= p.fi.times.admit && p.fi.times.admit <= p.fi.times.first_token &&
              p.fi.times.first_token <= p.fi.times.finish);
    }

    // Interleave: while A decodes, each step runs P chunks of B and one round of A.
    for (int P : {1, 2}) {
        SchedConfig sc;
        sc.max_streams = 4;
        sc.chunk_tokens = 4;
        sc.chunks_per_step = P;
        FakeEngine eng(fake_cfg(4));
        CountingKvPool pool(1000);
        Scheduler s(sc, eng, pool);
        Probe a, b;
        s.submit(req(a, 3, 100));
        s.step();  // A: one chunk (last), first token, first round
        CHECK(a.toks.size() == 2 && eng.rounds == 1);
        s.submit(req(b, 16, 3, 100));
        const int64_t r0 = eng.rounds, c0 = eng.chunks;
        s.step();
        CHECK(eng.chunks - c0 == P);
        CHECK(eng.rounds - r0 == 1);
        const int steps_needed = (4 + P - 1) / P;  // 16 tokens in chunks of 4
        for (int k = 1; k < steps_needed; ++k) s.step();
        CHECK(eng.chunks - c0 == 4);
        CHECK(eng.rounds - r0 == steps_needed);
        CHECK(!b.toks.empty());  // B joined the round of the step with its last chunk
        CHECK(s.counters().rows_hist[2] >= 1);
    }

    // Admission against the pool: FIFO, the head waits, no overtaking by a smaller request.
    {
        SchedConfig sc;
        sc.max_streams = 4;
        sc.chunk_tokens = 64;
        FakeEngine eng(fake_cfg(4));
        CountingKvPool pool(100);
        Scheduler s(sc, eng, pool);
        Probe a, b, c;
        s.submit(req(a, 10, 50));  // needs 60
        s.submit(req(b, 10, 50));  // needs 60: waits
        s.submit(req(c, 2, 3));    // needs 5: fits, but stays behind b
        s.step();
        auto k = s.counters();
        CHECK(k.admitted == 1 && k.queued == 2 && k.admit_waits >= 1);
        CHECK(c.toks.empty());
        while (!a.finished) s.step();
        s.step();
        k = s.counters();
        CHECK(k.admitted == 3);  // b and then c in the same step
        while (!b.finished || !c.finished) s.step();
        CHECK(b.fi.times.admit >= a.fi.times.finish);
        CHECK(c.fi.times.admit >= b.fi.times.admit);
        CHECK(pool.tokens_free() == 100);
    }

    // Slots: N = 2, the third request waits for a slot; the lowest free slot is used.
    {
        SchedConfig sc;
        sc.max_streams = 2;
        FakeEngine eng(fake_cfg(2));
        CountingKvPool pool(10000);
        Scheduler s(sc, eng, pool);
        Probe a, b, c;
        s.submit(req(a, 4, 2));
        s.submit(req(b, 4, 50));
        s.submit(req(c, 4, 50));
        s.step();
        CHECK(s.counters().admitted == 2 && s.counters().queued == 1);
        s.step();  // one chunk per step: b's prefill runs in the second step
        CHECK(eng.slot_in_use(1));
        while (!a.finished) s.step();
        s.step();
        CHECK(s.counters().admitted == 3);
        CHECK(eng.slot_in_use(0));  // c took slot 0 again
        while (!b.finished || !c.finished) s.step();
        CHECK(s.counters().active_peak == 2);
    }

    // Refusals at submit.
    {
        SchedConfig sc;
        sc.max_streams = 1;
        sc.max_queue = 1;
        FakeEngine eng(fake_cfg(1));
        CountingKvPool pool(50);
        Scheduler s(sc, eng, pool);
        Probe a, b, c;
        CHECK(s.submit(req(c, 40, 11)) == Scheduler::Submit::TooLarge);
        CHECK(s.submit(req(a, 4, 4)) == Scheduler::Submit::Ok);
        CHECK(s.submit(req(b, 4, 4)) == Scheduler::Submit::QueueFull);
        CHECK(s.submit(nullptr) == Scheduler::Submit::BadRequest);
        auto z = req(b, 0, 4);
        CHECK(s.submit(z) == Scheduler::Submit::BadRequest);
        CHECK(s.counters().refused == 2);
    }

    // Cancel: an active stream and a queued one.
    {
        SchedConfig sc;
        sc.max_streams = 1;
        FakeEngine eng(fake_cfg(1));
        CountingKvPool pool(1000);
        Scheduler s(sc, eng, pool);
        Probe a, b;
        auto ra = req(a, 4, 100);
        auto rb = req(b, 4, 100);
        s.submit(ra);
        s.submit(rb);
        s.step();
        s.step();
        CHECK(!a.toks.empty());
        rb->cancel.store(true);
        ra->cancel.store(true);
        const size_t before = a.toks.size();
        s.step();
        CHECK(a.finished && a.fi.reason == FinishReason::Cancelled);
        CHECK(b.finished && b.fi.reason == FinishReason::Cancelled && b.toks.empty());
        CHECK(a.toks.size() == before);
        CHECK(pool.tokens_free() == 1000 && !eng.slot_in_use(0));
        CHECK(s.counters().cancelled == 2 && s.counters().admitted == 1);
    }

    // Stop from the callback (stop string or eos in the HTTP layer).
    {
        SchedConfig sc;
        FakeEngine eng(fake_cfg(16));
        CountingKvPool pool(1000);
        Scheduler s(sc, eng, pool);
        Probe a;
        a.stop_after = 3;
        s.submit(req(a, 4, 100));
        while (!a.finished) s.step();
        CHECK(a.fi.reason == FinishReason::Stop && a.toks.size() == 3 && a.fi.completion_tokens == 3);
        CHECK(s.counters().finished_stop == 1);
    }

    // Round composition at N = 16 and join/leave: outputs do not depend on the other streams.
    {
        SchedConfig sc;
        sc.max_streams = 16;
        sc.chunk_tokens = 8;
        FakeEngine eng(fake_cfg(16));
        CountingKvPool pool(100000);
        Scheduler s(sc, eng, pool);
        std::vector<Probe> p(40);
        std::vector<std::shared_ptr<StreamRequest>> rs;
        for (int i = 0; i < 40; ++i) {
            rs.push_back(req(p[static_cast<size_t>(i)], 5 + (i % 7) * 3, 40 + (i * 5) % 23, 1000 * i));
            CHECK(s.submit(rs.back()) == Scheduler::Submit::Ok);
        }
        int guard = 0;
        bool all = false;
        while (!all && guard++ < 100000) {
            s.step();
            all = true;
            for (auto& x : p) all = all && x.finished;
        }
        CHECK(all);
        for (int i = 0; i < 40; ++i) {
            const auto& x = p[static_cast<size_t>(i)];
            CHECK(x.fi.reason == FinishReason::Length);
            CHECK(x.toks == eng.expected_output(prompt_of(5 + (i % 7) * 3, 1000 * i), 40 + (i * 5) % 23));
        }
        const auto c = s.counters();
        CHECK(c.active_peak == 16);
        CHECK(c.rows_hist[16] > 0);
        CHECK(c.rows == eng.rows_total && c.rounds == eng.rounds);
        CHECK(pool.tokens_free() == 100000);
    }

    // Rows that give more than one token (speculative decode): max_tokens is kept exactly.
    {
        SchedConfig sc;
        sc.max_new_per_row = 3;
        auto fc = fake_cfg(16);
        fc.max_new_per_row = 3;
        FakeEngine eng(fc);
        CountingKvPool pool(1000);
        Scheduler s(sc, eng, pool);
        Probe a;
        s.submit(req(a, 4, 8));
        while (!a.finished) s.step();
        CHECK(a.toks.size() == 8 && a.toks == eng.expected_output(prompt_of(4), 8));
        CHECK(eng.rounds == 3);  // 1 token from the prefill, then rows of 3, 3 and 1
    }

    // Engine error in prefill: that stream ends with Error; the other goes on.
    {
        SchedConfig sc;
        sc.max_streams = 2;
        ThrowingEngine eng(fake_cfg(2));
        eng.throw_slot = 1;
        CountingKvPool pool(1000);
        Scheduler s(sc, eng, pool);
        Probe a, b;
        s.submit(req(a, 4, 3));
        s.submit(req(b, 4, 3));
        while (!a.finished || !b.finished) s.step();
        CHECK(a.fi.reason == FinishReason::Length);
        CHECK(b.fi.reason == FinishReason::Error && b.fi.error == "device fault");
        CHECK(s.counters().errors == 1 && pool.tokens_free() == 1000);
    }

    // Threaded loop with simulated time: timers and idle time are counted; stop() cancels the rest.
    {
        SchedConfig sc;
        sc.max_streams = 8;
        sc.chunk_tokens = 16;
        auto fc = fake_cfg(8);
        fc.round_us = 1000;
        fc.prefill_us_per_token = 10;
        FakeEngine eng(fc);
        CountingKvPool pool(100000);
        Scheduler s(sc, eng, pool);
        s.start();
        std::this_thread::sleep_for(std::chrono::milliseconds(30));  // idle
        std::vector<Probe> p(8);
        for (int i = 0; i < 8; ++i) s.submit(req(p[static_cast<size_t>(i)], 40, 10, 100 * i));
        for (int w = 0; w < 500; ++w) {
            bool all = true;
            for (auto& x : p) all = all && x.finished;
            if (all) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        Probe last;
        s.submit(req(last, 4, 100000 - 10));  // still running at stop()
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        s.stop();
        const auto c = s.counters();
        for (auto& x : p) CHECK(x.finished && x.fi.reason == FinishReason::Length);
        CHECK(last.finished && last.fi.reason == FinishReason::Cancelled);
        CHECK(c.finished_length == 8);
        CHECK(c.ns_idle >= 20 * 1000000LL);
        CHECK(c.ns_decode >= c.rounds * 1000000LL);
        CHECK(c.ns_prefill >= 8 * 40 * 10000LL);
        CHECK(c.ns_other >= 0);
        CHECK(s.submit(req(last, 4, 4)) == Scheduler::Submit::Stopped);
    }
    return test_result("sched_rules");
}
