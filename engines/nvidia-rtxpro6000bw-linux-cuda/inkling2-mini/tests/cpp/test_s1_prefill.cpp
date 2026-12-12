// Prefill node S1 (src/engine/s1_prefill.hpp, docs/idea-log-S1.md): the switches, the plan of the rows of the
// attention key scratch and of the larger prefill chunk, the counter line, and the chunk rule of the scheduler
// (src/sched/scheduler.*) with the deterministic fake engine.
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine/s1_prefill.hpp"
#include "mini_test.hpp"
#include "sched/fake_engine.hpp"
#include "sched/scheduler.hpp"

using namespace mx;

namespace {

S1Switches sw_of(const std::map<std::string, std::string>& env) {
    return read_s1_switches([&](const char* n) -> const char* {
        const auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    });
}

// The facts of the goal cell: 16 streams x 92,160 positions, verify rounds of 16 x 8 rows, chunk 2,048, attention
// definition 2 with its default kernels, the server asks for the larger chunk.
S1Facts cell() {
    S1Facts f;
    f.attn_def = 2;
    f.attn_on = true;
    f.attn3_reg = true;
    f.check = false;
    f.heads = 24;
    f.kv_heads = 8;
    f.window = 1024;
    f.local_cap = 1024;
    f.stream_ctx = 92160;
    f.max_chunk = 2048;
    f.max_round_rows = 128;
    f.idle_chunk = true;
    return f;
}

// The invariants of a plan: the scratch holds each round; when a prefill kernel can read the scratch, it holds each
// chunk that the engine takes; the work buffers hold each chunk and each round.
void check_plan(const S1Facts& f, const S1Plan& p) {
    CHECK(p.scratch_rows >= f.max_round_rows);
    CHECK(p.scratch_rows >= kAttnMinRows - 1 || p.scratch_rows == p.max_rows);
    CHECK(p.max_rows >= f.max_chunk && p.max_rows >= f.max_round_rows && p.max_rows >= p.idle_chunk);
    CHECK(p.idle_chunk == 0 || p.idle_chunk > f.max_chunk);
    CHECK((p.idle_chunk > 0) == (p.chunk_why == kS1ChunkOn));
    if (p.scratch_why != kS1Round) CHECK(p.scratch_rows == p.max_rows);
    else CHECK(p.scratch_rows < p.max_rows);
    if (p.idle_chunk > 0) CHECK(f.idle_chunk && (p.scratch_why == kS1Round || p.scratch_why == kS1WhyNoGain));
}

FakeEngineConfig fake_cfg(int slots) {
    FakeEngineConfig c;
    c.slots = slots;
    c.text_ids = {11, 22, 33, 44, 55, 66, 77};
    return c;
}

// The fake engine with a record of the rows of each prefill chunk.
class RecEngine : public FakeEngine {
public:
    using FakeEngine::FakeEngine;
    std::vector<std::pair<int, int>> rec;   // (slot, rows)
    int32_t prefill_chunk(const PrefillChunk& c) override {
        rec.emplace_back(c.slot, c.n);
        return FakeEngine::prefill_chunk(c);
    }
    std::vector<int> rows_of(int slot) const {
        std::vector<int> v;
        for (const auto& r : rec)
            if (r.first == slot) v.push_back(r.second);
        return v;
    }
};

struct Probe {
    std::vector<int32_t> toks;
    bool finished = false;
    FinishInfo fi;
};

std::shared_ptr<StreamRequest> req(Probe& p, int prompt_len, int max_tokens, int32_t base = 1) {
    auto r = std::make_shared<StreamRequest>();
    for (int i = 0; i < prompt_len; ++i) r->prompt.push_back(base + i);
    r->max_tokens = max_tokens;
    r->on_token = [&p](int32_t t) {
        p.toks.push_back(t);
        return true;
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

}  // namespace

int main() {
    // Switches.
    {
        const S1Switches d = sw_of({});
        CHECK(d.scratch && d.chunk == 4096 && kS1ChunkDefault == 4096 && d.busy);
        CHECK(sw_of({{"MX_S1_BUSY", "1"}}).busy && !sw_of({{"MX_S1_BUSY", "0"}}).busy && sw_of({{"MX_S1_BUSY", ""}}).busy);
        CHECK(sw_of({{"MX_S1_BUSY", "1"}}).scratch && sw_of({{"MX_S1_BUSY", "1"}}).chunk == 4096);
        for (const char* bad : {"2", "11", "y"}) CHECK_THROWS(sw_of({{"MX_S1_BUSY", bad}}));
        CHECK(sw_of({{"MX_S1_SCRATCH", ""}, {"MX_S1_CHUNK", ""}}).scratch && sw_of({{"MX_S1_CHUNK", ""}}).chunk == 4096);
        CHECK(!sw_of({{"MX_S1_SCRATCH", "0"}}).scratch && sw_of({{"MX_S1_SCRATCH", "0"}}).chunk == 4096);
        CHECK(sw_of({{"MX_S1_SCRATCH", "1"}}).scratch);
        for (const char* bad : {"2", "01", "x", "10", " 1", "-1"}) CHECK_THROWS(sw_of({{"MX_S1_SCRATCH", bad}}));
        CHECK(sw_of({{"MX_S1_CHUNK", "0"}}).chunk == 0 && sw_of({{"MX_S1_CHUNK", "0"}}).scratch);
        CHECK(sw_of({{"MX_S1_CHUNK", "8192"}}).chunk == 8192 && sw_of({{"MX_S1_CHUNK", "2048"}}).chunk == 2048);
        CHECK(sw_of({{"MX_S1_CHUNK", "16384"}}).chunk == kS1ChunkMax && sw_of({{"MX_S1_CHUNK", "0004096"}}).chunk == 4096);
        for (const char* bad : {"16385", "abc", "-1", "4096 ", "4k", "1e3", "99999999999999999999999", "163840"}) CHECK_THROWS(sw_of({{"MX_S1_CHUNK", bad}}));
    }

    // Names.
    {
        const char* sn[kS1WhyCount] = {"round_rows", "switch", "attn_def", "kernel", "check", "shape", "no_gain"};
        for (int i = 0; i < kS1WhyCount; ++i) CHECK(std::strcmp(s1_scratch_why_name(i), sn[i]) == 0);
        const char* cn[kS1ChunkWhyCount] = {"on", "not_asked", "switch", "scratch"};
        for (int i = 0; i < kS1ChunkWhyCount; ++i) CHECK(std::strcmp(s1_chunk_why_name(i), cn[i]) == 0);
        CHECK(std::strcmp(s1_scratch_why_name(-1), "?") == 0 && std::strcmp(s1_scratch_why_name(kS1WhyCount), "?") == 0);
        CHECK(std::strcmp(s1_chunk_why_name(-1), "?") == 0 && std::strcmp(s1_chunk_why_name(kS1ChunkWhyCount), "?") == 0);
        CHECK(kS1MinScratchRows == kAttnMinRows && kS1MinScratchRows == 32);
    }

    // Each reader of the scratch in a prefill chunk keeps the chunk rows.
    {
        const S1Switches on{};
        const S1Facts f = cell();
        CHECK(s1_scratch_why(on, f, 4096) == kS1Round && s1_scratch_why(on, f, 2048) == kS1Round);
        S1Switches off{};
        off.scratch = false;
        CHECK(s1_scratch_why(off, f, 4096) == kS1WhySwitch);
        S1Facts g = f;
        g.attn_def = 1;   // k_fast_attn2 and the two-launch kernels keep their logits in the scratch
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyAttnDef);
        g = f;
        g.attn_on = false;   // MX_REF=1 or MX_FAST_ATTN=0: k_attn_v2 runs each chunk
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyKernel);
        g = f;
        g.attn3_reg = false;   // MX_FAST_ATTN3_REG=0: k_fast_attn3
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyKernel);
        g = f;
        g.check = true;   // MX_FAST_CHECK=1: the compare run of k_attn_v2
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyCheck);
        // The order of the reasons: the switch first, then the definition, the kernel, the compare mode.
        g.attn_on = false;
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyKernel);
        g.attn_def = 1;
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyAttnDef && s1_scratch_why(off, g, 2048) == kS1WhySwitch);
        // Shapes that send a chunk of 32 rows or more to the reference kernel.
        g = f;
        g.heads = 16;
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyShape);
        g = f;
        g.kv_heads = 6;
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyShape);
        g = f;
        g.window = 0;
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyShape);
        g = f;
        g.stream_ctx = 0;
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyShape);
        CHECK(s1_scratch_why(on, f, 0) == kS1WhyShape);
        g = f;
        g.local_cap = 1022;   // the ring does not hold the window (window - 1 slots are the least)
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyShape);
        g.local_cap = 1023;
        CHECK(s1_scratch_why(on, g, 2048) == kS1Round);
        g = f;
        g.local_cap = (int64_t{1} << 30) + 1;   // k_fast_attn3r has 32-bit slots
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyShape);
        g = f;
        g.stream_ctx = int64_t{1} << 30;   // 32-bit positions
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyShape);
        g.stream_ctx = (int64_t{1} << 30) - 1;
        CHECK(s1_scratch_why(on, g, 2048) == kS1Round);
        g = f;
        g.stream_ctx = 1024;   // a stream shorter than the chunk: the chunk has at most stream_ctx rows
        CHECK(s1_scratch_why(on, g, 2048) == kS1Round);
        g.stream_ctx = 8;      // below the 16 slots that k_fast_attn3r needs
        CHECK(s1_scratch_why(on, g, 2048) == kS1WhyShape);
    }

    // The plan of the goal cell and of each switch state.
    {
        const S1Facts f = cell();
        S1Plan p = s1_plan(S1Switches{}, f);
        check_plan(f, p);
        CHECK(p.scratch_why == kS1Round && p.chunk_why == kS1ChunkOn && p.scratch_rows == 128 && p.idle_chunk == 4096 && p.max_rows == 4096);
        // Bytes of the scratch: before 2,048 rows, now 128 rows, of 24 heads x 92,160 key places x 4 B.
        CHECK(s1_scratch_bytes(2048, 24, 92160) == 18119393280LL && s1_scratch_bytes(128, 24, 92160) == 1132462080LL);
        CHECK(s1_scratch_bytes(2048, 24, 92160) - s1_scratch_bytes(p.scratch_rows, 24, 92160) == 16986931200LL);   // 15.82 GiB
        CHECK(s1_scratch_bytes(4096, 24, 92160) == 2 * 18119393280LL && s1_scratch_bytes(0, 24, 92160) == 0);

        S1Switches sw{};
        sw.chunk = 0;   // MX_S1_CHUNK=0: the small scratch stays, chunks of max_chunk rows only
        p = s1_plan(sw, f);
        check_plan(f, p);
        CHECK(p.scratch_why == kS1Round && p.chunk_why == kS1ChunkSwitch && p.scratch_rows == 128 && p.idle_chunk == 0 && p.max_rows == 2048);
        sw.chunk = 2048;   // not above the chunk of the caller
        p = s1_plan(sw, f);
        CHECK(p.chunk_why == kS1ChunkSwitch && p.idle_chunk == 0 && p.max_rows == 2048 && p.scratch_rows == 128);
        sw.chunk = 2049;
        p = s1_plan(sw, f);
        check_plan(f, p);
        CHECK(p.chunk_why == kS1ChunkOn && p.idle_chunk == 2049 && p.max_rows == 2049 && p.scratch_rows == 128);
        sw.chunk = 8192;
        p = s1_plan(sw, f);
        check_plan(f, p);
        CHECK(p.idle_chunk == 8192 && p.max_rows == 8192 && p.scratch_rows == 128);

        // MX_S1_SCRATCH=0 is the present path: scratch and buffers of max(max_chunk, max_round_rows) rows, no larger chunk.
        sw = S1Switches{};
        sw.scratch = false;
        p = s1_plan(sw, f);
        check_plan(f, p);
        CHECK(p.scratch_why == kS1WhySwitch && p.chunk_why == kS1ChunkScratch && p.scratch_rows == 2048 && p.idle_chunk == 0 && p.max_rows == 2048);
        // The two switches off.
        sw.chunk = 0;
        p = s1_plan(sw, f);
        CHECK(p.scratch_why == kS1WhySwitch && p.chunk_why == kS1ChunkSwitch && p.scratch_rows == 2048 && p.idle_chunk == 0 && p.max_rows == 2048);

        // A caller that does not ask for the larger chunk (the tools): the small scratch only.
        S1Facts g = f;
        g.idle_chunk = false;
        p = s1_plan(S1Switches{}, g);
        check_plan(g, p);
        CHECK(p.scratch_why == kS1Round && p.chunk_why == kS1ChunkNotAsked && p.scratch_rows == 128 && p.idle_chunk == 0 && p.max_rows == 2048);

        // MX_REF=1, the compare mode and attention definition 1: the present sizes, no larger chunk.
        for (int which = 0; which < 4; ++which) {
            g = f;
            if (which == 0) g.attn_on = false;
            if (which == 1) g.check = true;
            if (which == 2) g.attn_def = 1;
            if (which == 3) g.attn3_reg = false;
            p = s1_plan(S1Switches{}, g);
            check_plan(g, p);
            CHECK(p.scratch_why == (which == 1 ? kS1WhyCheck : (which == 2 ? kS1WhyAttnDef : kS1WhyKernel)));
            CHECK(p.chunk_why == kS1ChunkScratch && p.scratch_rows == 2048 && p.idle_chunk == 0 && p.max_rows == 2048);
        }
        // The shape must hold for the larger chunk too: a stream of 3,000 positions is shorter than it (the chunk
        // then has at most 3,000 rows, and the conditions are those of 3,000 rows).
        g = f;
        g.stream_ctx = 3000;
        p = s1_plan(S1Switches{}, g);
        check_plan(g, p);
        CHECK(p.scratch_why == kS1Round && p.idle_chunk == 4096);

        // Plain rounds of 16 rows: the scratch has kS1MinScratchRows rows (a chunk of fewer than 32 rows runs on
        // the reference kernel and reads one scratch row per chunk row).
        g = f;
        g.max_round_rows = 16;
        p = s1_plan(S1Switches{}, g);
        check_plan(g, p);
        CHECK(p.scratch_why == kS1Round && p.scratch_rows == 32 && p.idle_chunk == 4096);
        g.max_round_rows = 33;
        CHECK(s1_plan(S1Switches{}, g).scratch_rows == 33);

        // No gain: the rounds have as many rows as the chunks.
        g = f;
        g.idle_chunk = false;
        g.max_chunk = 256;
        g.max_round_rows = 512;
        p = s1_plan(S1Switches{}, g);
        check_plan(g, p);
        CHECK(p.scratch_why == kS1WhyNoGain && p.scratch_rows == 512 && p.max_rows == 512 && p.idle_chunk == 0);
        g.max_round_rows = 256;
        p = s1_plan(S1Switches{}, g);
        CHECK(p.scratch_why == kS1WhyNoGain && p.scratch_rows == 256 && p.max_rows == 256);
        g.max_round_rows = 255;
        p = s1_plan(S1Switches{}, g);
        check_plan(g, p);
        CHECK(p.scratch_why == kS1Round && p.scratch_rows == 255 && p.max_rows == 256);
        g.max_chunk = 16;   // chunks below kAttnMinRows rows only: they all read the scratch
        g.max_round_rows = 8;
        p = s1_plan(S1Switches{}, g);
        check_plan(g, p);
        CHECK(p.scratch_why == kS1WhyNoGain && p.scratch_rows == 16 && p.max_rows == 16);
        // With the larger chunk the same rounds leave a gain.
        g = f;
        g.max_chunk = 256;
        g.max_round_rows = 512;
        p = s1_plan(S1Switches{}, g);
        check_plan(g, p);
        CHECK(p.scratch_why == kS1Round && p.scratch_rows == 512 && p.max_rows == 4096 && p.idle_chunk == 4096);
        // Rounds with more rows than the larger chunk.
        g.max_round_rows = 8192;
        p = s1_plan(S1Switches{}, g);
        check_plan(g, p);
        CHECK(p.scratch_why == kS1WhyNoGain && p.chunk_why == kS1ChunkOn && p.scratch_rows == 8192 && p.max_rows == 8192 && p.idle_chunk == 4096);
    }

    // The counter line.
    {
        const S1Facts f = cell();
        const S1Plan p = s1_plan(S1Switches{}, f);
        S1Counters c;
        c.chunks = 7;
        c.rows = 20000;
        c.big_chunks = 3;
        c.big_rows = 12288;
        const std::string j = s1_stats_json(S1Switches{}, f, p, c, 92160);
        CHECK(j ==
              "{\"mx_s1_stats\": 1, \"MX_S1_SCRATCH\": 1, \"MX_S1_CHUNK\": 4096, \"MX_S1_BUSY\": 1, \"scratch_why\": \"round_rows\", \"scratch_rows\": 128, "
              "\"scratch_gib\": 1.055, \"scratch_gib_chunk_rows\": 16.875, \"chunk_why\": \"on\", \"idle_chunk\": 4096, \"max_chunk\": 2048, "
              "\"max_rows\": 4096, \"prefill_chunks\": 7, \"prefill_rows\": 20000, \"big_chunks\": 3, \"big_rows\": 12288}");
        S1Switches off{};
        off.scratch = false;
        off.chunk = 0;
        off.busy = true;
        const std::string k = s1_stats_json(off, f, s1_plan(off, f), S1Counters{}, 92160);
        CHECK(k.find("\"MX_S1_SCRATCH\": 0, \"MX_S1_CHUNK\": 0, \"MX_S1_BUSY\": 1, \"scratch_why\": \"switch\", \"scratch_rows\": 2048, \"scratch_gib\": 16.875") != std::string::npos);
        CHECK(k.find("\"chunk_why\": \"switch\", \"idle_chunk\": 0") != std::string::npos && k.find("\"big_chunks\": 0") != std::string::npos);
    }

    // Scheduler: the rule functions and the configuration.
    {
        CHECK(prefill_chunk_limit(2048, 4096, false) == 4096 && prefill_chunk_limit(2048, 4096, true) == 2048);
        CHECK(prefill_chunk_limit(2048, 0, false) == 2048 && prefill_chunk_limit(2048, 2048, false) == 2048 && prefill_chunk_limit(2048, 1024, false) == 2048);
        CHECK(prefill_chunk_cost(1, 2048) == 1 && prefill_chunk_cost(2048, 2048) == 1 && prefill_chunk_cost(2049, 2048) == 2);
        CHECK(prefill_chunk_cost(4096, 2048) == 2 && prefill_chunk_cost(4097, 2048) == 3 && prefill_chunk_cost(8192, 2048) == 4);
        SchedConfig c;
        c.validate();
        CHECK(c.chunk_tokens_idle == 0);
        c.chunk_tokens_idle = 4096;
        c.validate();
        c.chunk_tokens_idle = 2048;
        CHECK_THROWS(c.validate());
        c.chunk_tokens_idle = 100;
        CHECK_THROWS(c.validate());
        c.chunk_tokens_idle = -1;
        CHECK_THROWS(c.validate());
        c.chunk_tokens_idle = 2049;
        c.validate();
    }

    // One stream, no decode: chunks of the larger size back to back; the tail has the rows that are left; the tokens
    // are those of the run with the larger chunk off.
    for (int idle : {0, 8}) {
        SchedConfig sc;
        sc.max_streams = 1;
        sc.chunk_tokens = 4;
        sc.chunks_per_step = 16;
        sc.chunk_tokens_idle = idle;
        RecEngine eng(fake_cfg(1));
        CountingKvPool pool(1000);
        Scheduler s(sc, eng, pool);
        Probe p;
        CHECK(s.submit(req(p, 22, 5)) == Scheduler::Submit::Ok);
        while (!p.finished) s.step();
        CHECK(p.fi.reason == FinishReason::Length && p.toks == eng.expected_output(prompt_of(22), 5));
        const auto c = s.counters();
        CHECK(c.prefill_tokens == 22 && eng.prefill_tokens == 22);
        if (idle == 0) {
            CHECK((eng.rows_of(0) == std::vector<int>{4, 4, 4, 4, 4, 2}));
            CHECK(c.prefill_chunks == 6 && c.prefill_idle_chunks == 0 && c.prefill_idle_tokens == 0 && c.prefill_busy_chunks == 0);
        } else {
            CHECK((eng.rows_of(0) == std::vector<int>{8, 8, 6}));
            CHECK(c.prefill_chunks == 3 && c.prefill_idle_chunks == 3 && c.prefill_idle_tokens == 22 && c.prefill_busy_chunks == 0);
        }
    }

    // The tokens of one step do not grow: a chunk counts as ceil(n / chunk_tokens) chunks, and it has at most the
    // tokens of the chunks that the step has left.
    for (int P : {1, 2, 3, 4, 5}) {
        SchedConfig sc;
        sc.max_streams = 1;
        sc.chunk_tokens = 4;
        sc.chunks_per_step = P;
        sc.chunk_tokens_idle = 8;
        RecEngine eng(fake_cfg(1));
        CountingKvPool pool(1000);
        Scheduler s(sc, eng, pool);
        Probe p;
        s.submit(req(p, 100, 2));
        s.step();
        const std::vector<int> got = eng.rows_of(0);
        const std::vector<int> want = P == 1 ? std::vector<int>{4} : (P == 2 ? std::vector<int>{8} : (P == 3 ? std::vector<int>{8, 4} : (P == 4 ? std::vector<int>{8, 8} : std::vector<int>{8, 8, 4})));
        CHECK(got == want);
        CHECK(eng.prefill_tokens == 4 * P);
        const auto c = s.counters();
        CHECK(c.prefill_tokens == 4 * P && c.prefill_idle_chunks == P / 2 && c.prefill_idle_tokens == 8 * (P / 2) && c.prefill_busy_chunks == 0);
        while (!p.finished) s.step();
        CHECK(p.toks == eng.expected_output(prompt_of(100), 2));
    }

    // While a stream decodes, the chunks have chunk_tokens rows; when it ends, the next chunks have the larger size.
    {
        SchedConfig sc;
        sc.max_streams = 2;
        sc.chunk_tokens = 4;
        sc.chunks_per_step = 2;
        sc.chunk_tokens_idle = 8;
        RecEngine eng(fake_cfg(2));
        CountingKvPool pool(1000);
        Scheduler s(sc, eng, pool);
        Probe a, b;
        s.submit(req(a, 3, 4));              // slot 0: one chunk of 3 rows, then 4 tokens (3 rounds after the first token)
        s.submit(req(b, 40, 2, 1000));       // slot 1
        s.step();   // A: its chunk (the last one: first token); B: one chunk in the same step, and A decodes now
        CHECK((eng.rows_of(0) == std::vector<int>{3}));
        CHECK((eng.rows_of(1) == std::vector<int>{4}));
        CHECK(a.toks.size() == 2 && !a.finished);
        s.step();   // A decodes: two chunks of 4 rows for B
        CHECK((eng.rows_of(1) == std::vector<int>{4, 4, 4}));
        s.step();   // the same; A gets its last token in the round of this step
        CHECK((eng.rows_of(1) == std::vector<int>{4, 4, 4, 4, 4}) && a.finished);
        s.step();   // no stream decodes: one chunk of 8 rows (= the 2 chunks of the step)
        CHECK((eng.rows_of(1) == std::vector<int>{4, 4, 4, 4, 4, 8}));
        while (!b.finished) s.step();
        CHECK((eng.rows_of(1) == std::vector<int>{4, 4, 4, 4, 4, 8, 8, 4}));
        CHECK(a.toks == eng.expected_output(prompt_of(3), 4) && b.toks == eng.expected_output(prompt_of(40, 1000), 2));
        const auto c = s.counters();
        // Chunks of B with more than 4 rows left while A decoded: 4 (the chunk in the step of the first token of A
        // ran before A decoded... it ran after the last chunk of A in the same step, so A decoded: 5).
        CHECK(c.prefill_idle_chunks == 2 && c.prefill_idle_tokens == 16 && c.prefill_busy_chunks == 5);
        CHECK(c.prefill_chunks == 9 && c.prefill_tokens == 43);
    }

    // With the first burst, a step that gives a first token ends its chunk loop; the next steps have one chunk of
    // chunk_tokens rows while the new stream has fewer than B tokens.
    {
        SchedConfig sc;
        sc.max_streams = 2;
        sc.chunk_tokens = 4;
        sc.chunks_per_step = 4;
        sc.first_burst = 3;
        sc.chunk_tokens_idle = 8;
        RecEngine eng(fake_cfg(2));
        CountingKvPool pool(1000);
        Scheduler s(sc, eng, pool);
        Probe a, b;
        s.submit(req(a, 12, 6));
        s.submit(req(b, 64, 2, 1000));
        s.step();   // A: 8 rows, then its last 4 rows: first token; the chunk loop ends
        CHECK((eng.rows_of(0) == std::vector<int>{8, 4}) && eng.rows_of(1).empty());
        s.step();   // A has 2 tokens (fewer than 3): one chunk of 4 rows for B
        CHECK((eng.rows_of(1) == std::vector<int>{4}));
        s.step();   // A had 3 tokens at the start of the step: 4 chunks of 4 rows
        CHECK((eng.rows_of(1) == std::vector<int>{4, 4, 4, 4, 4}));
        while (!a.finished) s.step();
        const size_t before = eng.rows_of(1).size();
        s.step();   // no stream decodes: chunks of 8 rows
        const std::vector<int> r = eng.rows_of(1);
        CHECK(r.size() > before && r[before] == 8);
        while (!b.finished) s.step();
        CHECK(a.toks == eng.expected_output(prompt_of(12), 6) && b.toks == eng.expected_output(prompt_of(64, 1000), 2));
        int sum = 0;
        for (int x : eng.rows_of(1)) sum += x;
        CHECK(sum == 64);
    }

    // chunk_idle_busy (MX_S1_BUSY=1): the larger chunk while a stream decodes too, inside the chunks of the step; a
    // step of the first burst has one chunk of chunk_tokens rows.
    {
        SchedConfig sc;
        sc.max_streams = 2;
        sc.chunk_tokens = 4;
        sc.chunks_per_step = 4;
        sc.first_burst = 3;
        sc.chunk_tokens_idle = 8;
        sc.chunk_idle_busy = true;
        RecEngine eng(fake_cfg(2));
        CountingKvPool pool(1000);
        Scheduler s(sc, eng, pool);
        Probe a, b;
        s.submit(req(a, 12, 30));
        s.submit(req(b, 64, 2, 1000));
        s.step();   // A: 8 rows, 4 rows: first token; the chunk loop ends
        CHECK((eng.rows_of(0) == std::vector<int>{8, 4}) && eng.rows_of(1).empty());
        s.step();   // A has 2 tokens (fewer than 3): one chunk, of 4 rows
        CHECK((eng.rows_of(1) == std::vector<int>{4}));
        s.step();   // 4 chunks of the step: 2 chunks of 8 rows while A decodes
        CHECK((eng.rows_of(1) == std::vector<int>{4, 8, 8}) && !a.finished);
        s.step();
        CHECK((eng.rows_of(1) == std::vector<int>{4, 8, 8, 8, 8}) && !a.finished);
        while (!b.finished || !a.finished) s.step();
        CHECK(a.toks == eng.expected_output(prompt_of(12), 30) && b.toks == eng.expected_output(prompt_of(64, 1000), 2));
        const auto c = s.counters();
        CHECK(c.prefill_busy_chunks == 0 && c.prefill_tokens == 76);
    }

    // chunk_tokens_idle = 0 keeps the present chunk sequence in the same case.
    {
        SchedConfig sc;
        sc.max_streams = 2;
        sc.chunk_tokens = 4;
        sc.chunks_per_step = 2;
        RecEngine eng(fake_cfg(2));
        CountingKvPool pool(1000);
        Scheduler s(sc, eng, pool);
        Probe a, b;
        s.submit(req(a, 3, 4));
        s.submit(req(b, 40, 2, 1000));
        while (!b.finished || !a.finished) s.step();
        CHECK((eng.rows_of(1) == std::vector<int>(10, 4)));
        const auto c = s.counters();
        CHECK(c.prefill_idle_chunks == 0 && c.prefill_idle_tokens == 0 && c.prefill_busy_chunks == 0 && c.prefill_chunks == 11);
    }

    return test_result("s1_prefill");
}
