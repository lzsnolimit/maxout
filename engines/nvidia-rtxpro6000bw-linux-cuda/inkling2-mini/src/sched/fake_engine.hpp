// Deterministic fake engine: no model, no device. It checks the calls of the scheduler (slot in use, contiguous
// positions, distinct ascending slots in a round) and throws std::logic_error on a broken rule, so the tests
// see scheduler faults. Output of a stream: first `script` (for example reasoning markers), then text tokens
// chosen from `text_ids` by a hash of the prompt and the token index, and the eos token after `eos_after`
// generated tokens (0: never). The output depends only on the prompt and the token index, not on the slot or
// on the other streams. Optional sleeps simulate the time of a chunk and of a round.
#pragma once

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "sched/engine.hpp"

namespace mx {

struct FakeEngineConfig {
    int slots = 16;
    std::vector<int32_t> script;        // first generated tokens
    std::vector<int32_t> text_ids;      // text tokens after the script (must not be empty)
    int32_t eos_id = 200006;
    int eos_after = 0;                  // generated tokens before eos (0: no eos)
    int64_t prefill_us_per_token = 0;
    int64_t round_us = 0;               // per round
    int64_t round_us_per_row = 0;
    int max_new_per_row = 1;            // > 1 simulates accepted draft tokens
    bool checkpoints = false;           // true: checkpoint() and rewind() work (prefix cache tests)
};

class FakeEngine : public Engine {
public:
    explicit FakeEngine(FakeEngineConfig cfg) : cfg_(std::move(cfg)), st_(static_cast<size_t>(cfg_.slots)) {
        if (cfg_.slots < 1) throw std::invalid_argument("FakeEngine: slots must be >= 1");
        if (cfg_.text_ids.empty()) throw std::invalid_argument("FakeEngine: text_ids is empty");
        if (cfg_.max_new_per_row < 1) throw std::invalid_argument("FakeEngine: max_new_per_row must be >= 1");
    }

    int32_t prefill_chunk(const PrefillChunk& c) override {
        Slot& s = slot(c.slot);
        if (c.n < 1 || c.ids == nullptr) throw std::logic_error("prefill_chunk: empty chunk");
        if (s.decoding) throw std::logic_error("prefill_chunk: slot already decodes");
        if (c.pos0 != s.pos) throw std::logic_error("prefill_chunk: position gap");
        s.used = true;
        for (int i = 0; i < c.n; ++i) s.hash = mix(s.hash ^ static_cast<uint64_t>(static_cast<uint32_t>(c.ids[i])));
        s.pos += c.n;
        ++chunks;
        prefill_tokens += c.n;
        if (cfg_.prefill_us_per_token > 0) sleep_us(cfg_.prefill_us_per_token * c.n);
        if (!c.last) return -1;
        s.decoding = true;
        return next_token(s);
    }

    void decode_round(const std::vector<DecodeRow>& rows, std::vector<std::vector<int32_t>>& out) override {
        if (rows.empty()) throw std::logic_error("decode_round: no rows");
        out.assign(rows.size(), {});
        int prev = -1;
        for (size_t i = 0; i < rows.size(); ++i) {
            const DecodeRow& r = rows[i];
            Slot& s = slot(r.slot);
            if (r.slot <= prev) throw std::logic_error("decode_round: slots not distinct and ascending");
            prev = r.slot;
            if (!s.decoding) throw std::logic_error("decode_round: slot has no finished prefill");
            if (r.pos != s.pos) throw std::logic_error("decode_round: position gap");
            if (r.token != s.last) throw std::logic_error("decode_round: input token is not the last output");
            const int n = std::min(r.max_new, cfg_.max_new_per_row);
            for (int k = 0; k < n; ++k) {
                s.pos += 1;
                out[i].push_back(next_token(s));
            }
        }
        ++rounds;
        rows_total += static_cast<int64_t>(rows.size());
        if (cfg_.round_us > 0 || cfg_.round_us_per_row > 0)
            sleep_us(cfg_.round_us + cfg_.round_us_per_row * static_cast<int64_t>(rows.size()));
    }

    void release(int slot_id) override {
        Slot& s = slot(slot_id);
        s = Slot{};
        ++releases;
    }

    bool checkpoint(int slot_id) override {
        if (!cfg_.checkpoints) return false;
        Slot& s = slot(slot_id);
        if (!s.decoding || s.gen != 1) throw std::logic_error("checkpoint: not at the end of the prefill");
        s.ck = true;
        s.ck_pos = s.pos;
        s.ck_last = s.last;
        ++checkpoints;
        return true;
    }

    bool rewind(int slot_id, int64_t /*reserve_tokens*/) override {
        Slot& s = slot(slot_id);
        if (!s.ck) return false;
        if (rewind_failures > 0) {
            --rewind_failures;
            return false;
        }
        s.pos = s.ck_pos;   // the hash of the prompt stays; the output starts again after the first token
        s.gen = 1;
        s.last = s.ck_last;
        ++rewinds;
        return true;
    }

    bool slot_in_use(int slot_id) const { return st_.at(static_cast<size_t>(slot_id)).used; }

    // Calls seen (read after the scheduler thread has stopped, or from the scheduler thread).
    int64_t chunks = 0, prefill_tokens = 0, rounds = 0, rows_total = 0, releases = 0, checkpoints = 0, rewinds = 0;
    int rewind_failures = 0;   // the next rewind calls fail this many times (tests)

    // Expected output of a stream (for tests): the tokens the fake gives for this prompt.
    std::vector<int32_t> expected_output(const std::vector<int32_t>& prompt, int n) const {
        Slot s;
        for (int32_t t : prompt) s.hash = mix(s.hash ^ static_cast<uint64_t>(static_cast<uint32_t>(t)));
        std::vector<int32_t> o;
        for (int i = 0; i < n; ++i) o.push_back(next_token(s));
        return o;
    }

private:
    struct Slot {
        bool used = false;
        bool decoding = false;
        int64_t pos = 0;
        uint64_t hash = 0x1234567ULL;
        int64_t gen = 0;
        int32_t last = -1;
        bool ck = false;        // checkpoint at the end of the prompt
        int64_t ck_pos = 0;
        int32_t ck_last = -1;
    };
    FakeEngineConfig cfg_;
    std::vector<Slot> st_;

    static uint64_t mix(uint64_t x) { return splitmix64(x); }
    Slot& slot(int id) {
        if (id < 0 || id >= cfg_.slots) throw std::logic_error("bad slot " + std::to_string(id));
        return st_[static_cast<size_t>(id)];
    }
    int32_t next_token(Slot& s) const {
        const int64_t g = s.gen++;
        int32_t t;
        if (cfg_.eos_after > 0 && g >= cfg_.eos_after) t = cfg_.eos_id;
        else if (g < static_cast<int64_t>(cfg_.script.size())) t = cfg_.script[static_cast<size_t>(g)];
        else t = cfg_.text_ids[static_cast<size_t>(mix(s.hash + static_cast<uint64_t>(g)) % cfg_.text_ids.size())];
        s.last = t;
        return t;
    }
    static void sleep_us(int64_t us) { std::this_thread::sleep_for(std::chrono::microseconds(us)); }
};

}  // namespace mx
