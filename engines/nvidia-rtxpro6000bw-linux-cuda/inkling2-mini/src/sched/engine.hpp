// Interfaces between the scheduler and the compute core: the engine (prefill chunk, decode round, release)
// and the KV pool (admission by tokens). The CUDA engine implements Engine later; FakeEngine (fake_engine.hpp)
// implements it now for the tests and for mx_server --fake-engine. No device code here.
#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "core/sampling.hpp"

namespace mx {

// One prefill chunk of one stream: tokens ids[0..n) at positions pos0..pos0+n-1 of slot `slot`.
struct PrefillChunk {
    int slot = -1;
    const int32_t* ids = nullptr;
    int n = 0;
    int64_t pos0 = 0;
    bool last = false;                 // the last chunk of the prompt: the engine samples the first token
    const SamplingParams* sp = nullptr;
    uint64_t sample_salt = 0;          // salt of the sampled token (the generated-token index, here 0)
};

// One stream in a decode round: the stream gives its last token at position `pos`. The engine may add draft
// rows of its own (speculative decode) and then returns more than one accepted token for this stream.
struct DecodeRow {
    int slot = -1;
    int32_t token = 0;
    int64_t pos = 0;
    const SamplingParams* sp = nullptr;
    uint64_t sample_salt = 0;          // generated-token index of the first token that this row samples
    int max_new = 1;                   // the engine returns at most this many tokens for the row (>= 1)
};

class Engine {
public:
    virtual ~Engine() = default;
    // Writes the KV of the chunk. Returns the sampled first generated token when c.last, else -1.
    virtual int32_t prefill_chunk(const PrefillChunk& c) = 0;
    // One round over `rows` (distinct slots, ascending). out[i] gets 1..rows[i].max_new tokens for rows[i].
    virtual void decode_round(const std::vector<DecodeRow>& rows, std::vector<std::vector<int32_t>>& out) = 0;
    // The stream of `slot` has ended (finished or cancelled); its slot state can be reused.
    virtual void release(int slot) = 0;
};

// KV pool as the scheduler sees it: a promise of tokens per slot. The engine pool (cache/kv_pool.hpp) gives
// the same rule with pages: pages_needed <= free pages - promised pages.
class KvPool {
public:
    virtual ~KvPool() = default;
    virtual int64_t tokens_total() const = 0;
    virtual int64_t tokens_free() const = 0;                  // not held and not promised
    virtual bool reserve(int slot, int64_t tokens) = 0;       // false and no change when tokens > tokens_free()
    virtual void release(int slot) = 0;
};

// Pool that counts tokens only (for the fake engine and the tests).
class CountingKvPool : public KvPool {
public:
    explicit CountingKvPool(int64_t total) : total_(total) {
        if (total < 1) throw std::invalid_argument("CountingKvPool: total must be >= 1");
    }
    int64_t tokens_total() const override { return total_; }
    int64_t tokens_free() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return total_ - used_;
    }
    bool reserve(int slot, int64_t tokens) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (tokens < 0 || held_.count(slot) || tokens > total_ - used_) return false;
        held_[slot] = tokens;
        used_ += tokens;
        return true;
    }
    void release(int slot) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = held_.find(slot);
        if (it == held_.end()) return;
        used_ -= it->second;
        held_.erase(it);
    }

private:
    mutable std::mutex mu_;
    int64_t total_;
    int64_t used_ = 0;
    std::map<int, int64_t> held_;
};

}  // namespace mx
