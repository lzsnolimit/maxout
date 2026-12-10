// The device engine behind the scheduler interfaces of src/sched/engine.hpp (node N1): mx::Engine and
// mx::KvPool on mx::BatchEngine (src/engine/batch_engine.hpp). mx_server --real-engine uses it; the fake
// engine stays the default of the tests.
//
// Call order of the scheduler for one stream: pool.reserve(slot, tokens), engine.prefill_chunk(...) one or
// more times, engine.decode_round(...) in rounds, engine.release(slot), pool.release(slot).
// Sampling: a row with greedy parameters gets the token that the device computes (no logit copy). When one row
// of a round is not greedy, the logits of the round come to the host and src/core/sampling.hpp samples.
// The penalties need the token counts of a stream; the scheduler interface does not give them, so they are
// not applied here (limit, docs/DECODE_PATH.md).
#pragma once
#include <memory>
#include <mutex>
#include <vector>

#include "engine/batch_engine.hpp"
#include "sched/engine.hpp"

namespace mx {

class RealEngine : public Engine {
public:
    explicit RealEngine(const BatchOptions& opt);
    ~RealEngine() override;
    int32_t prefill_chunk(const PrefillChunk& c) override;
    void decode_round(const std::vector<DecodeRow>& rows, std::vector<std::vector<int32_t>>& out) override;
    void release(int slot) override;
    // Prefix cache of the scheduler: they work when BatchEngine has checkpoint() and rewind() (the header
    // src/engine/batch_engine.hpp then defines MX_BATCH_HAS_CHECKPOINT); without them both return false and
    // the scheduler parks nothing.
    bool checkpoint(int slot) override;
    bool rewind(int slot, int64_t reserve_tokens) override;

    // The pool that the scheduler uses with this engine.
    KvPool& pool();
    BatchEngine& batch();

private:
    class Pool;
    std::mutex mu_;
    std::unique_ptr<BatchEngine> eng_;
    std::unique_ptr<Pool> pool_;
    std::vector<RoundRow> rows_;
    std::vector<int32_t> greedy_;
};

// True when the row is greedy and needs no logits on the host.
inline bool row_is_greedy(const SamplingParams* sp) {
    return sp == nullptr || (sp->greedy() && !(sp->repetition_penalty > 0.0f && sp->repetition_penalty != 1.0f) && sp->presence_penalty == 0.0f &&
                             sp->frequency_penalty == 0.0f);
}

}  // namespace mx
