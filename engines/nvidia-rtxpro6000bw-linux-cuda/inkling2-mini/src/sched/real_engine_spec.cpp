// See real_engine_spec.hpp.
#include "sched/real_engine_spec.hpp"

#include <chrono>
#include <cstdio>
#include <mutex>

#include "engine/batch_engine.hpp"
#include "engine/draft_ref.hpp"
#include "sched/real_engine.hpp"

namespace mx {

namespace {

// BatchEngine as the core of SpecRounds.
struct BatchCoreView {
    using Row = RoundRow;
    BatchEngine& e;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    int64_t position(int slot) { return e.position(slot); }
    int vocab() { return Model::kVocab; }
    void draft_step(const int32_t* slots, const int32_t* anchors, int S, int32_t* out) { e.draft_step(slots, anchors, S, out); }
    void verify_round(const Row* rows, int R, int32_t* greedy_out) { (void)e.verify_round(rows, R, greedy_out, false); }
    void commit_round(const int* keep, int runs) { e.commit_round(keep, runs); }
    const float* plain_round(const Row* rows, int R) { return e.decode_round(rows, R, nullptr, true); }
    double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
};

BatchOptions with_spec(BatchOptions o) {
    o.spec = true;
    return o;
}

}  // namespace

struct RealEngineSpec::Impl {
    // One lock for every call (the scheduler thread, and HTTP threads that ask the pool for its size): the round
    // code below calls BatchEngine without the lock of RealEngine.
    std::mutex mu;
    RealEngine re;
    std::unique_ptr<DraftRef> dr;   // the loader of the draft weights; destroyed before the engine, as in tools/mx_decode.cpp
    BatchCoreView core;
    SpecRounds<BatchCoreView> rounds;

    class Pool : public KvPool {
    public:
        explicit Pool(Impl& i) : i_(i) {}
        int64_t tokens_total() const override {
            std::lock_guard<std::mutex> lk(i_.mu);
            return i_.re.pool().tokens_total();
        }
        int64_t tokens_free() const override {
            std::lock_guard<std::mutex> lk(i_.mu);
            return i_.re.pool().tokens_free();
        }
        bool reserve(int slot, int64_t tokens) override {
            std::lock_guard<std::mutex> lk(i_.mu);
            return i_.re.pool().reserve(slot, tokens);
        }
        void release(int slot) override {
            std::lock_guard<std::mutex> lk(i_.mu);
            i_.re.pool().release(slot);
        }
        bool resize(int slot, int64_t tokens) override {
            std::lock_guard<std::mutex> lk(i_.mu);
            return i_.re.pool().resize(slot, tokens);
        }

    private:
        Impl& i_;
    };
    Pool pool{*this};

    explicit Impl(const BatchOptions& opt) : re(with_spec(opt)), core{re.batch()}, rounds(core) {
        BatchEngine& e = re.batch();
        DraftOptions d;
        d.model_dir = opt.model_dir;
        d.max_ctx = 16;   // the object is the loader only; the engine holds the context of the draft model
        d.streams = 1;
        d.max_commit_rows = std::max(opt.max_chunk, 8);
        d.mem_limit_gib = 12.0;
        d.shared_embed = e.shared_weight(0);
        d.shared_embed_norm = e.shared_weight(1);
        d.shared_unembed = e.shared_weight(2);
        dr = std::make_unique<DraftRef>(d);
        e.attach_draft(dr->view());
    }
};

RealEngineSpec::RealEngineSpec(const BatchOptions& opt) : impl_(std::make_unique<Impl>(opt)) {}

RealEngineSpec::~RealEngineSpec() {
    std::printf("%s\n", spec_stats_line(impl_->rounds.stats()).c_str());
    std::fflush(stdout);
}

KvPool& RealEngineSpec::pool() { return impl_->pool; }
BatchEngine& RealEngineSpec::batch() { return impl_->re.batch(); }
double RealEngineSpec::draft_alloc_gib() const { return impl_->dr->engine_alloc_gib(); }

SpecRoundStats RealEngineSpec::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->rounds.stats();
}

int32_t RealEngineSpec::prefill_chunk(const PrefillChunk& c) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->re.prefill_chunk(c);   // the engine also commits the context of the draft model for the chunk
}

void RealEngineSpec::decode_round(const std::vector<DecodeRow>& rows, std::vector<std::vector<int32_t>>& out) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->rounds.decode_round(rows, out);
}

void RealEngineSpec::release(int slot) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->re.release(slot);
}

bool RealEngineSpec::checkpoint(int slot) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->re.checkpoint(slot);
}

bool RealEngineSpec::rewind(int slot, int64_t reserve_tokens) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->re.rewind(slot, reserve_tokens);
}

}  // namespace mx
