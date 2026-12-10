// See real_engine.hpp.
#include "sched/real_engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace mx {

class RealEngine::Pool : public KvPool {
public:
    explicit Pool(RealEngine& e) : e_(e) {}
    int64_t tokens_total() const override {
        std::lock_guard<std::mutex> lk(e_.mu_);
        return e_.eng_->pool_tokens_total();
    }
    int64_t tokens_free() const override {
        std::lock_guard<std::mutex> lk(e_.mu_);
        return e_.eng_->pool_tokens_free();
    }
    bool reserve(int slot, int64_t tokens) override {
        std::lock_guard<std::mutex> lk(e_.mu_);
        if (tokens < 0 || slot < 0 || slot >= e_.eng_->streams() || e_.eng_->is_open(slot)) return false;
        return e_.eng_->open(slot, tokens);
    }
    void release(int slot) override {
        std::lock_guard<std::mutex> lk(e_.mu_);
        if (slot >= 0 && slot < e_.eng_->streams()) e_.eng_->release(slot);
    }
    // The promise of a parked slot changes in RealEngine::rewind (BatchEngine::rewind takes the new
    // reservation and refuses it when the pool can not give it); here only the slot is checked.
    bool resize(int slot, int64_t tokens) override {
#ifdef MX_BATCH_HAS_CHECKPOINT
        std::lock_guard<std::mutex> lk(e_.mu_);
        return tokens >= 0 && slot >= 0 && slot < e_.eng_->streams() && e_.eng_->is_open(slot);
#else
        (void)slot;
        (void)tokens;
        return false;
#endif
    }

private:
    RealEngine& e_;
};

RealEngine::RealEngine(const BatchOptions& opt) : eng_(std::make_unique<BatchEngine>(opt)), pool_(std::make_unique<Pool>(*this)) {
    greedy_.resize(static_cast<size_t>(eng_->streams()));
#ifdef MX_BATCH_HAS_CHECKPOINT
    keep_rows_ = opt.checkpoints;
#endif
    first_row_.resize(static_cast<size_t>(eng_->streams()));
    first_ok_.assign(static_cast<size_t>(eng_->streams()), 0);
}
RealEngine::~RealEngine() = default;
KvPool& RealEngine::pool() { return *pool_; }
BatchEngine& RealEngine::batch() { return *eng_; }

int32_t RealEngine::prefill_chunk(const PrefillChunk& c) {
    std::lock_guard<std::mutex> lk(mu_);
    if (c.n < 1 || c.ids == nullptr) throw std::logic_error("prefill_chunk: empty chunk");
    if (c.pos0 != eng_->position(c.slot)) throw std::logic_error("prefill_chunk: position gap");
    first_ok_[static_cast<size_t>(c.slot)] = 0;   // A6: the kept row belongs to the prompt that ends at a checkpoint
    const float* lg = eng_->prefill_chunk(c.slot, c.ids, c.n, c.last);
    if (!c.last) return -1;
    static const SamplingParams greedy_sp{};
    const int32_t tok = sample_logits_host(lg, Model::kVocab, c.sp ? *c.sp : greedy_sp, c.sample_salt);
    if (keep_rows_ && c.sample_salt == 0) {   // A6: the row of the first token, for first_token()
        std::vector<float>& row = first_row_[static_cast<size_t>(c.slot)];
        row.assign(lg, lg + Model::kVocab);
        first_ok_[static_cast<size_t>(c.slot)] = 1;
    }
    // Measurement aid (default off), MX_PREFILL_HASH=1: one line with a hash of the bits of the last logit row of
    // each prompt (the check of prefix extension against a cold prefill, worker A5).
    static const bool hash_on = [] {
        const char* v = std::getenv("MX_PREFILL_HASH");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (hash_on) {
        std::printf("prefill_hash: slot=%d end=%lld chunk=%d first=%d fnv1a=%016llx\n", c.slot, static_cast<long long>(c.pos0 + c.n), c.n, tok,
                    static_cast<unsigned long long>(fnv1a_bytes(lg, sizeof(float) * static_cast<size_t>(Model::kVocab))));
        std::fflush(stdout);
    }
    return tok;
}

void RealEngine::decode_round(const std::vector<DecodeRow>& rows, std::vector<std::vector<int32_t>>& out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (rows.empty()) throw std::logic_error("decode_round: no rows");
    out.assign(rows.size(), {});
    rows_.clear();
    bool all_greedy = true;
    int prev = -1;
    for (const DecodeRow& r : rows) {
        if (r.slot <= prev) throw std::logic_error("decode_round: slots not distinct and ascending");
        prev = r.slot;
        if (r.pos != eng_->position(r.slot)) throw std::logic_error("decode_round: position gap");
        rows_.push_back(RoundRow{r.slot, r.token});
        all_greedy = all_greedy && row_is_greedy(r.sp);
    }
    const int R = static_cast<int>(rows.size());
    const float* lg = eng_->decode_round(rows_.data(), R, greedy_.data(), !all_greedy);
    for (int i = 0; i < R; ++i) {
        const DecodeRow& r = rows[static_cast<size_t>(i)];
        if (row_is_greedy(r.sp)) out[static_cast<size_t>(i)].push_back(greedy_[static_cast<size_t>(i)]);
        else out[static_cast<size_t>(i)].push_back(sample_logits_host(lg + static_cast<size_t>(i) * Model::kVocab, Model::kVocab, *r.sp, r.sample_salt));
    }
}

bool RealEngine::checkpoint(int slot) {
#ifdef MX_BATCH_HAS_CHECKPOINT
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= eng_->streams() || !eng_->is_open(slot)) return false;
    eng_->checkpoint(slot);
    return eng_->checkpoint_position(slot) == eng_->position(slot);
#else
    (void)slot;
    return false;
#endif
}

bool RealEngine::rewind(int slot, int64_t reserve_tokens) {
#ifdef MX_BATCH_HAS_CHECKPOINT
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= eng_->streams() || !eng_->is_open(slot) || eng_->checkpoint_position(slot) < 0) return false;
    return eng_->rewind(slot, reserve_tokens);
#else
    (void)slot;
    (void)reserve_tokens;
    return false;
#endif
}

int32_t RealEngine::first_token(int slot, const SamplingParams& sp) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= eng_->streams() || !first_ok_[static_cast<size_t>(slot)]) return -1;
    // The same call as prefill_chunk makes for the last chunk (salt 0 = generated-token index 0).
    return sample_logits_host(first_row_[static_cast<size_t>(slot)].data(), Model::kVocab, sp, 0);
}

void RealEngine::release(int slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot >= 0 && slot < eng_->streams()) {
        eng_->release(slot);
        first_ok_[static_cast<size_t>(slot)] = 0;
    }
}

}  // namespace mx
