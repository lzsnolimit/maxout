#pragma once

#include "cache/prefix_cache.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace ink4060 {

// Runs one prefix-cache acquire whose SSD data is read by an I/O thread, so that the owner thread (the scheduler
// thread, which makes all GPU calls) does not wait for the disk. At most one restore runs at a time: admission
// stays serial, as it was when the acquire blocked the scheduler thread.
// All functions are for the owner thread. Only `wake` is called by the I/O thread.
class PrefixRestoreRunner {
public:
    // `wake` is called by the I/O thread, with no lock held, when the owner must call poll().
    explicit PrefixRestoreRunner(PrefixCache& pcache, std::function<void()> wake = {})
        : pcache_(pcache), wake_(std::move(wake)) {}
    ~PrefixRestoreRunner() { abort_and_wait(); }

    PrefixRestoreRunner(const PrefixRestoreRunner&) = delete;
    PrefixRestoreRunner& operator=(const PrefixRestoreRunner&) = delete;

    bool busy() const { return restore_ != nullptr; }
    bool cancelled() const { return restore_ != nullptr && restore_->cancelled; }
    uint64_t sync_fallbacks() const { return sync_fallbacks_; }

    // Starts the acquire of `tokens` for `seq`. false: no SSD read is necessary and `out` has the complete
    // result (this is PrefixCache::acquire_prefix). true: a restore runs; `seq` must stay valid and unchanged
    // until poll() returns true.
    bool start(std::vector<int32_t> tokens, SequenceKvState& seq, PrefixAcquireResult& out) {
        if (restore_) throw std::logic_error("PrefixRestoreRunner::start while a restore runs");
        restore_ = pcache_.acquire_prefix_async(tokens, seq, out);
        if (!restore_) return false;
        tokens_ = std::move(tokens);
        seq_ = &seq;
        restore_->notify = wake_;
        io_ = std::thread([r = restore_.get()]() { PrefixCache::restore_read(*r); });
        return true;
    }

    // Moves the data that the I/O thread has ready into the blocks. It never waits for the disk.
    // true: the restore has ended and `out` has the result of the acquire (empty after cancel()). If the restore
    // could not complete for another reason (read error, changed cache), the result is that of the synchronous
    // PrefixCache::acquire_prefix, which is called here.
    bool poll(PrefixAcquireResult& out) {
        if (!restore_) throw std::logic_error("PrefixRestoreRunner::poll with no restore");
        if (!pcache_.restore_pump(*restore_)) return false;
        io_.join();  // the read has ended: the thread only returns from its last wake call
        const bool was_cancelled = restore_->cancelled;
        out = pcache_.restore_finish(std::move(restore_), *seq_);
        if (out.reused_tokens == 0 && !was_cancelled) {
            ++sync_fallbacks_;
            out = pcache_.acquire_prefix(tokens_, *seq_);
        }
        tokens_.clear();
        seq_ = nullptr;
        return true;
    }

    // Releases the blocks of the restore at once and stops the read. poll() must still be called until it
    // returns true (its result is then empty).
    void cancel() {
        if (restore_) pcache_.restore_cancel(*restore_);
    }

    // Shutdown: cancels a restore in progress and waits until its I/O thread has ended (at most one stage
    // buffer or one checkpoint is read after the cancel).
    void abort_and_wait() {
        if (!restore_) return;
        pcache_.restore_cancel(*restore_);
        io_.join();
        (void)pcache_.restore_pump(*restore_);
        (void)pcache_.restore_finish(std::move(restore_), *seq_);
        tokens_.clear();
        seq_ = nullptr;
    }

private:
    PrefixCache& pcache_;
    std::function<void()> wake_;
    std::unique_ptr<PrefixRestore> restore_;
    std::thread io_;
    std::vector<int32_t> tokens_;
    SequenceKvState* seq_ = nullptr;
    uint64_t sync_fallbacks_ = 0;
};

}  // namespace ink4060
