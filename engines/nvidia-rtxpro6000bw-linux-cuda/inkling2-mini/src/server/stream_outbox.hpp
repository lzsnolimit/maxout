// Ported from engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/src/server/stream_outbox.hpp (namespace changed).
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <string>
#include <utility>

namespace mx {

// Output queue of one HTTP response stream. The scheduler thread (producer) only appends bytes; the connection
// thread (consumer) does the socket calls. So a client that reads slowly, or not at all, can block only its own
// connection thread and never the scheduler thread.
// The queue has a byte limit. When the consumer is so far behind that the limit is hit, the stream fails: push()
// returns false from then on, and the caller cancels the request (the scheduler then frees its slot and KV).
class StreamOutbox {
public:
    explicit StreamOutbox(size_t max_bytes) : max_bytes_(max_bytes) {}

    StreamOutbox(const StreamOutbox&) = delete;
    StreamOutbox& operator=(const StreamOutbox&) = delete;

    // Producer. Never waits for the consumer. false: the stream has failed (limit hit, send failure or client
    // gone); the bytes are dropped.
    bool push(const std::string& bytes) {
        std::unique_lock<std::mutex> lk(mu_);
        if (failed_) return false;
        if (buf_.size() + bytes.size() > max_bytes_) {
            failed_ = true;
            overflowed_ = true;
            buf_.clear();
            buf_.shrink_to_fit();
            return false;
        }
        buf_.append(bytes);
        lk.unlock();
        cv_.notify_one();
        return true;
    }

    // Producer: the request has ended; no push() comes after this call.
    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_.notify_one();
    }

    bool failed() const {
        std::lock_guard<std::mutex> lk(mu_);
        return failed_;
    }
    // true when the stream failed because the queue limit was hit.
    bool overflowed() const {
        std::lock_guard<std::mutex> lk(mu_);
        return overflowed_;
    }

    // Consumer loop. Returns when close() was called and the queue is empty (or the stream has failed).
    //   send(data, len) -> bool : blocking write of the bytes; false = the connection is unusable
    //   check() -> bool         : client check, called when `poll` has passed since the last one (while bytes
    //                             flow and while nothing is to send); false = the client is gone
    // After a failure the loop sends nothing more and waits for close(), so that the caller sees the final
    // state of the request. Returns true if all bytes were sent.
    template <class SendFn, class CheckFn>
    bool drain(SendFn&& send, CheckFn&& check, std::chrono::milliseconds poll) {
        using Clk = std::chrono::steady_clock;
        Clk::time_point next_check = Clk::now() + poll;
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            bool ok = true;
            if (!buf_.empty()) {
                std::string chunk;
                chunk.swap(buf_);
                lk.unlock();
                ok = send(chunk.data(), chunk.size());
                lk.lock();
            } else if (closed_) {
                return !failed_;
            } else if (failed_) {
                cv_.wait(lk, [&]() { return closed_; });
                return false;
            } else {
                cv_.wait_until(lk, next_check, [&]() { return closed_ || !buf_.empty(); });
            }
            // No client check when the request has ended and all its bytes are sent.
            if (ok && !failed_ && !(closed_ && buf_.empty()) && Clk::now() >= next_check) {
                lk.unlock();
                ok = check();
                lk.lock();
                next_check = Clk::now() + poll;
            }
            if (!ok) {
                failed_ = true;
                buf_.clear();
            }
        }
    }

private:
    const size_t max_bytes_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::string buf_;
    bool closed_ = false;
    bool failed_ = false;
    bool overflowed_ = false;
};

}  // namespace mx
