#pragma once

#include "engine/ink4060_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace ink4060 {

// Diagnostic per-round timing of DSpark speculative decoding (CLI --round-profile).
// Backend-agnostic: uses ops::event_* for GPU timing and std::chrono::steady_clock for host timing.
class RoundProfiler {
public:
    enum Part : int {
        DraftWall = 0,
        DraftPrep,
        DraftGpu,
        VerifyWall,
        VerifyPrep,
        VerifyGpu,
        VerifyWait,
        VerifyPost,
        IngestWall,
        IngestGpu,
        RoundWall,
        NumParts
    };
    static constexpr int kMaxWays = 4;

    RoundProfiler() = default;
    ~RoundProfiler() {
        for (DeviceEventHandle e : pool_) ops::event_destroy(e);
        for (const Pending& p : pending_) {
            ops::event_destroy(p.ev0);
            ops::event_destroy(p.ev1);
        }
    }
    RoundProfiler(const RoundProfiler&) = delete;
    RoundProfiler& operator=(const RoundProfiler&) = delete;

    using Clock = std::chrono::steady_clock;
    static double ms_since(Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    void reset() {
        resolve(true);
        for (auto& w : ways_) w = WayStats{};
        clear_round();
    }

    void begin_round(int ways) {
        clear_round();
        cur_ways_ = std::clamp(ways, 1, kMaxWays);
        in_round_ = true;
    }
    bool in_round() const { return in_round_; }

    void note_capture() { captured_ = true; }

    void add_host(Part p, double ms) {
        if (in_round_) cur_[p] += ms;
    }

    void gpu_begin(Part p, DeviceStreamHandle s) {
        if (!in_round_) return;
        open_part_ = p;
        open_ev0_ = take_event();
        if (open_ev0_) ops::event_record(open_ev0_, s);
    }
    void gpu_end(Part p, DeviceStreamHandle s) {
        if (!in_round_ || open_ev0_ == nullptr || open_part_ != p) return;
        DeviceEventHandle ev1 = take_event();
        if (ev1) {
            ops::event_record(ev1, s);
            pending_.push_back({p, open_ev0_, ev1});
        } else {
            pool_.push_back(open_ev0_);
        }
        open_ev0_ = nullptr;
    }

    void end_round(const int* accepted_drafts, const int* emitted) {
        if (!in_round_) return;
        resolve(true);
        WayStats& w = ways_[cur_ways_ - 1];
        if (captured_) {
            ++w.skipped;
        } else {
            ++w.rounds;
            for (int p = 0; p < NumParts; ++p) {
                w.sum[p] += cur_[p];
            }
            for (int s = 0; s < cur_ways_; ++s) {
                w.acc_drafts[s] += accepted_drafts ? accepted_drafts[s] : 0;
                w.emitted[s] += emitted ? emitted[s] : 0;
            }
        }
        clear_round();
    }

    void print(const char* label) const {
        static const char* kNames[NumParts] = {
            "draft_wall", "draft_prep", "draft_gpu", "verify_wall", "verify_prep", "verify_gpu",
            "verify_wait", "verify_post", "ingest_wall", "ingest_gpu", "round_wall"};
        for (int wi = 0; wi < kMaxWays; ++wi) {
            const WayStats& w = ways_[wi];
            if (w.rounds == 0 && w.skipped == 0) continue;
            const double n = std::max<double>(1.0, static_cast<double>(w.rounds));
            std::printf("  [ROUND-PROFILE %s | %d-way] rounds=%llu (skipped capture rounds=%llu)\n", label, wi + 1,
                        static_cast<unsigned long long>(w.rounds), static_cast<unsigned long long>(w.skipped));
            std::printf("    mean ms/round:");
            for (int p = 0; p < NumParts; ++p) std::printf(" %s=%.3f", kNames[p], w.sum[p] / n);
            std::printf("\n");
            const double accounted = (w.sum[DraftWall] + w.sum[VerifyWall] + w.sum[IngestWall]) / n;
            std::printf("    host_other (round_wall - draft_wall - verify_wall - ingest_wall) = %.3f ms | "
                        "verify launch+sync overhead (verify_wait - verify_gpu) = %.3f ms | "
                        "draft host overhead (draft_wall - draft_gpu) = %.3f ms\n",
                        w.sum[RoundWall] / n - accounted,
                        (w.sum[VerifyWait] - w.sum[VerifyGpu]) / n,
                        (w.sum[DraftWall] - w.sum[DraftGpu]) / n);
            std::printf("    per stream per round: accepted_drafts=[");
            for (int s = 0; s <= wi; ++s) std::printf("%s%.3f", s ? ", " : "", w.acc_drafts[s] / n);
            std::printf("] emitted_tokens=[");
            double tot_em = 0.0;
            for (int s = 0; s <= wi; ++s) {
                std::printf("%s%.3f", s ? ", " : "", w.emitted[s] / n);
                tot_em += w.emitted[s];
            }
            const double wall_s = w.sum[RoundWall] / 1000.0;
            std::printf("] | total emitted/round=%.3f | tok/s from round_wall=%.2f\n",
                        tot_em / n, wall_s > 0.0 ? tot_em / wall_s : 0.0);
        }
        std::fflush(stdout);
    }

private:
    struct Pending {
        Part part;
        DeviceEventHandle ev0;
        DeviceEventHandle ev1;
    };
    struct WayStats {
        uint64_t rounds = 0;
        uint64_t skipped = 0;
        double sum[NumParts] = {};
        double acc_drafts[kMaxWays] = {};
        double emitted[kMaxWays] = {};
    };

    DeviceEventHandle take_event() {
        if (!pool_.empty()) {
            DeviceEventHandle e = pool_.back();
            pool_.pop_back();
            return e;
        }
        return ops::event_create();
    }

    void resolve(bool wait) {
        for (const Pending& p : pending_) {
            if (wait) ops::event_sync(p.ev1);
            float ms = 0.0f;
            if (ops::event_elapsed_ms(p.ev0, p.ev1, ms)) cur_[p.part] += ms;
            pool_.push_back(p.ev0);
            pool_.push_back(p.ev1);
        }
        pending_.clear();
        if (open_ev0_) {
            pool_.push_back(open_ev0_);
            open_ev0_ = nullptr;
        }
    }

    void clear_round() {
        for (double& v : cur_) v = 0.0;
        captured_ = false;
        in_round_ = false;
        cur_ways_ = 1;
    }

    WayStats ways_[kMaxWays];
    double cur_[NumParts] = {};
    int cur_ways_ = 1;
    bool in_round_ = false;
    bool captured_ = false;
    Part open_part_ = DraftWall;
    DeviceEventHandle open_ev0_ = nullptr;
    std::vector<DeviceEventHandle> pool_;
    std::vector<Pending> pending_;
};

}  // namespace ink4060
