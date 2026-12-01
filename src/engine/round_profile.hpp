#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace ink4060 {

// Diagnostic per-round timing of DSpark speculative decoding (CLI --round-profile).
// It is attached to ModelRunner / DSparkDrafter only on request; with no profiler attached the engine
// takes one null-pointer branch per call and the CUDA Graphs are identical.
//
// Method:
//  * Host parts use std::chrono::steady_clock on the CPU thread. Calls that end in cudaStreamSynchronize
//    (draft, verify) therefore include the device time they wait for.
//  * GPU parts use a cudaEvent pair on the compute stream immediately before and after one CUDA Graph
//    launch (or the same eager enqueue when no graph is used). Events are never recorded while the stream
//    is capturing, so the graphs do not change. The value is the device time of the whole graph replay
//    (kernels plus the gaps between them), not of single kernels.
//  * end_round() waits for the last event of the round (cudaEventSynchronize). This is the only extra
//    sync. In the multi-stream path the next draft already syncs at its start (dirty f_rnn), so the
//    added wait changes little; in the single-stream path it removes the overlap of the asynchronous
//    ingest with the host work of the next round (a few microseconds of host enqueue).
//  * A round in which a CUDA Graph was captured is counted in `skipped` and not in the means.
class RoundProfiler {
public:
    enum Part : int {
        DraftWall = 0,  // host wall time of draft_block / draft_block_multi (includes its final sync)
        DraftPrep,      // host time inside the draft call before the graph launch (H2D uploads, f_rnn sync)
        DraftGpu,       // cudaEvent time of the draft graph replay (or eager draft enqueue)
        VerifyWall,     // host wall time of verify_block / verify_block_multi (includes its sync)
        VerifyPrep,     // host time inside verify before the graph launch (meta, block tables, embeddings)
        VerifyGpu,      // cudaEvent time of the verify graph replay (or eager verify enqueue)
        VerifyWait,     // host time from the end of the launch enqueue to the return of the verify sync
        VerifyPost,     // host time after the verify sync (acceptance, rewind enqueue)
        IngestWall,     // host wall time of all ingest_context_taps calls of the round (enqueue + syncs)
        IngestGpu,      // cudaEvent time of all ingest work of the round
        RoundWall,      // host wall time of the full round
        NumParts
    };
    static constexpr int kMaxWays = 4;

    RoundProfiler() = default;
    ~RoundProfiler() {
        for (cudaEvent_t e : pool_) cudaEventDestroy(e);
        for (const Pending& p : pending_) {
            cudaEventDestroy(p.ev0);
            cudaEventDestroy(p.ev1);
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

    // Start a round of `ways` streams (1..4). Parts recorded until end_round() belong to it.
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

    // GPU event pair; gpu_end() must follow gpu_begin() for the same part on the same stream.
    void gpu_begin(Part p, cudaStream_t s) {
        if (!in_round_) return;
        open_part_ = p;
        open_ev0_ = take_event();
        cudaEventRecord(open_ev0_, s);
    }
    void gpu_end(Part p, cudaStream_t s) {
        if (!in_round_ || open_ev0_ == nullptr || open_part_ != p) return;
        cudaEvent_t ev1 = take_event();
        cudaEventRecord(ev1, s);
        pending_.push_back({p, open_ev0_, ev1});
        open_ev0_ = nullptr;
    }

    // Close the round. `accepted_drafts[s]` and `emitted[s]` are per stream (s < ways).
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
        cudaEvent_t ev0;
        cudaEvent_t ev1;
    };
    struct WayStats {
        uint64_t rounds = 0;
        uint64_t skipped = 0;
        double sum[NumParts] = {};
        double acc_drafts[kMaxWays] = {};
        double emitted[kMaxWays] = {};
    };

    cudaEvent_t take_event() {
        if (!pool_.empty()) {
            cudaEvent_t e = pool_.back();
            pool_.pop_back();
            return e;
        }
        cudaEvent_t e = nullptr;
        cudaEventCreate(&e);
        return e;
    }

    void resolve(bool wait) {
        for (const Pending& p : pending_) {
            if (wait) cudaEventSynchronize(p.ev1);
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, p.ev0, p.ev1) == cudaSuccess) cur_[p.part] += ms;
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
    cudaEvent_t open_ev0_ = nullptr;
    std::vector<cudaEvent_t> pool_;
    std::vector<Pending> pending_;
};

}  // namespace ink4060
