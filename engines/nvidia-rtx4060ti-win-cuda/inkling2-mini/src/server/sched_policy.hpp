#pragma once
// Interleave of prefill chunks and decode rounds in the scheduler loop (ContinuousScheduler::worker_loop).
// Pure functions and plain data, no scheduler state: tested in tests/test_sched_policy.cpp.
//
// The loop of today (all values at their defaults): each iteration runs one decode round (a fused round of 2..4
// streams, or one single-stream step for each stream that is not in it), and each job in prefill gets one chunk.
// The switches below change only WHEN a chunk or a round runs. They change no chunk boundary and no launch of a
// given shape (the number of streams in a round can change, as it does with other arrival times).
//
//   INK4060_SCHED_DECODE_ROUNDS=k  (1..64, default 1)  k decode rounds for each prefill pass while a stream decodes
//   INK4060_SCHED_DECODE_PCT=p     (0..95, default 0)  the decode rounds between two prefill passes take at least
//                                                      p % of (decode + prefill) time while a stream decodes
//   INK4060_SCHED_SHORT_FIRST=n    (tokens, default 0) a job with at most n prompt tokens left to prefill runs all
//                                                      its chunks first, before the chunks of the other jobs and
//                                                      without a wait for the decode gate
//   INK4060_SCHED_PF_BURST=n       (1..64, default 1)  prefill passes for each decode round
//   INK4060_SCHED_PF_WIDTH=n       (0..4, default 0)   0: each job in prefill gets a chunk in a pass. n: only the n
//                                                      jobs with the least prompt tokens left get one (2 = one
//                                                      pair); a job that was held for 8 passes gets one too
//   INK4060_SCHED_QUEUE_ROUNDS=k   (1..64, default 1)  k decode rounds for each prefill pass while a request waits
//                                                      in the queue for a place and a stream decodes
//   INK4060_PF_SELF=m              (0..2, default 0)   self pair (needs INK4060_MOE_PF_BATCH=1): a job in prefill
//                                                      that has no partner job in the pass runs its next TWO
//                                                      chunks in lockstep with shared MoE launches. 1: only
//                                                      while no stream decodes; 2: always. The chunk boundaries
//                                                      and the launches of each chunk do not change; the job
//                                                      gets two chunks in the pass in place of one
// All are off (defaults) under INK4060_REFERENCE_KERNELS (a value that is not 0, the rule of the kernels:
// sched_reference_forced).
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace ink4060 {

struct SchedPolicy {
    int decode_rounds = 1;
    int decode_pct = 0;
    int short_first = 0;
    int pf_burst = 1;
    int pf_width = 0;
    int queue_rounds = 1;
    int pf_self = 0;   // not in any(): the pass order of the other jobs does not change
    // The decode gate can hold a prefill pass back.
    bool gated() const { return decode_rounds > 1 || decode_pct > 0; }
    // A value differs from the loop of today.
    bool any() const { return gated() || short_first > 0 || pf_burst > 1 || pf_width > 0 || queue_rounds > 1; }
};

// Integer value of a switch text: `def` for a null, empty or non-numeric text, else the value limited to lo..hi.
inline int sched_policy_int(const char* text, int def, int lo, int hi) {
    if (!text || !*text) return def;
    char* end = nullptr;
    const long v = std::strtol(text, &end, 10);
    if (end == text || *end != '\0') return def;
    return static_cast<int>(std::min<long>(hi, std::max<long>(lo, v)));
}

// The master switch from the text of INK4060_REFERENCE_KERNELS, with the rule of the kernels
// (reference_kernels_forced): on when atoi(text) is not 0. So "1", "2", "-1" and "1x" are on; not set, "", "0" and
// a text that is not a number are off.
inline bool sched_reference_forced(const char* text) { return text && std::atoi(text) != 0; }

// The policy from the switch texts (nullptr = not set). `reference` = text of INK4060_REFERENCE_KERNELS: a text
// that turns the master switch on (sched_reference_forced) gives the defaults.
inline SchedPolicy sched_policy_parse(const char* rounds, const char* pct, const char* short_first,
                                      const char* burst, const char* reference, const char* width = nullptr,
                                      const char* queue_rounds = nullptr, const char* pf_self = nullptr) {
    SchedPolicy p{};
    if (sched_reference_forced(reference)) return p;
    p.decode_rounds = sched_policy_int(rounds, 1, 1, 64);
    p.decode_pct = sched_policy_int(pct, 0, 0, 95);
    p.short_first = sched_policy_int(short_first, 0, 0, 1 << 20);
    p.pf_burst = sched_policy_int(burst, 1, 1, 64);
    p.pf_width = sched_policy_int(width, 0, 0, 4);
    p.queue_rounds = sched_policy_int(queue_rounds, 1, 1, 64);
    p.pf_self = sched_policy_int(pf_self, 0, 0, 2);
    return p;
}

// The policy from one line "rounds=<k> pct=<p> short=<n> burst=<n> width=<n> qrounds=<k> self=<m>" (file of INK4060_SCHED_CTL, a
// measurement aid: one test server runs several policies). A key that is not in the line has its default.
inline SchedPolicy sched_policy_from_text(const std::string& line, const char* reference) {
    std::string v[7];
    static const char* const kKeys[7] = {"rounds", "pct", "short", "burst", "width", "qrounds", "self"};
    std::istringstream in(line);
    std::string word;
    while (in >> word) {
        const size_t eq = word.find('=');
        if (eq == std::string::npos) continue;
        for (int k = 0; k < 7; ++k) {
            if (word.compare(0, eq, kKeys[k]) == 0) v[k] = word.substr(eq + 1);
        }
    }
    return sched_policy_parse(v[0].c_str(), v[1].c_str(), v[2].c_str(), v[3].c_str(), reference, v[4].c_str(),
                              v[5].c_str(), v[6].c_str());
}

inline std::string sched_policy_text(const SchedPolicy& p) {
    std::ostringstream o;
    o << "rounds=" << p.decode_rounds << " pct=" << p.decode_pct << " short=" << p.short_first
      << " burst=" << p.pf_burst;
    // The two later switches are in the text only when they are set: the text of the other policies stays.
    if (p.pf_width > 0) o << " width=" << p.pf_width;
    if (p.queue_rounds > 1) o << " qrounds=" << p.queue_rounds;
    if (p.pf_self > 0) o << " self=" << p.pf_self;
    return o.str();
}

// Decode work since the last prefill pass (scheduler thread only).
struct SchedGateState {
    int rounds_since_pf = 0;          // iterations with a decode round and no prefill step
    double decode_ms_since_pf = 0.0;  // time of these rounds
    double last_pf_pass_ms = 0.0;     // prefill time of the last iteration that ran a prefill step
};

// Decode rounds for each prefill pass. `queue_waits` = a request is in the queue and cannot start now (no free
// place): INK4060_SCHED_QUEUE_ROUNDS applies, so that a decoding stream ends its turn and frees its place sooner.
inline int sched_gate_rounds(const SchedPolicy& p, bool queue_waits) {
    return (queue_waits && p.queue_rounds > p.decode_rounds) ? p.queue_rounds : p.decode_rounds;
}

// True when the prefill pass of this iteration can run. `decoders` = streams in decode now; `cur_round_ms` = time
// of the decode round of this iteration (the fused round that ran, or the last single step as the estimate).
inline bool sched_prefill_gate_open(const SchedPolicy& p, const SchedGateState& g, size_t decoders,
                                    double cur_round_ms, bool queue_waits = false) {
    const int rounds = sched_gate_rounds(p, queue_waits);
    if ((rounds <= 1 && p.decode_pct <= 0) || decoders == 0) return true;
    if (g.rounds_since_pf + 1 < rounds) return false;
    if (p.decode_pct > 0) {
        const double need = g.last_pf_pass_ms * static_cast<double>(p.decode_pct) /
                            static_cast<double>(100 - p.decode_pct);
        if (g.decode_ms_since_pf + cur_round_ms < need) return false;
    }
    return true;
}

// Update of the gate state at the end of an iteration. `prefill_ran` / `prefill_ms`: the chunks of the gated pass
// only (not the chunks of the short-turn-first rule, which the gate does not hold: they must not reset the count,
// or a flow of short requests keeps a long prefill out for ever).
inline void sched_gate_after_iteration(SchedGateState& g, bool prefill_ran, double prefill_ms, bool decode_ran,
                                       double decode_ms) {
    if (prefill_ran) {
        g.rounds_since_pf = 0;
        g.decode_ms_since_pf = 0.0;
        g.last_pf_pass_ms = prefill_ms;
    } else if (decode_ran) {
        ++g.rounds_since_pf;
        g.decode_ms_since_pf += decode_ms;
    }
}

// Short-turn-first: index of the job to prefill to its end now, or `none`. remaining[i] = prompt tokens that job
// i has left to prefill (0 or less: the job is not in prefill, or it had its turn). The job with the least tokens
// left wins; the lower index wins a tie.
constexpr size_t kNoShortJob = static_cast<size_t>(-1);
inline size_t sched_short_pick(const SchedPolicy& p, const std::vector<int>& remaining) {
    size_t best = kNoShortJob;
    if (p.short_first <= 0) return best;
    for (size_t i = 0; i < remaining.size(); ++i) {
        const int r = remaining[i];
        if (r <= 0 || r > p.short_first) continue;
        if (best == kNoShortJob || r < remaining[best]) best = i;
    }
    return best;
}

// INK4060_SCHED_PF_WIDTH: the jobs in prefill that get a chunk in this pass. remaining[i] = prompt tokens that job
// i has left to prefill (0 or less: the job is not in prefill or takes no prefill action in this pass). held[i] =
// passes in a row in which this rule held job i back (a missing entry is 0). Result: take[i] != 0 for the jobs that
// run. The pf_width jobs with the least tokens left run (the lower index wins a tie): short turns first, and long
// prompts two at a time, so that the first of them decode sooner. A job held for kPfWidthMaxHeld passes runs too,
// so no job waits without limit behind a flow of shorter jobs.
constexpr int kPfWidthMaxHeld = 8;
inline std::vector<char> sched_pf_width_pick(const SchedPolicy& p, const std::vector<int>& remaining,
                                             const std::vector<int>& held) {
    std::vector<char> take(remaining.size(), 0);
    size_t in_prefill = 0;
    for (const int r : remaining) in_prefill += (r > 0) ? 1 : 0;
    if (p.pf_width <= 0 || in_prefill <= static_cast<size_t>(p.pf_width)) {
        for (size_t i = 0; i < remaining.size(); ++i) take[i] = (remaining[i] > 0) ? 1 : 0;
        return take;
    }
    for (int n = 0; n < p.pf_width; ++n) {
        size_t best = remaining.size();
        for (size_t i = 0; i < remaining.size(); ++i) {
            if (remaining[i] <= 0 || take[i]) continue;
            if (best == remaining.size() || remaining[i] < remaining[best]) best = i;
        }
        take[best] = 1;
    }
    for (size_t i = 0; i < remaining.size(); ++i) {
        if (remaining[i] > 0 && !take[i] && i < held.size() && held[i] >= kPfWidthMaxHeld) take[i] = 1;
    }
    return take;
}

// INK4060_PF_SELF: a job in prefill with no partner job runs its next two chunks as a self pair in this pass.
inline bool sched_pf_self_now(const SchedPolicy& p, size_t decoders) {
    return p.pf_self >= 2 || (p.pf_self == 1 && decoders == 0);
}

// Number of prefill passes of this iteration.
inline int sched_prefill_passes(const SchedPolicy& p, bool gate_open, size_t decoders) {
    if (!gate_open) return 1;   // the pass still runs for the decode steps; its prefill jobs are passed over
    return (decoders > 0) ? std::max(1, p.pf_burst) : 1;
}

}  // namespace ink4060
