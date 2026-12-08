#pragma once
// Interleave of prefill chunks and decode rounds in the scheduler loop (ContinuousScheduler::worker_loop).
// Pure functions and plain data, no scheduler state: tested in tests/test_sched_policy.cpp.
//
// The loop of today (all values at their defaults): each iteration runs one decode round (a fused round of 2..4
// streams, or one single-stream step for each stream that is not in it), and each job in prefill gets one chunk.
// The switches below change only WHEN a chunk or a round runs. They do not change a launch of a decode round.
// INK4060_SCHED_PF_QUANTUM and INK4060_SCHED_TAIL_MIN also change the chunk boundaries of a prefill (other launch
// shapes: the output can change as it does for a prompt that continues from the prefix cache).
//
//   INK4060_SCHED_DECODE_ROUNDS=k  (1..64, default 1)  k decode rounds for each prefill pass while a stream decodes
//   INK4060_SCHED_DECODE_PCT=p     (0..95, default 0)  the decode rounds between two prefill passes take at least
//                                                      p % of (decode + prefill) time while a stream decodes
//   INK4060_SCHED_SHORT_FIRST=n    (tokens, default 0) a job with at most n prompt tokens left to prefill runs all
//                                                      its chunks first, before the chunks of the other jobs and
//                                                      without a wait for the decode gate
//   INK4060_SCHED_PF_QUANTUM=n     (tokens, default 0) chunk size while a stream decodes (multiple of 128, less
//                                                      than the chunk size of the server)
//   INK4060_SCHED_PF_BURST=n       (1..64, default 1)  prefill passes for each decode round
//   INK4060_SCHED_TAIL_MIN=n       (17..512, default 0) the last cache checkpoint of a prompt is put so that the
//                                                      final chunk (the one that gives the first token) has
//                                                      n .. n + 15 rows, not 1 .. 16. Other launch shapes for
//                                                      the last prompt tokens: the output can change. Limits: the
//                                                      final chunk is still shorter when the system prefix or
//                                                      the cached prefix ends after the new position; with a
//                                                      quantum the value is used only if n + 15 <= quantum.
// All are off (defaults) under INK4060_REFERENCE_KERNELS=1.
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
    int pf_quantum = 0;
    int pf_burst = 1;
    int tail_min = 0;
    // The decode gate can hold a prefill pass back.
    bool gated() const { return decode_rounds > 1 || decode_pct > 0; }
    // A value differs from the loop of today.
    bool any() const { return gated() || short_first > 0 || pf_quantum > 0 || pf_burst > 1 || tail_min > 0; }
};

// Integer value of a switch text: `def` for a null, empty or non-numeric text, else the value limited to lo..hi.
inline int sched_policy_int(const char* text, int def, int lo, int hi) {
    if (!text || !*text) return def;
    char* end = nullptr;
    const long v = std::strtol(text, &end, 10);
    if (end == text || *end != '\0') return def;
    return static_cast<int>(std::min<long>(hi, std::max<long>(lo, v)));
}

// Chunk size while a stream decodes: a multiple of 128 in 128 .. chunk - 128, else 0 (off).
inline int sched_policy_quantum(int value, int chunk) {
    const int q = (value / 128) * 128;
    return (q >= 128 && q < chunk) ? q : 0;
}

// Least rows of the final chunk: 17 .. min(512, chunk / 2), else 0 (off).
inline int sched_policy_tail_min(int value, int chunk) {
    return (value >= 17 && value <= 512 && value * 2 <= chunk) ? value : 0;
}

// Position of the last cache checkpoint of a prompt of total_tokens (a multiple of block_tokens; the caller uses
// it only when it is at least one block and after the present position). tail_min 0: the last block boundary
// before the last token, as before.
inline int sched_last_checkpoint_pos(int total_tokens, int tail_min, int block_tokens) {
    const int back = (tail_min > 0) ? tail_min : 1;
    if (total_tokens < back) return 0;
    return ((total_tokens - back) / block_tokens) * block_tokens;
}

// The policy from the switch texts (nullptr = not set). `reference` = text of INK4060_REFERENCE_KERNELS: the
// value "1" gives the defaults. `chunk` = prefill chunk size of the server.
inline SchedPolicy sched_policy_parse(const char* rounds, const char* pct, const char* short_first,
                                      const char* quantum, const char* burst, const char* reference, int chunk,
                                      const char* tail_min = nullptr) {
    SchedPolicy p{};
    if (reference && std::string(reference) == "1") return p;
    p.decode_rounds = sched_policy_int(rounds, 1, 1, 64);
    p.decode_pct = sched_policy_int(pct, 0, 0, 95);
    p.short_first = sched_policy_int(short_first, 0, 0, 1 << 20);
    p.pf_quantum = sched_policy_quantum(sched_policy_int(quantum, 0, 0, 1 << 20), chunk);
    p.pf_burst = sched_policy_int(burst, 1, 1, 64);
    p.tail_min = sched_policy_tail_min(sched_policy_int(tail_min, 0, 0, 1 << 20), chunk);
    // A final chunk of tail_min .. tail_min + 15 rows must fit in one chunk of the quantum.
    if (p.pf_quantum > 0 && p.tail_min + 15 > p.pf_quantum) p.tail_min = 0;
    return p;
}

// The policy from one line "rounds=<k> pct=<p> short=<n> quantum=<n> burst=<n> tail=<n>" (file of INK4060_SCHED_CTL, a
// measurement aid: one test server runs several policies). A key that is not in the line has its default.
inline SchedPolicy sched_policy_from_text(const std::string& line, const char* reference, int chunk) {
    std::string v[6];
    static const char* const kKeys[6] = {"rounds", "pct", "short", "quantum", "burst", "tail"};
    std::istringstream in(line);
    std::string word;
    while (in >> word) {
        const size_t eq = word.find('=');
        if (eq == std::string::npos) continue;
        for (int k = 0; k < 6; ++k) {
            if (word.compare(0, eq, kKeys[k]) == 0) v[k] = word.substr(eq + 1);
        }
    }
    return sched_policy_parse(v[0].c_str(), v[1].c_str(), v[2].c_str(), v[3].c_str(), v[4].c_str(), reference, chunk,
                              v[5].c_str());
}

inline std::string sched_policy_text(const SchedPolicy& p) {
    std::ostringstream o;
    o << "rounds=" << p.decode_rounds << " pct=" << p.decode_pct << " short=" << p.short_first
      << " quantum=" << p.pf_quantum << " burst=" << p.pf_burst << " tail=" << p.tail_min;
    return o.str();
}

// Decode work since the last prefill pass (scheduler thread only).
struct SchedGateState {
    int rounds_since_pf = 0;          // iterations with a decode round and no prefill step
    double decode_ms_since_pf = 0.0;  // time of these rounds
    double last_pf_pass_ms = 0.0;     // prefill time of the last iteration that ran a prefill step
};

// True when the prefill pass of this iteration can run. `decoders` = streams in decode now; `cur_round_ms` = time
// of the decode round of this iteration (the fused round that ran, or the last single step as the estimate).
inline bool sched_prefill_gate_open(const SchedPolicy& p, const SchedGateState& g, size_t decoders,
                                    double cur_round_ms) {
    if (!p.gated() || decoders == 0) return true;
    if (g.rounds_since_pf + 1 < p.decode_rounds) return false;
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

// Prefill chunk size of this iteration.
inline int sched_prefill_chunk(const SchedPolicy& p, int chunk, size_t decoders) {
    return (p.pf_quantum > 0 && decoders > 0) ? p.pf_quantum : chunk;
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

// Number of prefill passes of this iteration.
inline int sched_prefill_passes(const SchedPolicy& p, bool gate_open, size_t decoders) {
    if (!gate_open) return 1;   // the pass still runs for the decode steps; its prefill jobs are passed over
    return (decoders > 0) ? std::max(1, p.pf_burst) : 1;
}

}  // namespace ink4060
