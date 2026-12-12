// Prefill node S1 of the multi-stream engine (docs/idea-log-S1.md). Host code only: switches, rules, counters.
// (The name "node S1" in src/spec/ and in BatchEngine is the sampled speculative round. It is another node.)
//
// (a) MX_S1_SCRATCH (default 1). The attention key scratch of the engine has heads x maxkeys FP32 places per row.
//     Before this node it had one row for each row of the largest prefill chunk. The readers of the scratch are:
//       - the kernels of a decode round and of a verify round (rows of the round only);
//       - the reference kernels k_attn and k_attn_v2 of a prefill chunk (one scratch row per chunk row and head);
//       - the fast prefill kernels of attention definition 1 (k_fast_attn2, k_fast_attn_logits and _values);
//       - k_fast_attn3 (MX_FAST_ATTN3_REG=0);
//       - the compare mode MX_FAST_CHECK=1 (it runs the reference kernel after each fast kernel).
//     The default prefill kernels of attention definition 2 (k_fast_attn3r, k_fast_attn4f and 4n, k_fast_attn5) do
//     not read it. So when these kernels are the ones that run a prefill chunk, the scratch gets the rows of the
//     largest round (and not fewer than kS1MinScratchRows: a chunk below mx::kAttnMinRows rows runs on the
//     reference kernel). In each other configuration the scratch keeps the chunk rows (the reason is counted).
//     A prefill chunk that falls to the reference kernel with more rows than the scratch has stops with an error
//     (src/engine/ref_engine.cu, mark "S1 hook"); with the conditions of s1_plan only a buffer that is not 16-byte
//     aligned can cause that.
// (b) MX_S1_CHUNK (rows, default 4096, 0 = off). When the scratch has the round rows, the engine takes prefill
//     chunks of this number of rows. The scheduler sends them only while no stream decodes
//     (mx::prefill_chunk_limit, src/sched/scheduler.hpp); the server option --chunk stays the size while streams
//     decode. No output bit depends on the chunk split (docs/idea-log-S1.md section 3).
//     MX_S1_BUSY (default 1, set by the task owner at the integration; a proposal of the node): 1 = the scheduler sends the larger
//     chunk while streams decode too, when the step has the chunks left for it (docs/idea-log-S1.md section 8).
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "engine/fast_nodes.hpp"

namespace mx {

inline constexpr int kS1ChunkDefault = 4096;
inline constexpr int kS1ChunkMax = 16384;                // most rows that MX_S1_CHUNK accepts
inline constexpr int kS1MinScratchRows = kAttnMinRows;   // a chunk below kAttnMinRows rows reads the scratch

struct S1Switches {
    bool scratch = true;             // MX_S1_SCRATCH
    int64_t chunk = kS1ChunkDefault; // MX_S1_CHUNK
    bool busy = true;                // MX_S1_BUSY (default 1 since the integration, task owner 2026-12-12: without it
                                     // only the first stream of a cold start of N prompts gets the larger chunk)
};

// Reads the switches. `get(name)` returns the value of an environment variable or nullptr.
template <class Get>
S1Switches read_s1_switches(Get get) {
    S1Switches s;
    if (const char* v = get("MX_S1_SCRATCH"); v && *v) {
        if (!((v[0] == '0' || v[0] == '1') && v[1] == 0)) throw std::runtime_error("MX_S1_SCRATCH must be 0 or 1");
        s.scratch = v[0] == '1';
    }
    if (const char* v = get("MX_S1_BUSY"); v && *v) {
        if (!((v[0] == '0' || v[0] == '1') && v[1] == 0)) throw std::runtime_error("MX_S1_BUSY must be 0 or 1");
        s.busy = v[0] == '1';
    }
    if (const char* v = get("MX_S1_CHUNK"); v && *v) {
        int64_t n = 0;
        for (const char* c = v; *c; ++c) {
            if (*c < '0' || *c > '9' || n > kS1ChunkMax) throw std::runtime_error("MX_S1_CHUNK must be a row count, 0 (off) to 16384");
            n = n * 10 + (*c - '0');
        }
        if (n > kS1ChunkMax) throw std::runtime_error("MX_S1_CHUNK must be a row count, 0 (off) to 16384");
        s.chunk = n;
    }
    return s;
}

// Why the key scratch has the rows that it has. kS1Round: the rows of a round. Each other value: the chunk rows.
enum S1ScratchWhy {
    kS1Round = 0,
    kS1WhySwitch,    // MX_S1_SCRATCH=0
    kS1WhyAttnDef,   // attention definition 1: its fast prefill kernels read the scratch
    kS1WhyKernel,    // MX_REF=1, MX_FAST_ATTN=0 or MX_FAST_ATTN3_REG=0: a kernel that reads the scratch runs each chunk
    kS1WhyCheck,     // MX_FAST_CHECK=1: the compare run of the reference kernel reads the scratch
    kS1WhyShape,     // the head counts, a cache capacity or the position range sends a chunk to the reference kernel
    kS1WhyNoGain,    // the largest round has as many rows as the largest chunk, or more
    kS1WhyCount
};
inline const char* s1_scratch_why_name(int why) {
    constexpr const char* names[kS1WhyCount] = {"round_rows", "switch", "attn_def", "kernel", "check", "shape", "no_gain"};
    return why >= 0 && why < kS1WhyCount ? names[why] : "?";
}
// Why the engine takes, or does not take, the larger prefill chunk.
enum S1ChunkWhy {
    kS1ChunkOn = 0,
    kS1ChunkNotAsked,   // the caller of the engine did not ask for it (BatchOptions::idle_chunk is false)
    kS1ChunkSwitch,     // MX_S1_CHUNK is 0 or not above the chunk rows of the caller
    kS1ChunkScratch,    // the key scratch has the chunk rows: a larger chunk would make it larger
    kS1ChunkWhyCount
};
inline const char* s1_chunk_why_name(int why) {
    constexpr const char* names[kS1ChunkWhyCount] = {"on", "not_asked", "switch", "scratch"};
    return why >= 0 && why < kS1ChunkWhyCount ? names[why] : "?";
}

// What the engine knows when it sizes its buffers.
struct S1Facts {
    int attn_def = 1;         // BatchOptions::attn_def
    bool attn_on = false;     // NodeSwitches::on[kNkAttn] (false with MX_REF=1 or MX_FAST_ATTN=0)
    bool attn3_reg = false;   // NodeSwitches::attn3_reg
    bool check = false;       // NodeSwitches::check
    int heads = 0, kv_heads = 0, window = 0;
    int64_t local_cap = 0;    // slots of the cache of a local layer
    int64_t stream_ctx = 0;   // slots of the cache of a global layer = most positions of a stream
    int max_chunk = 0;        // BatchOptions::max_chunk
    int max_round_rows = 0;   // BatchOptions::max_round_rows after its default
    bool idle_chunk = false;  // BatchOptions::idle_chunk
};

struct S1Plan {
    int scratch_why = kS1WhySwitch;
    int chunk_why = kS1ChunkNotAsked;
    int idle_chunk = 0;         // rows of the larger prefill chunk; 0: the engine takes chunks of max_chunk rows only
    int max_rows = 0;           // rows of the work buffers of the engine
    int64_t scratch_rows = 0;   // rows of the attention key scratch
};

// The conditions under which mx::FastNodes::attn_v2 runs each prefill chunk of kAttnMinRows rows or more on a
// kernel that does not read the scratch (the list of its fallbacks, src/engine/fast_nodes.cuh). `rows` is the
// largest chunk that the engine can get. The alignment of the buffers is not known here (see the file head).
constexpr int s1_scratch_why(const S1Switches& sw, const S1Facts& f, int64_t rows) {
    if (!sw.scratch) return kS1WhySwitch;
    if (f.attn_def != 2) return kS1WhyAttnDef;
    if (!f.attn_on || !f.attn3_reg) return kS1WhyKernel;
    if (f.check) return kS1WhyCheck;
    // A chunk has at most stream_ctx rows.
    const int64_t r = rows < f.stream_ctx ? rows : f.stream_ctx;
    if (f.heads != 3 * f.kv_heads || f.window < 1 || r < 1) return kS1WhyShape;
    // A local layer and a global layer, at the first and at the last chunk position of a stream.
    const int64_t last = f.stream_ctx - r;
    if (!key_runs_ok(0, r, f.window, f.local_cap) || !key_runs_ok(last, r, f.window, f.local_cap) || !attn3r_ok(last, r, f.local_cap) ||
        !key_runs_ok(0, r, 0, f.stream_ctx) || !key_runs_ok(last, r, 0, f.stream_ctx) || !attn3r_ok(last, r, f.stream_ctx))
        return kS1WhyShape;
    return kS1Round;
}

constexpr S1Plan s1_plan(const S1Switches& sw, const S1Facts& f) {
    S1Plan p{};
    const int base_rows = f.max_chunk > f.max_round_rows ? f.max_chunk : f.max_round_rows;
    const int64_t round_rows = f.max_round_rows > kS1MinScratchRows ? f.max_round_rows : kS1MinScratchRows;
    const bool want = f.idle_chunk && sw.chunk > f.max_chunk;
    // The conditions hold for the largest chunk that the engine would take.
    const int64_t most = want && sw.chunk > base_rows ? sw.chunk : base_rows;
    p.scratch_why = s1_scratch_why(sw, f, most);
    const bool on = want && p.scratch_why == kS1Round;
    p.chunk_why = !f.idle_chunk ? kS1ChunkNotAsked : (!want ? kS1ChunkSwitch : (on ? kS1ChunkOn : kS1ChunkScratch));
    p.idle_chunk = on ? static_cast<int>(sw.chunk) : 0;
    p.max_rows = p.idle_chunk > base_rows ? p.idle_chunk : base_rows;
    if (p.scratch_why == kS1Round && round_rows >= p.max_rows) p.scratch_why = kS1WhyNoGain;
    p.scratch_rows = p.scratch_why == kS1Round ? round_rows : p.max_rows;
    return p;
}

// Bytes of a key scratch of `rows` rows.
constexpr int64_t s1_scratch_bytes(int64_t rows, int heads, int64_t maxkeys) { return rows * heads * maxkeys * 4; }

struct S1Counters {
    uint64_t chunks = 0, rows = 0;           // prefill chunks of the engine and their rows
    uint64_t big_chunks = 0, big_rows = 0;   // of them: chunks with more rows than BatchOptions::max_chunk
};

// One JSON line. maxkeys: key places of one scratch row.
inline std::string s1_stats_json(const S1Switches& sw, const S1Facts& f, const S1Plan& p, const S1Counters& c, int64_t maxkeys) {
    const double G = 1073741824.0;
    const int base_rows = f.max_chunk > f.max_round_rows ? f.max_chunk : f.max_round_rows;
    char buf[640];
    std::snprintf(buf, sizeof(buf),
                  "{\"mx_s1_stats\": 1, \"MX_S1_SCRATCH\": %d, \"MX_S1_CHUNK\": %lld, \"MX_S1_BUSY\": %d, \"scratch_why\": \"%s\", \"scratch_rows\": %lld, "
                  "\"scratch_gib\": %.3f, \"scratch_gib_chunk_rows\": %.3f, \"chunk_why\": \"%s\", \"idle_chunk\": %d, \"max_chunk\": %d, "
                  "\"max_rows\": %d, \"prefill_chunks\": %llu, \"prefill_rows\": %llu, \"big_chunks\": %llu, \"big_rows\": %llu}",
                  sw.scratch ? 1 : 0, static_cast<long long>(sw.chunk), sw.busy ? 1 : 0, s1_scratch_why_name(p.scratch_why), static_cast<long long>(p.scratch_rows),
                  static_cast<double>(s1_scratch_bytes(p.scratch_rows, f.heads, maxkeys)) / G,
                  static_cast<double>(s1_scratch_bytes(base_rows, f.heads, maxkeys)) / G, s1_chunk_why_name(p.chunk_why), p.idle_chunk, f.max_chunk,
                  p.max_rows, static_cast<unsigned long long>(c.chunks), static_cast<unsigned long long>(c.rows),
                  static_cast<unsigned long long>(c.big_chunks), static_cast<unsigned long long>(c.big_rows));
    return buf;
}

}  // namespace mx
