// mx_decode: the protocol decode cell without HTTP (node N1), and its correctness gate.
//
// Usage: mx_decode --model DIR --ids FILE [common options] MODE
// Common options:
//   --expert-weights hf|bf16|exact   definition of the NVFP4 expert weight (default hf, as mx_ref)
//   --chunk N                        prefill chunk rows (default 256)
//   --stream-ctx N                   most positions of one stream (default: the longest sequence, rounded up)
//   --mem-limit-gib X                most device memory (default 30)
//   --pool-tokens N                  size of the KV pool (default 0: the largest pool below the limit)
//   --kv-backend auto|mapped|fixed   global KV region (default auto)
//   --attn-def 1|2                   D5 hook: definition of the attention numerics (default 1; 2: EngineOptions::attn_def = 2
//                                    and BatchOptions::attn_def = 2, the reference is MX_REF=1 --ref-single --attn-def 2)
// Sequences: each one is a part of the token id file (the file is read as a ring when the part is longer).
//   --seq OFF:LEN:NEW:START          prompt = LEN tokens from offset OFF; NEW greedy tokens; the sequence can
//                                    start at round START or later (batch mode). Can be given many times.
//   --auto N --ctx LEN --new NEW     N sequences: OFF = i x 977, the given LEN and NEW, START 0
// Modes:
//   --ref-single --trace-dir DIR     each sequence alone on the single-stream engine (RefEngine, the code of
//                                    mx_ref; run it with MX_REF=1 for the reference path). Writes
//                                    DIR/seq_<i>.trace: one line per generated token:
//                                    step token hash-of-the-logit-row bits-of-the-largest-logit
//   --batch --streams N --trace-dir DIR
//                                    the multi-stream engine with N slots: a sequence starts when a slot is free
//                                    (prefill in chunks, then it joins the decode rounds), leaves after its
//                                    NEW tokens, and the slot is used again. Writes the same trace files.
//                                    Also checks the device greedy token against the host argmax of the logits.
//                                    --logits-every M (default 1): only each M-th round copies the logits to
//                                    the host (trace line with hash); the other rounds take the greedy token
//                                    of the device (trace line: step token). 0: no round copies logits.
//                                    Rounds without a logit copy can run from recorded launch graphs.
//   --bench --streams N --ctx LEN [--bench-n 1,4,8,16] [--rounds K] [--warm W] [--prof-rounds P] [--json FILE]
//                                    N streams, each with its own prompt of LEN tokens; then for each row
//                                    count of --bench-n: W warm rounds, K plain greedy rounds with the
//                                    profiler off (round time p50, p90, mean; aggregate tokens/s), P rounds
//                                    with the profiler on (time and launches per node).
//                                    --sweep-n R[,R...]: after that, for rounds of R rows, the round time with
//                                    each variant of the version 2 GEMM kernels per class (tuning; the output
//                                    does not change): 12 rounds per variant, p50 and minimum.
//   --spec                           (node D2) with --batch or --bench: speculative rounds with the bundled draft
//                                    model: one draft step per stream (7 draft tokens), one verify round of
//                                    streams x 8 rows, greedy accept rule, commit of the kept rows. --batch --spec
//                                    writes the same trace files as --batch (the logit row of each emitted token
//                                    is the verify row that gave it), so `cmp` against the plain traces is the gate.
//                                    --draft-mem-gib X: device memory limit of the draft model (default 12).
//                                    --draft-ref: the draft step of each stream alone on the reference class
//                                    DraftRef (slow; the first stage of node D2). Default: one batched draft step.
//                                    --plain-rounds K (with --bench --spec): after the speculative rounds of a
//                                    stream count, K plain greedy rounds of the same streams in the same process
//                                    (round time without the context commit of the draft model).
//                                    --g1-aba K (G1 hook, with --bench --spec; docs/idea-log-G1.md): after the
//                                    speculative rounds of a stream count, in the same process: the bit checks
//                                    of node G1 (the logits of verify rounds and of plain rounds with the device
//                                    row plan against the host row plan; lines "g1_bits:") and the round time
//                                    with node G1 off / on / off (4 warm rounds and K timed rounds for each
//                                    state; lines "g1_aba:"), then the counters (line "g1_stats:").
//   --ckpt --streams N --trace-dir DIR [--ckpt-cases C] [--ckpt-ext E] [--ckpt-reps R] [--spec]
//                                    (C1 hook) card check of checkpoint and rewind of a slot. The first C
//                                    sequences (default 1) are cases, the next ones (at most N - 1) are
//                                    other streams that are in each round. For each case, on slot 0:
//                                    A: prefill of the prompt, checkpoint, NEW tokens. B: rewind, NEW tokens
//                                    (must be equal to A). C: rewind, prefill of E more tokens (default 300),
//                                    NEW tokens. D: a new slot with the longer prompt (must be equal to C).
//                                    Writes DIR/case<i>_{A,B,C,D}.trace and DIR/other<i>.trace. --spec: the
//                                    batched draft model is attached and its draft tokens are compared too.
//                                    R > 0: R times checkpoint, one round, rewind (time of the two calls).
//   --temperature T [--top-p P] [--top-k K] [--min-p M] [--seed S]
//                                    (node S1) with --spec: sampled speculative rounds with exact rejection
//                                    sampling on the device (draft_step_sampled, verify_round, accept_sampled).
//                                    Sequence i has the seed S + i, so its tokens do not depend on the slot or on
//                                    the number of streams. The first token of a sequence is a host sample.
//                                    --sample-check R: in the first R rounds, each run is computed again on the
//                                    host from the dumped device rows (the row program of spec/sample_dev.hpp on
//                                    the target logits, accept_sampling of spec/accept.hpp on the distributions)
//                                    and compared with the device result. With --bench --plain-rounds K: also K
//                                    plain sampled rounds with the device sampler and K with host sampling.
//   --drafts K                       with --spec: at most K drafts per stream and round (1..7, default 7): rounds of
//                                    streams x (K + 1) rows. Rounds with fewer than 8 rows per stream run from
//                                    launch graphs only with padding rows (node G2: at most MX_G2_SHORT_PAD
//                                    padding rows in a round, default 16).
//   --short-runs K                   (node G2) with --bench --spec: in each round K streams (another set in each
//                                    round) can emit 1..7 tokens only, so the round has K short runs, as the
//                                    last rounds of a request in the server. Default 0.
//   --g2-ab                          (node G2) with --bench --spec: after the rounds of a stream count, three more
//                                    phases of --rounds rounds each in the same process: node G2 off, on, off
//                                    (BatchEngine::set_g2). One line g2_ab per phase: mean and p50 of the verify
//                                    round and the mean draft step.
//   --eos                            with --batch: a sequence ends after the end token (Model::kEosToken)
//   --eos-id ID                      --eos with another token id as the end token (a test of the end token rule
//                                    on texts that do not hold the real end token)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "core/sampling.hpp"
#include "engine/batch_engine.hpp"
#include "engine/draft_ref.hpp"
#include "spec/accept.hpp"
#include "spec/sample_dev.hpp"
#include "spec/sample_keys.hpp"
#include "engine/ref_engine.hpp"
#include "io/token_file.hpp"

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct Seq {
    int64_t off = 0, len = 0;
    int n_new = 0;
    int start = 0;
};

// The end token of --eos (--eos-id sets another id: a test of the end token rule with a token that the texts have).
int32_t g_eos_id = mx::Model::kEosToken;
inline int32_t a_eos_id() { return g_eos_id; }

struct Args {
    std::string model, ids, trace_dir, json, expert_weights = "hf", backend = "auto", bench_n, sweep_n;
    int chunk = 256, streams = 0, rounds = 64, warm = 8, prof_rounds = 4, auto_n = 0, auto_new = 16, logits_every = 1, plain_rounds = 0;
    int64_t stream_ctx = 0, pool_tokens = 0, auto_ctx = 0;
    double mem_limit = 30.0;
    bool ref_single = false, batch = false, bench = false, spec = false, eos = false, draft_ref = false;
    double draft_mem = 12.0;
    bool ckpt = false;   // C1 hook
    int ckpt_cases = 1, ckpt_ext = 300, ckpt_reps = 0;
    mx::SamplingParams sp;   // node S1: temperature 0 = greedy
    int sample_check = 0, drafts = 7;
    int short_runs = 0;   // node G2: --short-runs
    bool g2_ab = false;   // node G2: --g2-ab
    int attn_def = 1;   // D5 hook: --attn-def 1|2
    int g1_aba = 0;     // G1 hook: --g1-aba K
    std::vector<Seq> seqs;
};

[[noreturn]] void usage(const char* msg) {
    std::fprintf(stderr, "mx_decode: %s\n(see the head of tools/mx_decode.cpp for the options)\n", msg);
    std::exit(2);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) usage(("missing value for " + k).c_str());
            return argv[++i];
        };
        if (k == "--model") a.model = val();
        else if (k == "--ids") a.ids = val();
        else if (k == "--expert-weights") a.expert_weights = val();
        else if (k == "--chunk") a.chunk = std::atoi(val().c_str());
        else if (k == "--stream-ctx") a.stream_ctx = std::atoll(val().c_str());
        else if (k == "--mem-limit-gib") a.mem_limit = std::atof(val().c_str());
        else if (k == "--pool-tokens") a.pool_tokens = std::atoll(val().c_str());
        else if (k == "--kv-backend") a.backend = val();
        else if (k == "--seq") {
            const std::string v = val();
            Seq s;
            long long off = 0, len = 0;
            if (std::sscanf(v.c_str(), "%lld:%lld:%d:%d", &off, &len, &s.n_new, &s.start) != 4) usage("--seq needs OFF:LEN:NEW:START");
            s.off = off;
            s.len = len;
            a.seqs.push_back(s);
        } else if (k == "--auto") a.auto_n = std::atoi(val().c_str());
        else if (k == "--ctx") a.auto_ctx = std::atoll(val().c_str());
        else if (k == "--new") a.auto_new = std::atoi(val().c_str());
        else if (k == "--ref-single") a.ref_single = true;
        else if (k == "--batch") a.batch = true;
        else if (k == "--bench") a.bench = true;
        else if (k == "--streams") a.streams = std::atoi(val().c_str());
        else if (k == "--trace-dir") a.trace_dir = val();
        else if (k == "--bench-n") a.bench_n = val();
        else if (k == "--sweep-n") a.sweep_n = val();
        else if (k == "--logits-every") a.logits_every = std::atoi(val().c_str());
        else if (k == "--rounds") a.rounds = std::atoi(val().c_str());
        else if (k == "--warm") a.warm = std::atoi(val().c_str());
        else if (k == "--prof-rounds") a.prof_rounds = std::atoi(val().c_str());
        else if (k == "--json") a.json = val();
        else if (k == "--spec") a.spec = true;
        else if (k == "--eos") a.eos = true;
        else if (k == "--eos-id") {
            a.eos = true;
            g_eos_id = std::atoi(val().c_str());
        }
        else if (k == "--ckpt") a.ckpt = true;   // C1 hook
        else if (k == "--ckpt-cases") a.ckpt_cases = std::atoi(val().c_str());
        else if (k == "--ckpt-ext") a.ckpt_ext = std::atoi(val().c_str());
        else if (k == "--ckpt-reps") a.ckpt_reps = std::atoi(val().c_str());
        else if (k == "--draft-ref") a.draft_ref = true;
        else if (k == "--plain-rounds") a.plain_rounds = std::atoi(val().c_str());
        else if (k == "--draft-mem-gib") a.draft_mem = std::atof(val().c_str());
        else if (k == "--temperature") a.sp.temperature = static_cast<float>(std::atof(val().c_str()));
        else if (k == "--top-p") a.sp.top_p = static_cast<float>(std::atof(val().c_str()));
        else if (k == "--top-k") a.sp.top_k = std::atoi(val().c_str());
        else if (k == "--min-p") a.sp.min_p = static_cast<float>(std::atof(val().c_str()));
        else if (k == "--seed") a.sp.seed = std::strtoull(val().c_str(), nullptr, 10);
        else if (k == "--sample-check") a.sample_check = std::atoi(val().c_str());
        else if (k == "--drafts") a.drafts = std::atoi(val().c_str());
        else if (k == "--short-runs") a.short_runs = std::atoi(val().c_str());
        else if (k == "--g2-ab") a.g2_ab = true;
        else if (k == "--attn-def") a.attn_def = std::atoi(val().c_str());   // D5 hook
        else if (k == "--g1-aba") a.g1_aba = std::atoi(val().c_str());   // G1 hook
        else usage(("unknown option " + k).c_str());
    }
    if (a.model.empty() || a.ids.empty()) usage("--model and --ids are necessary");
    if (a.ref_single + a.batch + a.bench + a.ckpt != 1) usage("give exactly one mode");
    if (a.bench) {
        if (a.streams < 1 || a.auto_ctx < 1) usage("--bench needs --streams and --ctx");
        a.auto_n = a.streams;
        a.auto_new = 1;
    }
    for (int i = 0; i < a.auto_n; ++i) a.seqs.push_back(Seq{static_cast<int64_t>(i) * 977, a.auto_ctx, a.auto_new, 0});
    if (a.seqs.empty()) usage("no sequences");
    for (const Seq& s : a.seqs)
        if (s.off < 0 || s.len < 1 || s.n_new < 1 || s.start < 0) usage("bad sequence");
    if (a.batch && a.streams < 1) usage("--batch needs --streams");
    if (a.ckpt && (a.streams < 1 || a.trace_dir.empty() || a.ckpt_reps < 0)) usage("--ckpt needs --streams and --trace-dir");   // C1 hook
    if ((a.ref_single || a.batch) && a.trace_dir.empty()) usage("--trace-dir is necessary");
    if (a.chunk < 1 || a.rounds < 1 || a.warm < 0 || a.prof_rounds < 0) usage("bad number");
    if (!a.sp.greedy() && (!a.spec || a.draft_ref || a.ckpt)) usage("--temperature needs --spec with the batched draft step");
    if (a.drafts < 1 || a.drafts > 7) usage("--drafts must be 1..7");
    if (a.attn_def < 1 || a.attn_def > 3) usage("--attn-def must be 1, 2 or 3");   // D5 hook; A3v3 hook: 3
    return a;
}

mx::ExpertWeightDef weight_def(const std::string& s) {
    if (s == "hf") return mx::ExpertWeightDef::kHfLoader;
    if (s == "bf16") return mx::ExpertWeightDef::kBf16;
    if (s == "exact") return mx::ExpertWeightDef::kExact;
    usage("--expert-weights must be hf, bf16 or exact");
}

std::vector<int32_t> prompt_of(const std::vector<int32_t>& file, const Seq& s) {
    std::vector<int32_t> p(static_cast<size_t>(s.len));
    for (int64_t i = 0; i < s.len; ++i) p[static_cast<size_t>(i)] = file[static_cast<size_t>((s.off + i) % static_cast<int64_t>(file.size()))];
    return p;
}

uint64_t hash_row(const float* row, int n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = reinterpret_cast<const unsigned char*>(row);
    for (size_t i = 0; i < static_cast<size_t>(n) * 4; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct Trace {
    std::vector<std::string> lines;
    void add(int step, int32_t tok, const float* row) {
        uint32_t bits;
        std::memcpy(&bits, &row[tok], 4);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%d %d %016llx %08x", step, tok, static_cast<unsigned long long>(hash_row(row, mx::Model::kVocab)), bits);
        lines.emplace_back(buf);
    }
    void add_token(int step, int32_t tok) { lines.push_back(std::to_string(step) + " " + std::to_string(tok)); }
    void write(const std::string& dir, size_t index) const {
        std::ofstream f(dir + "/seq_" + std::to_string(index) + ".trace");
        if (!f) throw std::runtime_error("cannot write a trace file in " + dir);
        for (const std::string& l : lines) f << l << "\n";
    }
};

// Decode rounds of one stream in the bench mode (stream 0 is in the rounds of each row count).
int64_t bench_budget(const Args& a) {
    const int64_t counts = a.bench_n.empty() ? 1 : static_cast<int64_t>(mx::parse_token_ids(a.bench_n).size());
    const int64_t sweeps = static_cast<int64_t>(mx::parse_token_ids(a.sweep_n).size());
    int64_t variants = 1;
    for (int c = 0; c < 6; ++c) variants += mx::BatchEngine::round_variant_count(c);
    const int64_t g1 = a.g1_aba > 0 ? 3 * (4 + static_cast<int64_t>(a.g1_aba)) + 4 : 0;   // G1 hook: the rounds of --g1-aba
    return counts * (a.warm + a.rounds + a.prof_rounds + g1 + (a.g2_ab ? 3 * (a.rounds + 4) : 0) + (a.plain_rounds > 0 ? (a.plain_rounds + 11) / 8 + 1 : 0)) + sweeps * variants * 14 + 8;
}

int64_t longest(const Args& a) {
    int64_t m = 0;
    for (const Seq& s : a.seqs) m = std::max(m, s.len + s.n_new);
    return m;
}

int run_ref_single(const Args& a, const std::vector<int32_t>& file) {
    mx::EngineOptions eo;
    eo.model_dir = a.model;
    eo.max_ctx = a.stream_ctx > 0 ? a.stream_ctx : longest(a);
    eo.max_chunk = a.chunk;
    eo.expert_weights = weight_def(a.expert_weights);
    eo.mem_limit_gib = a.mem_limit;
    eo.attn_def = a.attn_def;   // D5 hook
    mx::RefEngine eng(eo);
    const int V = mx::Model::kVocab;
    const auto t0 = Clock::now();
    for (size_t i = 0; i < a.seqs.size(); ++i) {
        const Seq& s = a.seqs[i];
        const std::vector<int32_t> p = prompt_of(file, s);
        eng.reset();
        const float* lg = nullptr;
        for (size_t at = 0; at < p.size(); at += static_cast<size_t>(a.chunk)) {
            const int rows = static_cast<int>(std::min<size_t>(static_cast<size_t>(a.chunk), p.size() - at));
            lg = eng.forward(p.data() + at, rows, at + rows == p.size() ? mx::RefEngine::kLastRow : mx::RefEngine::kNoLogits);
        }
        Trace tr;
        for (int g = 0; g < s.n_new; ++g) {
            const int32_t tok = mx::argmax_lowest(lg, V);
            tr.add(g, tok, lg);
            if (g + 1 < s.n_new) lg = eng.forward(&tok, 1, mx::RefEngine::kLastRow);
        }
        tr.write(a.trace_dir, i);
    }
    std::printf("ref_single: sequences=%zu wall_ms=%.0f trace_dir=%s\n", a.seqs.size(), ms_since(t0), a.trace_dir.c_str());
    return 0;
}

mx::BatchOptions batch_options(const Args& a, int streams) {
    mx::BatchOptions bo;
    bo.model_dir = a.model;
    bo.streams = streams;
    bo.stream_ctx = a.stream_ctx > 0 ? a.stream_ctx : longest(a) + (a.bench ? bench_budget(a) * (a.spec ? 8 : 1) : 0);
    bo.spec = a.spec;
    bo.max_chunk = a.chunk;
    bo.pool_tokens = a.pool_tokens;
    bo.expert_weights = weight_def(a.expert_weights);
    bo.mem_limit_gib = a.mem_limit;
    bo.attn_def = a.attn_def;   // D5 hook
    if (a.backend == "auto") bo.kv_backend = 0;
    else if (a.backend == "mapped") bo.kv_backend = 1;
    else if (a.backend == "fixed") bo.kv_backend = 2;
    else usage("--kv-backend must be auto, mapped or fixed");
    return bo;
}

void print_memory(const mx::BatchEngine& eng) {
    const mx::BatchMemReport m = eng.memory();
    std::printf("memory: weights_gib=%.3f work_gib=%.3f slabs_gib=%.3f pool_gib=%.3f total_gib=%.3f card_used_gib=%.3f pool_tokens=%lld pool_pages=%lld "
                "page_tokens=%lld stream_ctx=%lld pages_peak=%lld backend=%s note=\"%s\" map_calls=%llu map_ms=%.2f\n",
                m.weights_gib, m.work_gib, m.slabs_gib, m.pool_gib, m.total_gib, m.card_used_gib, static_cast<long long>(m.pool_tokens),
                static_cast<long long>(m.pool_pages), static_cast<long long>(m.page_tokens), static_cast<long long>(m.stream_ctx),
                static_cast<long long>(m.pages_peak), m.mapped_pages ? "mapped" : "fixed", m.backend_note.c_str(),
                static_cast<unsigned long long>(m.map_calls), m.map_ms);
}

// Prefill of one sequence in chunks. Returns the logits of the last row when want_logits.
const float* prefill(mx::BatchEngine& eng, int slot, const std::vector<int32_t>& p, int chunk, bool want_logits) {
    const float* lg = nullptr;
    for (size_t at = 0; at < p.size(); at += static_cast<size_t>(chunk)) {
        const int rows = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk), p.size() - at));
        lg = eng.prefill_chunk(slot, p.data() + at, rows, want_logits && at + rows == p.size());
    }
    return lg;
}

int run_batch(const Args& a, const std::vector<int32_t>& file) {
    mx::BatchEngine eng(batch_options(a, a.streams));
    print_memory(eng);
    const int V = mx::Model::kVocab;
    struct Active {
        int seq = -1;
        int done = 0;        // generated tokens
        int32_t last = 0;
    };
    std::vector<Active> slot(static_cast<size_t>(a.streams));
    std::vector<Trace> traces(a.seqs.size());
    std::vector<char> started(a.seqs.size(), 0);
    size_t finished = 0;
    int round = 0, greedy_diffs = 0, rounds_run = 0, reuses = 0, joins_mid = 0, max_rows = 0;
    int64_t rows_total = 0;
    std::vector<char> slot_used(static_cast<size_t>(a.streams), 0);
    std::vector<mx::RoundRow> rows;
    std::vector<int32_t> greedy(static_cast<size_t>(a.streams));
    const auto t0 = Clock::now();
    while (finished < a.seqs.size()) {
        // Start the sequences that can start now, in the order of the list, in the free slots.
        for (int s = 0; s < a.streams; ++s) {
            if (slot[static_cast<size_t>(s)].seq >= 0) continue;
            size_t pick = a.seqs.size();
            for (size_t i = 0; i < a.seqs.size(); ++i)
                if (!started[i] && a.seqs[i].start <= round) {
                    pick = i;
                    break;
                }
            if (pick == a.seqs.size()) break;
            const Seq& q = a.seqs[pick];
            if (!eng.open(s, q.len + q.n_new)) continue;   // the pool is full now; try again after a release
            started[pick] = 1;
            if (slot_used[static_cast<size_t>(s)]) ++reuses;
            slot_used[static_cast<size_t>(s)] = 1;
            if (rounds_run > 0) ++joins_mid;
            const float* lg = prefill(eng, s, prompt_of(file, q), a.chunk, true);
            Active& ac = slot[static_cast<size_t>(s)];
            ac.seq = static_cast<int>(pick);
            ac.done = 1;
            ac.last = mx::argmax_lowest(lg, V);
            traces[pick].add(0, ac.last, lg);
            if (a.eos && ac.last == a_eos_id()) ac.done = q.n_new;
        }
        // Sequences that are complete leave.
        for (int s = 0; s < a.streams; ++s) {
            Active& ac = slot[static_cast<size_t>(s)];
            if (ac.seq >= 0 && ac.done >= a.seqs[static_cast<size_t>(ac.seq)].n_new) {
                traces[static_cast<size_t>(ac.seq)].write(a.trace_dir, static_cast<size_t>(ac.seq));
                eng.release(s);
                ac = Active{};
                ++finished;
            }
        }
        rows.clear();
        for (int s = 0; s < a.streams; ++s)
            if (slot[static_cast<size_t>(s)].seq >= 0) rows.push_back(mx::RoundRow{s, slot[static_cast<size_t>(s)].last});
        if (!rows.empty()) {
            const int R = static_cast<int>(rows.size());
            const bool with_logits = a.logits_every > 0 && rounds_run % a.logits_every == 0;
            const float* lg = eng.decode_round(rows.data(), R, greedy.data(), with_logits);
            for (int r = 0; r < R; ++r) {
                Active& ac = slot[static_cast<size_t>(rows[static_cast<size_t>(r)].slot)];
                int32_t tok = greedy[static_cast<size_t>(r)];
                if (with_logits) {
                    const float* row = lg + static_cast<size_t>(r) * V;
                    tok = mx::argmax_lowest(row, V);
                    greedy_diffs += tok != greedy[static_cast<size_t>(r)];
                    traces[static_cast<size_t>(ac.seq)].add(ac.done, tok, row);
                } else {
                    traces[static_cast<size_t>(ac.seq)].add_token(ac.done, tok);
                }
                ac.last = tok;
                ac.done += 1;
                if (a.eos && tok == a_eos_id()) ac.done = a.seqs[static_cast<size_t>(ac.seq)].n_new;   // the sequence ends
            }
            ++rounds_run;
            rows_total += R;
            max_rows = std::max(max_rows, R);
        }
        ++round;
        if (round > 1000000) throw std::runtime_error("batch: no progress");
    }
    print_memory(eng);
    std::printf("batch: sequences=%zu streams=%d rounds=%d rows=%lld max_rows=%d joins_after_first_round=%d slot_reuses=%d "
                "device_greedy_diffs=%d graph_rounds=%llu wall_ms=%.0f trace_dir=%s\n",
                a.seqs.size(), a.streams, rounds_run, static_cast<long long>(rows_total), max_rows, joins_mid, reuses, greedy_diffs,
                static_cast<unsigned long long>(eng.replayed_rounds()), ms_since(t0), a.trace_dir.c_str());
    return greedy_diffs == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------
// Speculative rounds (node D2).
mx::DraftOptions draft_options(const Args& a, const mx::BatchEngine& eng) {
    mx::DraftOptions d;
    d.model_dir = a.model;
    d.max_ctx = a.draft_ref ? eng.memory().stream_ctx : 16;   // batched: this object is the loader only
    d.streams = a.draft_ref ? eng.streams() : 1;
    d.max_commit_rows = std::max(a.chunk, 8);
    d.mem_limit_gib = a.draft_mem;
    d.shared_embed = eng.shared_weight(0);
    d.shared_embed_norm = eng.shared_weight(1);
    d.shared_unembed = eng.shared_weight(2);
    return d;
}

// Prefill of one sequence in chunks with the context commit of the draft model for each chunk.
const float* spec_prefill(mx::BatchEngine& eng, mx::DraftRef& dr, int slot, const std::vector<int32_t>& p, int chunk, bool draft_ref) {
    const float* lg = nullptr;
    if (!draft_ref) return prefill(eng, slot, p, chunk, true);   // the engine commits the context of the batched draft model
    dr.reset(slot);
    for (size_t at = 0; at < p.size(); at += static_cast<size_t>(chunk)) {
        const int rows = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk), p.size() - at));
        lg = eng.prefill_chunk(slot, p.data() + at, rows, at + rows == p.size());
        dr.commit_context_device(slot, eng.taps_device(), rows);
    }
    return lg;
}

struct SpecDriver {
    mx::BatchEngine& eng;
    mx::DraftRef& dr;
    bool eos = false;
    std::vector<mx::RoundRow> rows;
    std::vector<int32_t> greedy;
    std::vector<int> run_slot, run_t0, run_len, keep;
    std::vector<std::vector<int32_t>> drafts;
    double draft_ms = 0, verify_ms = 0, commit_ms = 0, dcommit_ms = 0;
    uint64_t hist[8] = {}, stream_rounds = 0, emitted = 0, drafted = 0, accepted = 0, rounds = 0;
    int last_rows = 0;
    bool draft_ref = false;
    std::vector<int32_t> b_slots, b_anchor, b_out;
    // Node S1: sampled rounds. slot_sp[s]: the parameters of the stream in slot s (temperature 0: greedy rounds for
    // all streams); gen[s]: the generated-token index of the next token of the stream.
    bool sampling = false;
    std::vector<mx::SamplingParams> slot_sp, b_sp;
    std::vector<int64_t> gen, b_gen;
    std::vector<int32_t> s_acc, s_tok;
    double sample_ms = 0;
    int check_rounds = 0;
    int max_drafts = 7;   // --drafts
    uint64_t chk_runs = 0, chk_accept_diff = 0, chk_token_diff = 0, chk_draft_diff = 0, chk_drafts = 0, chk_support_diff = 0;
    double chk_p_maxdiff = 0;
    SpecDriver(mx::BatchEngine& e, mx::DraftRef& d, bool eos_, bool draft_ref_) : eng(e), dr(d), eos(eos_), draft_ref(draft_ref_) {
        greedy.resize(static_cast<size_t>(e.streams()) * 8);
        drafts.resize(static_cast<size_t>(e.streams()));
        slot_sp.resize(static_cast<size_t>(e.streams()));
        gen.assign(static_cast<size_t>(e.streams()), 0);
    }
    // The host rules on the dumped device rows of one run (node S1, --sample-check).
    void check_run(int ai, int t0, int n, const int32_t* d, int32_t dev_acc, int32_t dev_tok) {
        using namespace mx::spec;
        const int V = mx::Model::kVocab, N = eng.streams();
        const mx::SamplingParams& sp = b_sp[static_cast<size_t>(ai)];
        static SsShared sh;
        std::vector<float> logits(static_cast<size_t>(V)), w(static_cast<size_t>(V)), ref;
        std::vector<std::vector<double>> p(static_cast<size_t>(n + 1), std::vector<double>(static_cast<size_t>(V))), q(static_cast<size_t>(n), std::vector<double>(static_cast<size_t>(V)));
        SsRowJob job;
        job.prm = ss_params(sp);
        job.active = 1;
        for (int j = 0; j <= n; ++j) {
            eng.debug_sample_row(0, t0 + j, logits.data());
            SsDesc hd;
            ss_row_host(SsSrcF32{logits.data()}, w.data(), job, &hd, V, 1024, sh);   // the row program with host arithmetic
            for (int v = 0; v < V; ++v) p[static_cast<size_t>(j)][static_cast<size_t>(v)] = ss_prob(w[static_cast<size_t>(v)], v, hd);
            // The device row against the plain host rule (mx::compute_sampling_probs).
            mx::compute_sampling_probs(logits.data(), V, sp, ref);
            SsDesc dd;
            eng.debug_sample_row(1, t0 + j, w.data());
            eng.debug_sample_desc(1, t0 + j, &dd.norm, &dd.wth, &dd.ith);
            for (int v = 0; v < V; ++v) {
                const double pd = ss_prob(w[static_cast<size_t>(v)], v, dd);
                chk_p_maxdiff = std::max(chk_p_maxdiff, std::fabs(pd - static_cast<double>(ref[static_cast<size_t>(v)])));
                chk_support_diff += (pd > 0.0) != (ref[static_cast<size_t>(v)] > 0.0f) ? 1 : 0;
            }
        }
        SsRun keys;
        ss_run_keys(sp.seed, b_gen[static_cast<size_t>(ai)], keys);
        for (int j = 0; j < n; ++j) {
            SsDesc dd;
            eng.debug_sample_row(2, j * N + ai, w.data());
            eng.debug_sample_desc(2, j * N + ai, &dd.norm, &dd.wth, &dd.ith);
            std::vector<double> kw(static_cast<size_t>(V));
            for (int v = 0; v < V; ++v) {
                kw[static_cast<size_t>(v)] = ss_kept(w[static_cast<size_t>(v)], v, dd);
                q[static_cast<size_t>(j)][static_cast<size_t>(v)] = kw[static_cast<size_t>(v)] / dd.norm;
            }
            // The draft token: the inverse distribution function of the dumped draft weights (sample_index).
            ++chk_drafts;
            chk_draft_diff += sample_index(kw.data(), V, ss_draft_u(sp.seed, b_gen[static_cast<size_t>(ai)] + j)) != d[j] ? 1 : 0;
        }
        int k = 0;
        while (k < n && keys.u_acc[k] * q[static_cast<size_t>(k)][static_cast<size_t>(d[k])] < p[static_cast<size_t>(k)][static_cast<size_t>(d[k])]) ++k;
        struct List final : RandomSource {
            std::vector<double> v;
            size_t at = 0;
            double uniform() override { return v.at(at++); }
        } src;
        for (int j = 0; j < std::min(k + 1, n); ++j) src.v.push_back(keys.u_acc[j]);
        src.v.push_back(keys.u_fin[k]);
        std::vector<const double*> pr, qr;
        for (const auto& x : p) pr.push_back(x.data());
        for (const auto& x : q) qr.push_back(x.data());
        const AcceptResult res = accept_sampling(pr, qr, d, V, src);
        ++chk_runs;
        chk_accept_diff += res.accepted != dev_acc ? 1 : 0;
        chk_token_diff += res.next_token != dev_tok ? 1 : 0;
    }
    void clear_stats() {
        sample_ms = 0;
        draft_ms = verify_ms = commit_ms = dcommit_ms = 0;
        for (uint64_t& h : hist) h = 0;
        stream_rounds = emitted = drafted = accepted = rounds = 0;
    }
    // One round for the slots of `act` (ascending). anchor[s]: the last token of slot s; budget[s] >= 1: most
    // tokens that slot s can still emit. emit(slot, token, round_row, logits or nullptr) is called for each
    // new token in order. Returns the host logits of the round (or nullptr).
    template <class F>
    void round(const std::vector<int>& act, const int32_t* anchor, const int* budget, bool with_logits, F&& emit) {
        rows.clear();
        run_slot.clear();
        run_t0.clear();
        run_len.clear();
        auto t = Clock::now();
        if (!draft_ref) {
            b_slots.assign(act.begin(), act.end());
            b_anchor.clear();
            for (int s : act) b_anchor.push_back(anchor[s]);
            b_out.resize(act.size() * 7);
            if (sampling) {
                b_sp.clear();
                b_gen.clear();
                for (int s : act) {
                    b_sp.push_back(slot_sp[static_cast<size_t>(s)]);
                    b_gen.push_back(gen[static_cast<size_t>(s)]);
                }
                eng.draft_step_sampled(b_slots.data(), b_anchor.data(), b_sp.data(), b_gen.data(), static_cast<int>(act.size()), b_out.data());
            } else
            eng.draft_step(b_slots.data(), b_anchor.data(), static_cast<int>(act.size()), b_out.data());
        }
        for (size_t ai = 0; ai < act.size(); ++ai) {
            const int s = act[ai];
            const int n = std::min(std::min(8, budget[s]), max_drafts + 1) - 1;
            if (draft_ref) drafts[static_cast<size_t>(s)] = dr.draft(s, anchor[s], n);
            else drafts[static_cast<size_t>(s)].assign(b_out.begin() + static_cast<long>(ai) * 7, b_out.begin() + static_cast<long>(ai) * 7 + n);
            run_slot.push_back(s);
            run_t0.push_back(static_cast<int>(rows.size()));
            run_len.push_back(n + 1);
            rows.push_back(mx::RoundRow{s, anchor[s]});
            for (int32_t d : drafts[static_cast<size_t>(s)]) rows.push_back(mx::RoundRow{s, d});
        }
        draft_ms += ms_since(t);
        t = Clock::now();
        const int R = static_cast<int>(rows.size());
        last_rows = R;
        const float* lg = eng.verify_round(rows.data(), R, greedy.data(), with_logits);
        verify_ms += ms_since(t);
        keep.assign(run_slot.size(), 0);
        if (sampling) {
            s_acc.resize(run_slot.size());
            s_tok.resize(run_slot.size());
            eng.accept_sampled(b_sp.data(), b_gen.data(), static_cast<int>(run_slot.size()), s_acc.data(), s_tok.data());
            sample_ms += eng.take_sample_ms();
            if (check_rounds > 0) {
                --check_rounds;
                for (size_t i = 0; i < run_slot.size(); ++i)
                    if (s_acc[i] >= 0) check_run(static_cast<int>(i), eng.run_row0(static_cast<int>(i)), run_len[i] - 1, drafts[static_cast<size_t>(run_slot[i])].data(), s_acc[i], s_tok[i]);
            }
        }
        for (size_t i = 0; i < run_slot.size(); ++i) {
            const int s = run_slot[i], t0 = run_t0[i], n = run_len[i] - 1;
            const bool smp = sampling && s_acc[i] >= 0;   // a greedy stream of a sampled round uses the greedy rule
            mx::spec::AcceptResult ar;
            if (smp) {
                ar.accepted = s_acc[i];
                ar.next_token = s_tok[i];
            } else {
                ar = mx::spec::accept_greedy(greedy.data() + t0, drafts[static_cast<size_t>(s)].data(), n);
            }
            int kept = 0;
            for (int j = 0; j <= ar.accepted; ++j) {
                const int32_t tok = smp ? (j < ar.accepted ? drafts[static_cast<size_t>(s)][static_cast<size_t>(j)] : ar.next_token) : greedy[static_cast<size_t>(t0 + j)];
                emit(s, tok, t0 + j, lg ? lg + static_cast<size_t>(t0 + j) * mx::Model::kVocab : nullptr);
                ++kept;
                if (eos && tok == a_eos_id()) break;
            }
            keep[i] = kept;
            gen[static_cast<size_t>(s)] += kept;
            hist[ar.accepted]++;
            stream_rounds++;
            emitted += static_cast<uint64_t>(kept);
            drafted += static_cast<uint64_t>(n);
            accepted += static_cast<uint64_t>(ar.accepted);
        }
        eng.take_commit_ms();
        eng.commit_round(keep.data(), static_cast<int>(keep.size()));
        commit_ms += eng.take_commit_ms();
        t = Clock::now();
        if (draft_ref)
            for (size_t i = 0; i < run_slot.size(); ++i)
                dr.commit_context_device(run_slot[i], eng.taps_device() + static_cast<size_t>(eng.run_row0(static_cast<int>(i))) * 4 * mx::Model::kHidden, keep[i]);
        dcommit_ms += draft_ref ? ms_since(t) : eng.take_draft_ms(1);
        ++rounds;
    }
    void print_stats(const char* tag) const {
        std::printf("%s: rounds=%llu stream_rounds=%llu emitted=%llu tokens_per_stream_round=%.3f accept_rate=%.3f kept_hist=[", tag,
                    static_cast<unsigned long long>(rounds), static_cast<unsigned long long>(stream_rounds), static_cast<unsigned long long>(emitted),
                    stream_rounds ? static_cast<double>(emitted) / static_cast<double>(stream_rounds) : 0.0,
                    drafted ? static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0);
        for (int k = 0; k < 8; ++k) std::printf("%s%llu", k ? "," : "", static_cast<unsigned long long>(hist[k]));
        const double r = rounds ? static_cast<double>(rounds) : 1.0;
        std::printf("] mean_ms_per_round: draft=%.3f verify=%.3f commit=%.3f draft_commit=%.3f sample_accept=%.3f\n", draft_ms / r, verify_ms / r, commit_ms / r, dcommit_ms / r,
                    sample_ms / r);
        if (chk_runs)
            std::printf("sample_check: runs=%llu accepted_count_diffs=%llu next_token_diffs=%llu drafts=%llu draft_token_diffs=%llu "
                        "target_prob_max_abs_diff_to_plain_rule=%.3g target_support_diffs=%llu\n",
                        static_cast<unsigned long long>(chk_runs), static_cast<unsigned long long>(chk_accept_diff), static_cast<unsigned long long>(chk_token_diff),
                        static_cast<unsigned long long>(chk_drafts), static_cast<unsigned long long>(chk_draft_diff), chk_p_maxdiff,
                        static_cast<unsigned long long>(chk_support_diff));
    }
};

void print_config(const Args& a) {
    if (a.attn_def != 1) std::printf("attn_def: %d\n", a.attn_def);   // D5 hook
    const char* r = std::getenv("MX_REF");
    const char* g = std::getenv("MX_SPEC_GRAPH");
    std::printf("config: MX_REF=%s expert_weights=%s spec=%d eos=%d MX_SPEC_GRAPH=%s chunk=%d draft=%s\n", r ? r : "unset", a.expert_weights.c_str(),
                a.spec ? 1 : 0, a.eos ? 1 : 0, g ? g : "unset", a.chunk, a.draft_ref ? "reference class, one stream per step" : "batched");
    const char* dt = std::getenv("MX_SPEC_DRAFT_T");
    if (!a.sp.greedy())
        std::printf("sampling: temperature=%g top_p=%g top_k=%d min_p=%g seed=%llu MX_SPEC_DRAFT_T=%s (exact rejection sampling on the device)\n",
                    static_cast<double>(a.sp.temperature), static_cast<double>(a.sp.top_p), a.sp.top_k, static_cast<double>(a.sp.min_p),
                    static_cast<unsigned long long>(a.sp.seed), dt ? dt : "unset");
}

int run_spec_batch(const Args& a, const std::vector<int32_t>& file) {
    mx::BatchEngine eng(batch_options(a, a.streams));
    mx::DraftRef dr(draft_options(a, eng));
    if (!a.draft_ref) eng.attach_draft(dr.view());
    print_config(a);
    print_memory(eng);
    std::printf("draft_model: alloc_gib=%.3f fold_s=%.1f\n", dr.engine_alloc_gib(), dr.fold_seconds());
    const int V = mx::Model::kVocab;
    struct Active {
        int seq = -1;
        int done = 0;
    };
    std::vector<Active> slot(static_cast<size_t>(a.streams));
    std::vector<int32_t> anchor(static_cast<size_t>(a.streams), 0);
    std::vector<int> budget(static_cast<size_t>(a.streams), 0);
    std::vector<Trace> traces(a.seqs.size());
    std::vector<char> started(a.seqs.size(), 0), slot_used(static_cast<size_t>(a.streams), 0);
    size_t finished = 0;
    int round = 0, greedy_diffs = 0, rounds_run = 0, reuses = 0, joins_mid = 0, max_rows = 0, eos_ends = 0;
    int64_t rows_total = 0;
    SpecDriver sd(eng, dr, a.eos, a.draft_ref);
    sd.sampling = !a.sp.greedy();
    sd.check_rounds = a.sample_check;
    sd.max_drafts = a.drafts;
    std::vector<int> act;
    const auto t0 = Clock::now();
    while (finished < a.seqs.size()) {
        for (int s = 0; s < a.streams; ++s) {
            if (slot[static_cast<size_t>(s)].seq >= 0) continue;
            size_t pick = a.seqs.size();
            for (size_t i = 0; i < a.seqs.size(); ++i)
                if (!started[i] && a.seqs[i].start <= round) {
                    pick = i;
                    break;
                }
            if (pick == a.seqs.size()) break;
            const Seq& q = a.seqs[pick];
            if (!eng.open(s, q.len + q.n_new)) continue;
            started[pick] = 1;
            if (slot_used[static_cast<size_t>(s)]) ++reuses;
            slot_used[static_cast<size_t>(s)] = 1;
            if (rounds_run > 0) ++joins_mid;
            const float* lg = spec_prefill(eng, dr, s, prompt_of(file, q), a.chunk, a.draft_ref);
            Active& ac = slot[static_cast<size_t>(s)];
            ac.seq = static_cast<int>(pick);
            ac.done = 1;
            anchor[static_cast<size_t>(s)] = mx::argmax_lowest(lg, V);
            if (sd.sampling) {   // node S1: sequence i has its own seed; token index 0 is a host sample
                mx::SamplingParams sp = a.sp;
                sp.seed += pick;
                sd.slot_sp[static_cast<size_t>(s)] = sp;
                sd.gen[static_cast<size_t>(s)] = 1;
                anchor[static_cast<size_t>(s)] = mx::sample_logits_host(lg, V, sp, 0);
            }
            traces[pick].add(0, anchor[static_cast<size_t>(s)], lg);
            if (a.eos && anchor[static_cast<size_t>(s)] == a_eos_id()) {
                ac.done = q.n_new;
                ++eos_ends;
            }
        }
        for (int s = 0; s < a.streams; ++s) {
            Active& ac = slot[static_cast<size_t>(s)];
            if (ac.seq >= 0 && ac.done >= a.seqs[static_cast<size_t>(ac.seq)].n_new) {
                traces[static_cast<size_t>(ac.seq)].write(a.trace_dir, static_cast<size_t>(ac.seq));
                eng.release(s);
                ac = Active{};
                ++finished;
            }
        }
        act.clear();
        for (int s = 0; s < a.streams; ++s)
            if (slot[static_cast<size_t>(s)].seq >= 0) {
                act.push_back(s);
                budget[static_cast<size_t>(s)] = a.seqs[static_cast<size_t>(slot[static_cast<size_t>(s)].seq)].n_new - slot[static_cast<size_t>(s)].done;
            }
        if (!act.empty()) {
            const bool with_logits = a.logits_every > 0 && rounds_run % a.logits_every == 0;
            sd.round(act, anchor.data(), budget.data(), with_logits, [&](int s, int32_t tok, int, const float* row) {
                Active& ac = slot[static_cast<size_t>(s)];
                if (row) {
                    if (!sd.sampling) greedy_diffs += mx::argmax_lowest(row, V) != tok;
                    traces[static_cast<size_t>(ac.seq)].add(ac.done, tok, row);
                } else {
                    traces[static_cast<size_t>(ac.seq)].add_token(ac.done, tok);
                }
                anchor[static_cast<size_t>(s)] = tok;
                ac.done += 1;
                if (a.eos && tok == a_eos_id()) {
                    ac.done = a.seqs[static_cast<size_t>(ac.seq)].n_new;
                    ++eos_ends;
                }
            });
            ++rounds_run;
            rows_total += sd.last_rows;
            max_rows = std::max(max_rows, sd.last_rows);
        }
        ++round;
        if (round > 1000000) throw std::runtime_error("batch: no progress");
    }
    print_memory(eng);
    sd.print_stats("spec_stats");
    std::printf("spec_batch: sequences=%zu streams=%d rounds=%d rows=%lld max_rows=%d joins_after_first_round=%d slot_reuses=%d "
                "device_greedy_diffs=%d eos_ends=%d graph_rounds=%llu wall_ms=%.0f trace_dir=%s\n",
                a.seqs.size(), a.streams, rounds_run, static_cast<long long>(rows_total), max_rows, joins_mid, reuses, greedy_diffs, eos_ends,
                static_cast<unsigned long long>(eng.replayed_rounds()), ms_since(t0), a.trace_dir.c_str());
    return greedy_diffs == 0 ? 0 : 1;
}

double pct(std::vector<double> v, double p);

// G1 hook (node G1, docs/idea-log-G1.md): the bit checks and the timing off / on / off of the device row plan of a
// round, in one process. n streams (slots 0 .. n - 1) with the anchors of the last round. Returns the number of
// bit cases that are not equal.
//   Bit cases. The reference of each case is the same verify round with node G1 off, direct launches, logits on the
//   host. A verify round changes no state, so the same rows can run again.
//     verify_full_direct   n runs of 8 rows, node G1 on, direct launches, logits on the host
//     verify_full_graph    the same rows 4 times with greedy tokens only (direct, recorded, replayed, replayed); the
//                          device logits of each run are read after it
//     verify_short_direct  runs of 8, 5, 1 and 3 rows (a verify round gets a launch graph only when each run has 8 rows)
//     verify_one_direct    n runs of 1 row (the row count of a plain round: the MXFP8 kernel of small rounds)
//     plain_graph          6 plain rounds with node G1 on (they move the streams); the reference of each is the
//                          verify round of the same n rows with node G1 off (the engine gives a verify row the bits
//                          of the plain row)
int g1_cell(const Args& a, mx::BatchEngine& eng, SpecDriver& sd, const std::vector<int>& act, std::vector<int32_t>& anchor, const std::vector<int>& budget) {
    const int n = static_cast<int>(act.size()), V = mx::Model::kVocab;
    const bool was = eng.set_g1(true);
    if (!eng.set_g1(true)) {
        std::printf("g1_bits_summary: cases=0 failed=1 note=node_G1_is_not_available_in_this_engine(MX_G1=0)\n");
        eng.set_g1(was);
        return 1;
    }
    int failed = 0, cases = 0;
    std::vector<float> ref, row(static_cast<size_t>(V));
    std::vector<int32_t> g0, g1v, drafts(static_cast<size_t>(n) * 7), slots(act.begin(), act.end()), anc(static_cast<size_t>(n));
    for (int s = 0; s < n; ++s) anc[static_cast<size_t>(s)] = anchor[static_cast<size_t>(act[static_cast<size_t>(s)])];
    eng.draft_step(slots.data(), anc.data(), n, drafts.data());
    auto make_rows = [&](const std::vector<int>& len) {
        std::vector<mx::RoundRow> r;
        for (int s = 0; s < n; ++s)
            for (int j = 0; j < len[static_cast<size_t>(s)]; ++j)
                r.push_back(mx::RoundRow{slots[static_cast<size_t>(s)], j == 0 ? anc[static_cast<size_t>(s)] : drafts[static_cast<size_t>(s) * 7 + static_cast<size_t>(j - 1)]});
        return r;
    };
    auto reference = [&](const std::vector<mx::RoundRow>& r) {
        eng.set_g1(false);
        g0.assign(r.size(), -1);
        const float* lg = eng.verify_round(r.data(), static_cast<int>(r.size()), g0.data(), true);
        ref.assign(lg, lg + r.size() * static_cast<size_t>(V));
        eng.set_g1(true);
    };
    // Rows of the last round on the device against the reference: number of rows that are not byte-equal.
    auto device_diff = [&](int R) {
        int bad = 0;
        for (int r = 0; r < R; ++r) {
            eng.debug_sample_row(0, r, row.data());
            bad += std::memcmp(row.data(), ref.data() + static_cast<size_t>(r) * V, static_cast<size_t>(V) * 4) != 0 ? 1 : 0;
        }
        return bad;
    };
    auto report = [&](const char* name, int R, int runs, int bad_rows, int bad_tokens, uint64_t replays) {
        const bool ok = bad_rows == 0 && bad_tokens == 0;
        ++cases;
        failed += ok ? 0 : 1;
        std::printf("g1_bits: case=%s rows=%d runs=%d logit_rows_different=%d greedy_tokens_different=%d graph_replays=%llu equal=%d\n", name, R, runs, bad_rows,
                    bad_tokens, static_cast<unsigned long long>(replays), ok ? 1 : 0);
    };
    auto direct_case = [&](const char* name, const std::vector<int>& len) {
        const std::vector<mx::RoundRow> r = make_rows(len);
        const int R = static_cast<int>(r.size());
        reference(r);
        g1v.assign(r.size(), -1);
        const float* lg = eng.verify_round(r.data(), R, g1v.data(), true);
        int bad = 0, badt = 0;
        for (int i = 0; i < R; ++i) {
            bad += std::memcmp(lg + static_cast<size_t>(i) * V, ref.data() + static_cast<size_t>(i) * V, static_cast<size_t>(V) * 4) != 0 ? 1 : 0;
            badt += g1v[static_cast<size_t>(i)] != g0[static_cast<size_t>(i)] ? 1 : 0;
        }
        report(name, R, 1, bad, badt, 0);
    };
    auto graph_case = [&](const char* name, const std::vector<int>& len) {
        const std::vector<mx::RoundRow> r = make_rows(len);
        const int R = static_cast<int>(r.size());
        reference(r);
        const uint64_t rep0 = eng.replayed_rounds();
        int bad = 0, badt = 0;
        for (int k = 0; k < 4; ++k) {
            g1v.assign(r.size(), -1);
            eng.verify_round(r.data(), R, g1v.data(), false);
            bad += device_diff(R);
            for (int i = 0; i < R; ++i) badt += g1v[static_cast<size_t>(i)] != g0[static_cast<size_t>(i)] ? 1 : 0;
        }
        report(name, R, 4, bad, badt, eng.replayed_rounds() - rep0);
    };
    std::vector<int> full(static_cast<size_t>(n), 8), one(static_cast<size_t>(n), 1), mixed(static_cast<size_t>(n));
    static const int kMixed[4] = {8, 5, 1, 3};
    for (int s = 0; s < n; ++s) mixed[static_cast<size_t>(s)] = kMixed[s % 4];
    direct_case("verify_full_direct", full);
    graph_case("verify_full_graph", full);
    direct_case("verify_short_direct", mixed);
    direct_case("verify_one_direct", one);
    {
        int bad = 0, badt = 0;
        const uint64_t rep0 = eng.replayed_rounds();
        std::vector<int32_t> pg(static_cast<size_t>(n));
        for (int k = 0; k < 6; ++k) {
            for (int s = 0; s < n; ++s) anc[static_cast<size_t>(s)] = anchor[static_cast<size_t>(slots[static_cast<size_t>(s)])];
            const std::vector<mx::RoundRow> r = make_rows(one);
            reference(r);
            eng.decode_round(r.data(), n, pg.data(), false);
            bad += device_diff(n);
            for (int s = 0; s < n; ++s) {
                badt += pg[static_cast<size_t>(s)] != g0[static_cast<size_t>(s)] ? 1 : 0;
                anchor[static_cast<size_t>(slots[static_cast<size_t>(s)])] = pg[static_cast<size_t>(s)];
                sd.gen[static_cast<size_t>(slots[static_cast<size_t>(s)])] += 1;
            }
        }
        report("plain_graph", n, 6, bad, badt, eng.replayed_rounds() - rep0);
    }
    std::printf("g1_bits_summary: cases=%d failed=%d\n", cases, failed);

    // Timing: the full speculative round (draft step, verify round, accept, commit) with node G1 off / on / off.
    static const char* const kPhase[3] = {"off1", "on", "off2"};
    for (int ph = 0; ph < 3; ++ph) {
        eng.set_g1(ph == 1);
        auto one_round = [&]() { sd.round(act, anchor.data(), budget.data(), false, [&](int s, int32_t tok, int, const float*) { anchor[static_cast<size_t>(s)] = tok; }); };
        for (int i = 0; i < 4; ++i) one_round();
        sd.clear_stats();
        const uint64_t rep0 = eng.replayed_rounds();
        std::vector<double> ms;
        for (int i = 0; i < a.g1_aba; ++i) {
            const auto t1 = Clock::now();
            one_round();
            ms.push_back(ms_since(t1));
        }
        const double r = sd.rounds ? static_cast<double>(sd.rounds) : 1.0;
        std::printf("g1_aba: phase=%s g1=%d streams=%d rows=%d ctx=%lld rounds=%d round_p50_ms=%.3f round_min_ms=%.3f verify_mean_ms=%.3f draft_mean_ms=%.3f "
                    "commit_mean_ms=%.3f graph_replays=%llu\n",
                    kPhase[ph], ph == 1 ? 1 : 0, n, sd.last_rows, static_cast<long long>(eng.position(0)), a.g1_aba, pct(ms, 0.5), pct(ms, 0.0), sd.verify_ms / r,
                    sd.draft_ms / r, sd.commit_ms / r, static_cast<unsigned long long>(eng.replayed_rounds() - rep0));
    }
    eng.set_g1(was);
    std::printf("g1_stats: %s\n", eng.g1_stats_json().c_str());
    return failed;
}

int run_spec_bench(const Args& a, const std::vector<int32_t>& file) {
    mx::BatchEngine eng(batch_options(a, a.streams));
    mx::DraftRef dr(draft_options(a, eng));
    if (!a.draft_ref) eng.attach_draft(dr.view());
    print_config(a);
    print_memory(eng);
    std::printf("draft_model: alloc_gib=%.3f fold_s=%.1f\n", dr.engine_alloc_gib(), dr.fold_seconds());
    const int N = a.streams;
    std::vector<int32_t> anchor(static_cast<size_t>(N));
    std::vector<int> budget(static_cast<size_t>(N), 8);
    auto t0 = Clock::now();
    for (int s = 0; s < N; ++s) {
        if (!eng.open(s, a.seqs[static_cast<size_t>(s)].len + bench_budget(a) * 8)) throw std::runtime_error("bench: the pool is too small");
        anchor[static_cast<size_t>(s)] = mx::argmax_lowest(spec_prefill(eng, dr, s, prompt_of(file, a.seqs[static_cast<size_t>(s)]), a.chunk, a.draft_ref), mx::Model::kVocab);
    }
    std::vector<mx::SamplingParams> bench_sp(static_cast<size_t>(N), a.sp);
    for (int s = 0; s < N; ++s) bench_sp[static_cast<size_t>(s)].seed += static_cast<uint64_t>(s);
    const double prefill_ms = ms_since(t0);
    std::printf("bench_prefill: streams=%d ctx=%lld chunk=%d wall_ms=%.0f tokens_per_s=%.1f (with the context commit of the draft model)\n", N,
                static_cast<long long>(a.auto_ctx), a.chunk, prefill_ms, 1000.0 * static_cast<double>(N) * static_cast<double>(a.auto_ctx) / prefill_ms);
    print_memory(eng);
    std::vector<int> ns;
    if (a.bench_n.empty()) ns.push_back(N);
    else
        for (int32_t v : mx::parse_token_ids(a.bench_n)) ns.push_back(v);
    SpecDriver sd(eng, dr, false, a.draft_ref);
    int g1_failed = 0;   // G1 hook: bit cases of --g1-aba that are not equal
    sd.sampling = !a.sp.greedy();
    sd.check_rounds = a.sample_check;
    sd.max_drafts = a.drafts;
    sd.slot_sp = bench_sp;
    sd.gen.assign(static_cast<size_t>(N), 1);
    mx::Profile& prof = eng.profile();
    std::string json = "[";
    bool first = true;
    for (int n : ns) {
        if (n < 1 || n > N) usage("--bench-n value out of range");
        std::vector<int> act;
        for (int s = 0; s < n; ++s) act.push_back(s);
        int g2_round = 0;   // node G2: --short-runs
        auto one_round = [&]() {
            if (a.short_runs > 0) {
                std::fill(budget.begin(), budget.end(), 8);
                for (int i = 0; i < a.short_runs; ++i) budget[static_cast<size_t>(act[static_cast<size_t>((g2_round + 5 * i) % n)])] = 1 + (3 * g2_round + i) % 7;
                ++g2_round;
            }
            sd.round(act, anchor.data(), budget.data(), false, [&](int s, int32_t tok, int, const float*) { anchor[static_cast<size_t>(s)] = tok; });
        };
        prof.enabled = false;
        for (int i = 0; i < a.warm; ++i) one_round();
        sd.clear_stats();
        std::vector<double> ms;
        const int64_t ctx0 = eng.position(0);
        t0 = Clock::now();
        for (int i = 0; i < a.rounds; ++i) {
            const auto t1 = Clock::now();
            one_round();
            ms.push_back(ms_since(t1));
        }
        const double wall = ms_since(t0);
        const double p50 = pct(ms, 0.5), p90 = pct(ms, 0.9), mn = pct(ms, 0.0);
        const double tps = 1000.0 * static_cast<double>(sd.emitted) / wall;
        const double tpr = static_cast<double>(sd.emitted) / static_cast<double>(sd.stream_rounds);
        std::printf("spec_bench_round: streams=%d rows=%d ctx=%lld rounds=%d p50_ms=%.3f p90_ms=%.3f min_ms=%.3f mean_ms=%.3f tokens_per_stream_round=%.3f "
                    "aggregate_tokens_per_s=%.1f expert_weights=%s mean_distinct_experts=%.1f graph_rounds=%llu\n",
                    n, sd.last_rows, static_cast<long long>(ctx0), a.rounds, p50, p90, mn, wall / a.rounds, tpr, tps, a.expert_weights.c_str(), eng.take_mean_experts(),
                    static_cast<unsigned long long>(eng.replayed_rounds()));
        sd.print_stats("spec_bench_stats");
        if (a.g1_aba > 0 && !a.draft_ref && sd.sampling == false) g1_failed += g1_cell(a, eng, sd, act, anchor, budget);   // G1 hook
        char buf[640];
        const double r = static_cast<double>(sd.rounds);
        std::snprintf(buf, sizeof(buf),
                      "%s{\"streams\": %d, \"ctx\": %lld, \"rounds\": %d, \"p50_ms\": %.4f, \"p90_ms\": %.4f, \"min_ms\": %.4f, \"mean_ms\": %.4f, "
                      "\"tokens_per_stream_round\": %.4f, \"tokens_per_s\": %.2f, \"draft_ms\": %.4f, \"verify_ms\": %.4f, \"commit_ms\": %.4f, "
                      "\"draft_commit_ms\": %.4f, \"expert_weights\": \"%s\"",
                      first ? "" : ", ", n, static_cast<long long>(ctx0), a.rounds, p50, p90, mn, wall / a.rounds, tpr, tps, sd.draft_ms / r, sd.verify_ms / r,
                      sd.commit_ms / r, sd.dcommit_ms / r, a.expert_weights.c_str());
        json += buf;
        first = false;
        if (a.g2_ab) {   // node G2: off / on / off in one process, the same run lengths in each phase
            static const char* const phase[3] = {"off1", "on", "off2"};
            for (int k = 0; k < 3; ++k) {
                eng.set_g2(k == 1, false);   // the draft graph is off by default (review R16 B1): the A/B is the padding alone
                g2_round = 0;
                for (int i = 0; i < 4; ++i) one_round();   // the graphs of the phase are recorded here
                sd.clear_stats();
                std::vector<double> vm;
                double rows_sum = 0;
                for (int i = 0; i < a.rounds; ++i) {
                    const double v0 = sd.verify_ms;
                    one_round();
                    vm.push_back(sd.verify_ms - v0);
                    rows_sum += sd.last_rows;
                }
                std::printf("g2_ab: phase=%s streams=%d short_runs=%d rounds=%d rows_mean=%.1f verify_mean_ms=%.3f verify_p50_ms=%.3f draft_mean_ms=%.3f "
                            "commit_mean_ms=%.3f tokens_per_stream_round=%.3f\n",
                            phase[k], n, a.short_runs, a.rounds, rows_sum / a.rounds, sd.verify_ms / a.rounds, pct(vm, 0.5), sd.draft_ms / a.rounds,
                            sd.commit_ms / a.rounds, static_cast<double>(sd.emitted) / static_cast<double>(sd.stream_rounds));
            }
            eng.set_g2(true, false);
        }
        if (a.prof_rounds > 0) {
            prof.clear();
            prof.enabled = true;
            sd.clear_stats();
            for (int i = 0; i < a.prof_rounds; ++i) one_round();
            prof.enabled = false;
            const double pw = sd.verify_ms / a.prof_rounds;
            double node_ms[mx::kNodeCount] = {};
            uint64_t node_launch[mx::kNodeCount] = {};
            for (int v = 0; v <= mx::Model::kVisits; ++v)
                for (int k = 0; k < mx::kNodeCount; ++k) {
                    node_ms[k] += prof.ms[v][k];
                    node_launch[k] += prof.launches[v][k];
                }
            const double sum = prof.total_ms() / a.prof_rounds;
            std::printf("== profile of the verify round: streams=%d rows=%d, mean of %d rounds (a device synchronisation before and after each node group)\n", n, n * 8,
                        a.prof_rounds);
            std::printf("%-18s %10s %8s %10s\n", "node", "ms", "share", "launches");
            json += ", \"profiled_verify_ms\": " + std::to_string(pw) + ", \"nodes\": {";
            for (int k = 0; k < mx::kNodeCount; ++k) {
                const double m = node_ms[k] / a.prof_rounds;
                std::printf("%-18s %10.3f %7.1f%% %10.1f\n", mx::node_name(k), m, 100.0 * m / pw, static_cast<double>(node_launch[k]) / a.prof_rounds);
                std::snprintf(buf, sizeof(buf), "%s\"%s\": {\"ms\": %.4f, \"launches\": %.1f}", k ? ", " : "", mx::node_name(k), m,
                              static_cast<double>(node_launch[k]) / a.prof_rounds);
                json += buf;
            }
            std::printf("%-18s %10.3f %7.1f%%\n", "host_between_nodes", pw - sum, 100.0 * (pw - sum) / pw);
            std::printf("%-18s %10.3f %8s %10.1f\n", "profiled_verify", pw, "", static_cast<double>(prof.total_launches()) / a.prof_rounds);
            json += "}";
        }
        if (a.plain_rounds > 0 && !a.draft_ref) {
            // Plain greedy rounds of the same streams (the engine also commits the context of the draft model for
            // each row; that time is measured and taken out).
            std::vector<mx::RoundRow> prow;
            std::vector<int32_t> pg(static_cast<size_t>(n));
            std::vector<double> pms;
            const int64_t pctx = eng.position(0);
            for (int i = 0; i < 3 + a.plain_rounds; ++i) {
                prow.clear();
                for (int s = 0; s < n; ++s) prow.push_back(mx::RoundRow{s, anchor[static_cast<size_t>(s)]});
                eng.take_draft_ms(1);
                const auto t1 = Clock::now();
                eng.decode_round(prow.data(), n, pg.data(), false);
                const double all = ms_since(t1);
                if (i >= 3) pms.push_back(all - eng.take_draft_ms(1));
                for (int s = 0; s < n; ++s) anchor[static_cast<size_t>(s)] = pg[static_cast<size_t>(s)];
            }
            const double pp50 = pct(pms, 0.5);
            std::printf("plain_round_same_process: rows=%d ctx=%lld rounds=%d p50_ms=%.3f min_ms=%.3f tokens_per_s_at_p50=%.1f graph_rounds=%llu\n", n,
                        static_cast<long long>(pctx), a.plain_rounds, pp50, pct(pms, 0.0), 1000.0 * n / pp50, static_cast<unsigned long long>(eng.replayed_rounds()));
            std::snprintf(buf, sizeof(buf), ", \"plain_p50_ms\": %.4f, \"plain_tokens_per_s\": %.2f", pp50, 1000.0 * n / pp50);
            json += buf;
            if (sd.sampling) {
                // Node S1: plain sampled rounds of the same streams. Form 0: the device sampler (sample_rows; only
                // tokens come to the host). Form 1: the logits of all rows to the host and mx::sample_logits_host.
                for (int form = 0; form < 2; ++form) {
                    std::vector<int32_t> tok(static_cast<size_t>(n));
                    std::vector<int64_t> g(static_cast<size_t>(n));
                    pms.clear();
                    for (int i = 0; i < 3 + a.plain_rounds; ++i) {
                        prow.clear();
                        for (int s = 0; s < n; ++s) {
                            prow.push_back(mx::RoundRow{s, anchor[static_cast<size_t>(s)]});
                            g[static_cast<size_t>(s)] = sd.gen[static_cast<size_t>(s)]++;
                        }
                        eng.take_draft_ms(1);
                        const auto t1 = Clock::now();
                        if (form == 0) {
                            eng.decode_round(prow.data(), n, pg.data(), false);
                            eng.sample_rows(bench_sp.data(), g.data(), n, tok.data());
                        } else {
                            const float* lg = eng.decode_round(prow.data(), n, nullptr, true);
                            for (int s = 0; s < n; ++s)
                                tok[static_cast<size_t>(s)] = mx::sample_logits_host(lg + static_cast<size_t>(s) * mx::Model::kVocab, mx::Model::kVocab, bench_sp[static_cast<size_t>(s)],
                                                                                    static_cast<uint64_t>(g[static_cast<size_t>(s)]));
                        }
                        const double all = ms_since(t1);
                        if (i >= 3) pms.push_back(all - eng.take_draft_ms(1));
                        for (int s = 0; s < n; ++s) anchor[static_cast<size_t>(s)] = tok[static_cast<size_t>(s)];
                    }
                    const double sp50 = pct(pms, 0.5);
                    std::printf("plain_sampled_round_same_process: form=%s rows=%d rounds=%d p50_ms=%.3f min_ms=%.3f tokens_per_s_at_p50=%.1f\n",
                                form == 0 ? "device_sampler" : "host_logits_and_host_sampler", n, a.plain_rounds, sp50, pct(pms, 0.0), 1000.0 * n / sp50);
                    std::snprintf(buf, sizeof(buf), ", \"plain_sampled_%s_p50_ms\": %.4f", form == 0 ? "device" : "host", sp50);
                    json += buf;
                }
                eng.take_sample_ms();
            }
        }
        json += "}";
    }
    json += "]\n";
    if (!a.json.empty()) {
        std::ofstream f(a.json);
        f << json;
    }
    print_memory(eng);
    return g1_failed ? 3 : 0;   // G1 hook: exit code 3 when a bit case of --g1-aba is not equal
}

double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size())))];
}

int run_bench(const Args& a, const std::vector<int32_t>& file) {
    mx::BatchEngine eng(batch_options(a, a.streams));
    print_memory(eng);
    const int N = a.streams;
    std::vector<int32_t> last(static_cast<size_t>(N));
    auto t0 = Clock::now();
    for (int s = 0; s < N; ++s) {
        if (!eng.open(s, a.seqs[static_cast<size_t>(s)].len + bench_budget(a))) throw std::runtime_error("bench: the pool is too small");
        last[static_cast<size_t>(s)] = mx::argmax_lowest(prefill(eng, s, prompt_of(file, a.seqs[static_cast<size_t>(s)]), a.chunk, true), mx::Model::kVocab);
    }
    const double prefill_ms = ms_since(t0);
    std::printf("bench_prefill: streams=%d ctx=%lld chunk=%d wall_ms=%.0f tokens_per_s=%.1f\n", N, static_cast<long long>(a.auto_ctx), a.chunk, prefill_ms,
                1000.0 * static_cast<double>(N) * static_cast<double>(a.auto_ctx) / prefill_ms);
    print_memory(eng);
    std::vector<int> ns;
    if (a.bench_n.empty()) ns.push_back(N);
    else
        for (int32_t v : mx::parse_token_ids(a.bench_n)) ns.push_back(v);
    std::string json = "[";
    std::vector<mx::RoundRow> rows;
    std::vector<int32_t> greedy(static_cast<size_t>(N));
    mx::Profile& prof = eng.profile();
    bool first = true;
    for (int n : ns) {
        if (n < 1 || n > N) usage("--bench-n value out of range");
        auto one_round = [&]() {
            rows.clear();
            for (int s = 0; s < n; ++s) rows.push_back(mx::RoundRow{s, last[static_cast<size_t>(s)]});
            eng.decode_round(rows.data(), n, greedy.data(), false);
            for (int s = 0; s < n; ++s) last[static_cast<size_t>(s)] = greedy[static_cast<size_t>(s)];
        };
        prof.enabled = false;
        for (int i = 0; i < a.warm; ++i) one_round();
        std::vector<double> ms;
        const int64_t ctx0 = eng.position(0);
        t0 = Clock::now();
        for (int i = 0; i < a.rounds; ++i) {
            const auto t1 = Clock::now();
            one_round();
            ms.push_back(ms_since(t1));
        }
        const double wall = ms_since(t0);
        double mean = 0;
        for (double v : ms) mean += v;
        mean /= static_cast<double>(ms.size());
        const double p50 = pct(ms, 0.5), p90 = pct(ms, 0.9), mn = pct(ms, 0.0);
        const double tps = 1000.0 * static_cast<double>(n) * static_cast<double>(a.rounds) / wall;
        std::printf("bench_round: rows=%d ctx=%lld rounds=%d p50_ms=%.3f p90_ms=%.3f min_ms=%.3f mean_ms=%.3f aggregate_tokens_per_s=%.1f expert_weights=%s "
                    "mean_distinct_experts=%.1f graph_rounds=%llu\n",
                    n, static_cast<long long>(ctx0), a.rounds, p50, p90, mn, mean, tps, a.expert_weights.c_str(), eng.take_mean_experts(),
                    static_cast<unsigned long long>(eng.replayed_rounds()));
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "%s{\"rows\": %d, \"ctx\": %lld, \"rounds\": %d, \"p50_ms\": %.4f, \"p90_ms\": %.4f, \"min_ms\": %.4f, \"mean_ms\": %.4f, "
                      "\"tokens_per_s\": %.2f, \"expert_weights\": \"%s\"",
                      first ? "" : ", ", n, static_cast<long long>(ctx0), a.rounds, p50, p90, mn, mean, tps, a.expert_weights.c_str());
        json += buf;
        first = false;
        if (a.prof_rounds > 0) {
            prof.clear();
            prof.enabled = true;
            t0 = Clock::now();
            for (int i = 0; i < a.prof_rounds; ++i) one_round();
            const double pw = ms_since(t0) / a.prof_rounds;
            prof.enabled = false;
            double node_ms[mx::kNodeCount] = {};
            uint64_t node_launch[mx::kNodeCount] = {};
            for (int v = 0; v <= mx::Model::kVisits; ++v)
                for (int k = 0; k < mx::kNodeCount; ++k) {
                    node_ms[k] += prof.ms[v][k];
                    node_launch[k] += prof.launches[v][k];
                }
            const double sum = prof.total_ms() / a.prof_rounds;
            std::printf("== profile: rows=%d, mean of %d rounds (a device synchronisation before and after each node group)\n", n, a.prof_rounds);
            std::printf("%-18s %10s %8s %10s\n", "node", "ms", "share", "launches");
            json += ", \"profiled_wall_ms\": " + std::to_string(pw) + ", \"nodes\": {";
            for (int k = 0; k < mx::kNodeCount; ++k) {
                const double m = node_ms[k] / a.prof_rounds;
                std::printf("%-18s %10.3f %7.1f%% %10.1f\n", mx::node_name(k), m, 100.0 * m / pw, static_cast<double>(node_launch[k]) / a.prof_rounds);
                std::snprintf(buf, sizeof(buf), "%s\"%s\": {\"ms\": %.4f, \"launches\": %.1f}", k ? ", " : "", mx::node_name(k), m,
                              static_cast<double>(node_launch[k]) / a.prof_rounds);
                json += buf;
            }
            std::printf("%-18s %10.3f %7.1f%%\n", "host_between_nodes", pw - sum, 100.0 * (pw - sum) / pw);
            std::printf("%-18s %10.3f %8s %10.1f   device_to_host_copies_per_round=%.1f\n", "profiled_wall", pw, "",
                        static_cast<double>(prof.total_launches()) / a.prof_rounds, static_cast<double>(prof.host_syncs) / a.prof_rounds);
            std::snprintf(buf, sizeof(buf), "}, \"host_between_nodes_ms\": %.4f, \"launches\": %.1f, \"host_copies\": %.1f", pw - sum,
                          static_cast<double>(prof.total_launches()) / a.prof_rounds, static_cast<double>(prof.host_syncs) / a.prof_rounds);
            json += buf;
        }
        json += "}";
    }
    for (int n : mx::parse_token_ids(a.sweep_n)) {
        if (n < 1 || n > N) usage("--sweep-n value out of range");
        auto timed = [&](double* p50, double* mn) {
            std::vector<double> ms;
            for (int i = 0; i < 14; ++i) {
                rows.clear();
                for (int s = 0; s < n; ++s) rows.push_back(mx::RoundRow{s, last[static_cast<size_t>(s)]});
                const auto t1 = Clock::now();
                eng.decode_round(rows.data(), n, greedy.data(), false);
                if (i >= 2) ms.push_back(ms_since(t1));
                for (int s = 0; s < n; ++s) last[static_cast<size_t>(s)] = greedy[static_cast<size_t>(s)];
            }
            *p50 = pct(ms, 0.5);
            *mn = pct(ms, 0.0);
        };
        double p50 = 0, mn = 0;
        timed(&p50, &mn);
        std::printf("sweep rows=%d cls=-1 v=-1 p50_ms=%.3f min_ms=%.3f (the rule of the engine)\n", n, p50, mn);
        for (int c = 0; c < 6; ++c) {
            for (int v = 0; v < mx::BatchEngine::round_variant_count(c); ++v) {
                eng.set_round_variant(c, v);
                timed(&p50, &mn);
                std::printf("sweep rows=%d cls=%d v=%d p50_ms=%.3f min_ms=%.3f\n", n, c, v, p50, mn);
            }
            eng.set_round_variant(c, -1);
        }
        timed(&p50, &mn);
        std::printf("sweep rows=%d cls=-1 v=-1 p50_ms=%.3f min_ms=%.3f (the rule of the engine, again)\n", n, p50, mn);
    }
    json += "]\n";
    if (!a.json.empty()) {
        std::ofstream f(a.json);
        f << json;
    }
    print_memory(eng);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// C1 hook: mode --ckpt, the card check of checkpoint and rewind of a slot (src/engine/batch_ckpt.cuh).
void write_lines(const std::string& path, const std::vector<std::string>& lines) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    for (const std::string& l : lines) f << l << "\n";
}

int run_ckpt(const Args& a, const std::vector<int32_t>& file) {
    const int cases = a.ckpt_cases, others = static_cast<int>(a.seqs.size()) - cases, E = a.ckpt_ext;
    if (cases < 1 || others < 0 || others + 1 > a.streams || E < 1) usage("--ckpt: the first --ckpt-cases sequences are the cases, then at most streams - 1 other sequences");
    int rounds_total = 0;
    int64_t need = 0;
    for (int c = 0; c < cases; ++c) {
        if (a.seqs[static_cast<size_t>(c)].n_new < 2) usage("--ckpt: NEW of a case must be 2 or more");
        rounds_total += 4 * (a.seqs[static_cast<size_t>(c)].n_new - 1);
        need = std::max(need, a.seqs[static_cast<size_t>(c)].len + E + a.seqs[static_cast<size_t>(c)].n_new);
    }
    rounds_total += a.ckpt_reps;
    for (int i = 0; i < others; ++i) need = std::max(need, a.seqs[static_cast<size_t>(cases + i)].len + 1 + rounds_total);
    mx::BatchOptions bo = batch_options(a, a.streams);
    bo.checkpoints = true;
    if (a.stream_ctx <= 0) bo.stream_ctx = need + 16;
    mx::BatchEngine eng(bo);
    std::unique_ptr<mx::DraftRef> dr;
    if (a.spec) {
        dr = std::make_unique<mx::DraftRef>(draft_options(a, eng));
        eng.attach_draft(dr->view());
    }
    print_memory(eng);
    const int V = mx::Model::kVocab;
    std::vector<int32_t> last(static_cast<size_t>(a.streams), 0), greedy(static_cast<size_t>(a.streams));
    std::vector<Trace> otr(static_cast<size_t>(others));
    std::vector<int> odone(static_cast<size_t>(others), 0);
    for (int i = 0; i < others; ++i) {
        const Seq& q = a.seqs[static_cast<size_t>(cases + i)];
        if (!eng.open(1 + i, q.len + 1 + rounds_total)) throw std::runtime_error("ckpt: the pool refused another stream");
        const float* lg = prefill(eng, 1 + i, prompt_of(file, q), a.chunk, true);
        last[static_cast<size_t>(1 + i)] = mx::argmax_lowest(lg, V);
        otr[static_cast<size_t>(i)].add(0, last[static_cast<size_t>(1 + i)], lg);
        odone[static_cast<size_t>(i)] = 1;
    }
    int greedy_diffs = 0, fails = 0;
    std::vector<mx::RoundRow> rows;
    // n rounds of slot 0 from token `tok`, with the other streams in each round. Round g copies the logits when
    // g is a multiple of --logits-every (trace line with hash); else the trace line is step and token.
    auto run_rounds = [&](Trace& tr, int32_t tok, int n) -> int32_t {
        for (int g = 1; g <= n; ++g) {
            rows.clear();
            rows.push_back(mx::RoundRow{0, tok});
            for (int i = 0; i < others; ++i) rows.push_back(mx::RoundRow{1 + i, last[static_cast<size_t>(1 + i)]});
            const int R = static_cast<int>(rows.size());
            const bool with_logits = a.logits_every > 0 && g % a.logits_every == 0;
            const float* lg = eng.decode_round(rows.data(), R, greedy.data(), with_logits);
            for (int r = 0; r < R; ++r) {
                int32_t t = greedy[static_cast<size_t>(r)];
                const float* row = with_logits ? lg + static_cast<size_t>(r) * V : nullptr;
                if (row) {
                    t = mx::argmax_lowest(row, V);
                    greedy_diffs += t != greedy[static_cast<size_t>(r)];
                }
                Trace& dst = r == 0 ? tr : otr[static_cast<size_t>(r - 1)];
                const int step = r == 0 ? g : odone[static_cast<size_t>(r - 1)]++;
                if (row) dst.add(step, t, row);
                else dst.add_token(step, t);
                if (r == 0) tok = t;
                else last[static_cast<size_t>(r)] = t;
            }
        }
        return tok;
    };
    // The 7 draft tokens of slot 0 after `anchor` (with --spec; the state of the draft model of the slot).
    auto draft = [&](int32_t anchor) {
        std::vector<int32_t> out(7, -1);
        const int32_t s0 = 0;
        if (a.spec) eng.draft_step(&s0, &anchor, 1, out.data());
        return out;
    };
    bool all_same = true;
    for (int c = 0; c < cases; ++c) {
        const Seq& q = a.seqs[static_cast<size_t>(c)];
        const int K = q.n_new;
        const std::vector<int32_t> p2 = prompt_of(file, Seq{q.off, q.len + E, 1, 0});
        const std::vector<int32_t> p1(p2.begin(), p2.begin() + q.len), ext(p2.begin() + q.len, p2.end());
        Trace A, B, C, D;
        // A: a new slot: prefill, checkpoint, K tokens.
        if (!eng.open(0, q.len + K)) throw std::runtime_error("ckpt: the pool refused the case");
        const float* lg = prefill(eng, 0, p1, a.chunk, true);
        const int32_t first = mx::argmax_lowest(lg, V);
        A.add(0, first, lg);
        eng.checkpoint(0);
        const double ck_ms = eng.checkpoint_stat(0);
        fails += eng.checkpoint_position(0) != q.len || eng.position(0) != q.len;
        const std::vector<int32_t> dA0 = draft(first);
        const int32_t endA = run_rounds(A, first, K - 1);
        const std::vector<int32_t> dA1 = draft(endA);
        // A reservation above stream_ctx is refused with no change.
        fails += eng.rewind(0, eng.memory().stream_ctx + 1) || eng.position(0) != q.len + K - 1 || eng.checkpoint_position(0) != q.len;
        // B: rewind, the equal prompt (the first token is the stored one), K tokens.
        const double unm0 = eng.checkpoint_stat(4);
        if (!eng.rewind(0, q.len + K)) throw std::runtime_error("ckpt: rewind refused");
        const double rw_ms = eng.checkpoint_stat(1), unm1 = eng.checkpoint_stat(4);
        fails += eng.position(0) != q.len;
        B.lines.push_back(A.lines[0]);
        const std::vector<int32_t> dB0 = draft(first);
        const int32_t endB = run_rounds(B, first, K - 1);
        const std::vector<int32_t> dB1 = draft(endB);
        // C: rewind, a prompt that has E more tokens: prefill of the E tokens, a new checkpoint, K tokens.
        if (!eng.rewind(0, q.len + E + K)) throw std::runtime_error("ckpt: rewind refused");
        const double rw2_ms = eng.checkpoint_stat(1);
        lg = prefill(eng, 0, ext, a.chunk, true);
        const int32_t first_c = mx::argmax_lowest(lg, V);
        C.add(0, first_c, lg);
        eng.checkpoint(0);
        fails += eng.checkpoint_position(0) != q.len + E;
        const std::vector<int32_t> dC0 = draft(first_c);
        const int32_t endC = run_rounds(C, first_c, K - 1);
        const std::vector<int32_t> dC1 = draft(endC);
        // D: a new slot with the longer prompt and the same chunk limits (the first prompt, then the E tokens).
        eng.release(0);
        fails += eng.checkpoint_position(0) != -1;
        if (!eng.open(0, q.len + E + K)) throw std::runtime_error("ckpt: the pool refused the case");
        prefill(eng, 0, p1, a.chunk, false);
        lg = prefill(eng, 0, ext, a.chunk, true);
        const int32_t first_d = mx::argmax_lowest(lg, V);
        D.add(0, first_d, lg);
        const std::vector<int32_t> dD0 = draft(first_d);
        const int32_t endD = run_rounds(D, first_d, K - 1);
        const std::vector<int32_t> dD1 = draft(endD);
        eng.release(0);
        const bool same_ab = A.lines == B.lines, same_cd = C.lines == D.lines;
        const int draft_same = (dA0 == dB0) + (dA1 == dB1) + (dC0 == dD0) + (dC1 == dD1);
        all_same = all_same && same_ab && same_cd && draft_same == 4;
        const std::string base = a.trace_dir + "/case" + std::to_string(c) + "_";
        write_lines(base + "A.trace", A.lines);
        write_lines(base + "B.trace", B.lines);
        write_lines(base + "C.trace", C.lines);
        write_lines(base + "D.trace", D.lines);
        std::printf("ckpt_case: case=%d len=%lld ext=%d new=%d equal_prompt_same=%d longer_prompt_same=%d draft_checks_same=%d/4 draft_model=%d "
                    "checkpoint_ms=%.3f rewind_ms=%.3f rewind_unmapped_blocks=%.0f rewind_longer_ms=%.3f\n",
                    c, static_cast<long long>(q.len), E, K, same_ab ? 1 : 0, same_cd ? 1 : 0, draft_same, a.spec ? 1 : 0, ck_ms, rw_ms, unm1 - unm0, rw2_ms);
    }
    for (int i = 0; i < others; ++i) write_lines(a.trace_dir + "/other" + std::to_string(i) + ".trace", otr[static_cast<size_t>(i)].lines);
    if (a.ckpt_reps > 0) {
        // Time of checkpoint and rewind: a slot with the first prompt of case 0; one round between the two calls.
        const Seq& q = a.seqs[0];
        if (!eng.open(0, q.len + a.ckpt_reps + 1)) throw std::runtime_error("ckpt: the pool refused the case");
        const float* lg = prefill(eng, 0, prompt_of(file, q), a.chunk, true);
        const int32_t first = mx::argmax_lowest(lg, V);
        std::vector<double> ck, rw;
        Trace t0;
        for (int i = 0; i < a.ckpt_reps; ++i) {
            eng.checkpoint(0);
            ck.push_back(eng.checkpoint_stat(0));
            run_rounds(t0, first, 1);
            if (!eng.rewind(0, q.len + a.ckpt_reps + 1)) throw std::runtime_error("ckpt: rewind refused");
            rw.push_back(eng.checkpoint_stat(1));
        }
        eng.release(0);
        std::sort(ck.begin(), ck.end());
        std::sort(rw.begin(), rw.end());
        std::printf("ckpt_time: reps=%d len=%lld streams=%d checkpoint_ms_min=%.3f checkpoint_ms_p50=%.3f checkpoint_ms_max=%.3f rewind_ms_min=%.3f rewind_ms_p50=%.3f "
                    "rewind_ms_max=%.3f\n",
                    a.ckpt_reps, static_cast<long long>(q.len), a.streams, ck.front(), ck[ck.size() / 2], ck.back(), rw.front(), rw[rw.size() / 2], rw.back());
    }
    print_memory(eng);
    std::printf("ckpt: cases=%d others=%d streams=%d all_same=%d fails=%d device_greedy_diffs=%d graph_rounds=%llu shadow_slab_bytes=%.0f draft_shadow_bytes=%.0f trace_dir=%s\n",
                cases, others, a.streams, all_same ? 1 : 0, fails, greedy_diffs, static_cast<unsigned long long>(eng.replayed_rounds()), eng.checkpoint_stat(2),
                eng.checkpoint_stat(3), a.trace_dir.c_str());
    return all_same && fails == 0 && greedy_diffs == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        const std::vector<int32_t> file = mx::read_token_file(a.ids);
        if (file.empty()) usage("the token id file is empty");
        if (a.ref_single) return run_ref_single(a, file);
        if (a.ckpt) return run_ckpt(a, file);   // C1 hook
        if (a.batch) return a.spec ? run_spec_batch(a, file) : run_batch(a, file);
        return a.spec ? run_spec_bench(a, file) : run_bench(a, file);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mx_decode: error: %s\n", e.what());
        return 1;
    }
}
