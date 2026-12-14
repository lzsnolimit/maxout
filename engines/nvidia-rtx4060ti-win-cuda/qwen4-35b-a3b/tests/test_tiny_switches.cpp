// GPU tests of the runner on the synthetic tiny model (tests/tiny_model.hpp): reference switches, slot table,
// prefill paths and error paths. No production model.
//
//   test_tiny_switches              the same decode sequence with each reference switch, against the default path
//   test_tiny_switches errors       bad arguments, a KV pool that is too small, a closed PLE reader
//   test_tiny_switches idx          the indexer score variants of the chunk prefill (one child process for each)
//   test_tiny_switches idx-child    (used by `idx`) prints the result hash of one process
//   test_tiny_switches auto_kv      automatic size of the KV pool, with and without wide prefill
//
// The weights are random, so each check is an equality between two paths of the engine or a check of a counter or
// a state. The prefill calls use chunks of 128 or 256 tokens (QWEN4_PREFILL_CHUNK): the routed MoE kernel of the
// prefill path is bit-stable only for chunks of 256 tokens or less (above that it uses atomicAdd in an order that
// is not fixed). The one check with larger chunks (wide prefill) uses a tolerance.
// VRAM: about 0.65 GiB (one runner at a time). Run time: about 1 minute without optimization.

#include "engine/qwen4_cuda_runner.hpp"
#include "kernels/exl3_gemv_gemm.cuh"
#include "tiny_model.hpp"
#include "tiny_proc.hpp"
#include "tokenizer/qwen4_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <regex>
#include <string>
#include <unordered_map>
#include <vector>

using qwen4::Qwen4CudaRunner;
using qwen4::tiny::set_env_var;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("[FAIL] %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define REQUIRE(c) do { if (!(c)) { std::printf("[FAIL] %s:%d %s (stop)\n", __FILE__, __LINE__, #c); ++g_fail; return false; } } while (0)

namespace {

constexpr int kGen = 24;   // tokens of each decode sequence behind its first token

uint64_t fnv(uint64_t h, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}
constexpr uint64_t kFnv0 = 1469598103934665603ULL;

uint64_t hash_logits(const std::vector<uint16_t>& l, uint64_t h = kFnv0) { return fnv(h, l.data(), l.size() * sizeof(uint16_t)); }

float f16_to_f32(uint16_t h) {
    const uint32_t sgn = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) {
            f = sgn;
        } else {
            int shift = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++shift; }
            m &= 0x3ffu;
            f = sgn | (static_cast<uint32_t>(127 - 14 - shift) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = sgn | 0x7f800000u | (m << 13);
    } else {
        f = sgn | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// Largest absolute difference of two logit rows; *rel_rms = RMS of the difference / RMS of `a`; *margin = top-1
// minus top-2 of `a`.
float logit_diff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, float* rel_rms, float* margin) {
    *rel_rms = 1e30f;
    *margin = 0.0f;
    if (a.size() != b.size() || a.empty()) return 1e30f;
    float d = 0.0f, top1 = -1e30f, top2 = -1e30f;
    double sq_d = 0.0, sq_a = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float x = f16_to_f32(a[i]);
        const float e = x - f16_to_f32(b[i]);
        d = std::max(d, std::fabs(e));
        sq_d += static_cast<double>(e) * e;
        sq_a += static_cast<double>(x) * x;
        if (x > top1) { top2 = top1; top1 = x; } else if (x > top2) { top2 = x; }
    }
    *rel_rms = static_cast<float>(std::sqrt(sq_d / std::max(sq_a, 1e-30)));
    *margin = top1 - top2;
    return d;
}

bool same_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b, size_t n) {
    if (a.size() < n || b.size() < n) return false;
    return std::equal(a.begin(), a.begin() + static_cast<ptrdiff_t>(n), b.begin());
}

void print_seq(const char* tag, const std::vector<int32_t>& s) {
    std::printf("%s:", tag);
    for (int32_t t : s) std::printf(" %d", t);
    std::printf("\n");
}

// Text of pseudo-random lower-case words with at least `min_tokens` tokens, as a chat prompt.
std::vector<int32_t> make_prompt(const qwen4::Qwen4Tokenizer& tok, uint32_t seed, int min_tokens) {
    std::string text;
    uint32_t x = seed;
    while (true) {
        std::string w;
        x = x * 1664525u + 1013904223u;
        const int len = 2 + static_cast<int>((x >> 24) % 6);
        for (int i = 0; i < len; ++i) {
            x = x * 1664525u + 1013904223u;
            w += static_cast<char>('a' + (x >> 24) % 26);
        }
        text += w;
        text += ((x >> 8) % 11 == 0) ? ".\n" : " ";
        if (static_cast<int>(tok.encode(text).size()) >= min_tokens) break;
    }
    return tok.encode_chat_prompt("", text, false);
}

struct Env {
    std::filesystem::path dir;
    qwen4::tiny::TinyModelInfo info;
    std::vector<int32_t> prompt[3];
};

// Results of one runner configuration. Two configurations are compared field by field.
struct Result {
    int32_t next[3] = {-1, -1, -1};
    uint64_t prefill_logits = 0;                           // logits behind prompt 0
    uint64_t decode_logits = 0;                            // logits of all plain decode steps of slot 0
    std::map<std::string, std::vector<int32_t>> tokens;    // greedy token sequences (kGen + 1 tokens each)
    std::map<std::string, int> accepted;                   // accepted drafts of the round sequences
    std::vector<int32_t> sampled;                          // tokens of the sampled rounds
    int graph_fork = -1;
    bool ple_early = false;
    uint64_t fork_regions = 0, fork_faults = 0;
    uint64_t early_tokens = 0, late_tokens = 0;
    uint64_t suffix_copies = 0, invalidations = 0;
    uint64_t captures = 0;
};

size_t g_vram_free0 = 0;   // free VRAM before the first runner (the CUDA context exists)

struct Scenario {
    Qwen4CudaRunner& r;
    const Env& env;
    std::string err;
    Qwen4CudaRunner::SlotCheckpoint ck[4];   // ck[1] is not used: slot 1 gets the state of slot 0
    std::vector<int32_t> ref[4];             // plain single-stream decode of each slot (slot 1 = slot 0)
    int32_t next[4] = {-1, -1, -1, -1};
    std::vector<uint16_t> lg0;
    int pages_total = 0;
    bool ref_kernels = false;
    bool suffix_on = true;                   // false with QWEN4_SUFFIX_DRAFT=0

    Scenario(Qwen4CudaRunner& runner, const Env& e) : r(runner), env(e) {}

    const std::vector<int32_t>& prompt_of(int slot) const { return env.prompt[slot < 2 ? 0 : slot - 1]; }

    bool prefill(int slot, const std::vector<int32_t>& ids, int32_t& nxt, std::vector<uint16_t>* logits) {
        r.reset_slot(slot);
        r.bind_slot(slot);
        return r.forward_tokens(ids.data(), static_cast<int>(ids.size()), nxt, logits, false, &err, true);
    }

    // Puts the checkpoint of `slot` back and gives `seed` to the suffix index (default: the prompt).
    bool restore(int slot, const std::vector<int32_t>* seed = nullptr) {
        const std::vector<int32_t>& ids = seed ? *seed : prompt_of(slot);
        if (!r.restore_slot_checkpoint(slot, ck[slot == 1 ? 0 : slot], &err)) return false;
        r.seed_slot_suffix(slot, ids.data(), static_cast<int>(ids.size()));
        return true;
    }
    bool restore_all() { return restore(0) && restore(1) && restore(2) && restore(3); }

    bool decode_plain(int32_t first, std::vector<int32_t>& seq, uint64_t* logit_hash) {
        seq.assign(1, first);
        for (int i = 0; i < kGen; ++i) {
            int32_t nxt = -1;
            std::vector<uint16_t> lg;
            REQUIRE(r.forward_tokens(&seq.back(), 1, nxt, logit_hash ? &lg : nullptr, false, &err));
            if (logit_hash) *logit_hash = hash_logits(lg, *logit_hash);
            seq.push_back(nxt);
        }
        return true;
    }

    template <typename Round>
    bool decode_rounds(const char* tag, int32_t first, Result& out, Round&& round) {
        std::vector<int32_t> seq(1, first);
        int rounds = 0, accepted = 0;
        while (static_cast<int>(seq.size()) < kGen + 1) {
            std::vector<int32_t> em;
            int acc = 0;
            REQUIRE(round(seq.back(), em, acc));
            REQUIRE(!em.empty());
            CHECK(static_cast<int>(em.size()) == acc + 1);
            seq.insert(seq.end(), em.begin(), em.end());
            accepted += acc;
            ++rounds;
        }
        seq.resize(static_cast<size_t>(kGen + 1));
        std::printf("  [%s] rounds=%d accepted_drafts=%d\n", tag, rounds, accepted);
        out.tokens[tag] = seq;
        out.accepted[tag] = accepted;
        return true;
    }

    // Multi-slot greedy MTP rounds on the slots `sids` until each stream has kGen tokens more.
    bool multi_mtp(const char* tag, const int* sids, int W, int k_override, Result& out, const int* expect_acc = nullptr) {
        std::vector<int32_t> seqs[4];
        int32_t cur[4] = {};
        int accepted = 0, rounds = 0;
        for (int w = 0; w < W; ++w) { cur[w] = next[sids[w]]; seqs[w].assign(1, cur[w]); }
        while (true) {
            bool done = true;
            for (int w = 0; w < W; ++w) done = done && static_cast<int>(seqs[w].size()) >= kGen + 1;
            if (done || (expect_acc && rounds == 3)) break;
            std::vector<int32_t> em[4];
            int acc[4] = {};
            REQUIRE(r.decode_mtp_batch_w_round(sids, cur, W, em, acc, &err, k_override));
            for (int w = 0; w < W; ++w) {
                REQUIRE(!em[w].empty());
                CHECK(static_cast<int>(em[w].size()) == acc[w] + 1);
                if (expect_acc && expect_acc[w] >= 0) CHECK(acc[w] == expect_acc[w]);
                seqs[w].insert(seqs[w].end(), em[w].begin(), em[w].end());
                cur[w] = seqs[w].back();
                accepted += acc[w];
            }
            ++rounds;
        }
        std::printf("  [%s] rounds=%d accepted_drafts=%d\n", tag, rounds, accepted);
        for (int w = 0; w < W; ++w) {
            // With a fixed round count the token count is at least 1 + rounds: compare that part.
            const size_t n = std::min(seqs[w].size(), static_cast<size_t>(expect_acc ? 4 : kGen + 1));
            seqs[w].resize(n);
            // Each stream gives the tokens of its single-stream plain decode.
            const bool same = same_prefix(ref[sids[w]], seqs[w], n);
            if (!ref_kernels) CHECK(same);
            if (!same) print_seq("    got", seqs[w]);
            out.tokens[std::string(tag) + ".s" + std::to_string(sids[w])] = seqs[w];
        }
        out.accepted[tag] = accepted;
        return true;
    }

    // Sampled multi-slot rounds (temperature 0.7) on W slots, then rounds with penalties on slot 0.
    bool sampled(std::vector<int32_t>& out_tokens) {
        out_tokens.clear();
        REQUIRE(restore_all());
        const int sids[4] = {0, 1, 2, 3};
        maxout::SamplingParams sps[4]{};
        for (int w = 0; w < 4; ++w) {
            sps[w].temperature = 0.7f;
            sps[w].top_p = 0.95f;
            sps[w].seed = 42ULL + static_cast<uint64_t>(w) * 997ULL;
        }
        int32_t cur[4] = {next[0], next[1], next[2], next[3]};
        int n_tok[4] = {};
        for (int round = 0; round < 64; ++round) {
            bool done = true;
            for (int w = 0; w < 4; ++w) done = done && n_tok[w] >= kGen;
            if (done) break;
            uint64_t salts[4] = {};
            for (int w = 0; w < 4; ++w) salts[w] = static_cast<uint64_t>(round + 1) * 16ULL + static_cast<uint64_t>(w) * 1000003ULL;
            std::vector<int32_t> em[4];
            int acc[4] = {};
            REQUIRE(r.decode_mtp_batch_w_sampled_round(sids, cur, sps, salts, nullptr, 4, em, acc, &err));
            for (int w = 0; w < 4; ++w) {
                REQUIRE(!em[w].empty());
                CHECK(acc[w] >= 0 && acc[w] < static_cast<int>(em[w].size()) + 1);
                for (int32_t t : em[w]) CHECK(t >= 0 && t < env.info.vocab_size);
                out_tokens.push_back(-1 - w);
                out_tokens.insert(out_tokens.end(), em[w].begin(), em[w].end());
                n_tok[w] += static_cast<int>(em[w].size());
                cur[w] = em[w].back();
            }
        }
        for (int w = 0; w < 4; ++w) {
            CHECK(n_tok[w] >= kGen);
            CHECK(r.slot_seq_pos(w) == static_cast<int>(prompt_of(w).size()) + n_tok[w]);
        }
        // One slot with repetition, presence and frequency penalties on the tokens of the prompt.
        REQUIRE(restore(0));
        maxout::SamplingParams sp{};
        sp.temperature = 0.7f;
        sp.top_p = 0.95f;
        sp.repetition_penalty = 1.3f;
        sp.presence_penalty = 0.5f;
        sp.frequency_penalty = 0.25f;
        sp.seed = 12345ULL;
        std::unordered_map<int32_t, int> counts;
        for (int32_t t : env.prompt[0]) counts[t] += 1;
        const std::unordered_map<int32_t, int>* tcs[1] = {&counts};
        const int sid0 = 0;
        int32_t c0 = next[0];
        out_tokens.push_back(-9);
        for (int round = 0; round < 8; ++round) {
            const uint64_t salt = static_cast<uint64_t>(round + 1) * 16ULL;
            std::vector<int32_t> em[1];
            int acc[1] = {};
            REQUIRE(r.decode_mtp_batch_w_sampled_round(&sid0, &c0, &sp, &salt, tcs, 1, em, acc, &err));
            REQUIRE(!em[0].empty());
            for (int32_t t : em[0]) { counts[t] += 1; out_tokens.push_back(t); }
            c0 = em[0].back();
        }
        return true;
    }

    bool run(Result& out);
    bool extras(const Result& base);
    bool wide_chunks();
    void finish();
};

bool Scenario::run(Result& out) {
    ref_kernels = qwen4::exl3_force_reference();
    pages_total = r.kv_pool().num_pages();
    CHECK(r.kv_pool().free_page_count() == pages_total);
    CHECK(r.max_slots() == 4);

    // ---- prefill of 3 prompts (slots 0, 2, 3) and their checkpoints ----
    REQUIRE(prefill(0, env.prompt[0], next[0], &lg0));
    REQUIRE(r.export_slot_checkpoint(0, ck[0], &err));
    next[1] = next[0];
    for (int s = 2; s < 4; ++s) {
        REQUIRE(prefill(s, env.prompt[s - 1], next[s], nullptr));
        REQUIRE(r.export_slot_checkpoint(s, ck[s], &err));
        CHECK(r.slot_seq_pos(s) == static_cast<int>(env.prompt[s - 1].size()));
        CHECK(r.slot_mtp_seq_pos(s) == static_cast<int>(env.prompt[s - 1].size()) - 1);
    }
    out.next[0] = next[0]; out.next[1] = next[2]; out.next[2] = next[3];
    out.prefill_logits = hash_logits(lg0);
    CHECK(static_cast<int>(lg0.size()) == env.info.vocab_size);

    // ---- single-stream plain decode of each slot. The switch from slot 0 to slot 2 and to slot 3 makes the
    //      single-stream graphs of the slot before invalid.
    r.bind_slot(0);
    out.decode_logits = kFnv0;
    REQUIRE(decode_plain(next[0], ref[0], &out.decode_logits));
    ref[1] = ref[0];
    for (int s = 2; s < 4; ++s) {
        r.bind_slot(s);
        CHECK(r.active_slot() == s);
        REQUIRE(decode_plain(next[s], ref[s], nullptr));
        CHECK(r.slot_seq_pos(s) == static_cast<int>(env.prompt[s - 1].size()) + kGen);
    }
    out.tokens["plain.s0"] = ref[0];
    out.tokens["plain.s2"] = ref[2];
    out.tokens["plain.s3"] = ref[3];

    // ---- single-stream speculative rounds on slot 0: the tokens of plain decode ----
    struct Single { const char* tag; int mode; int arg; };
    const Single singles[] = {{"mtp3", 0, 3}, {"adapt", 1, 0}, {"tree9", 2, 9}, {"tree13", 2, 13}};
    for (const Single& sg : singles) {
        REQUIRE(restore(0));
        r.bind_slot(0);
        REQUIRE(decode_rounds(sg.tag, next[0], out, [&](int32_t cur, std::vector<int32_t>& em, int& acc) {
            if (sg.mode == 0) return r.decode_mtp_round(cur, sg.arg, em, acc, &err);
            if (sg.mode == 1) return r.decode_mtp_adapt_tree_round(cur, em, acc, &err);
            return r.decode_mtp_tree_round(cur, em, acc, &err, sg.arg);
        }));
        CHECK(out.tokens[sg.tag] == ref[0]);
        if (out.tokens[sg.tag] != ref[0]) print_seq(sg.tag, out.tokens[sg.tag]);
    }

    // ---- multi-slot plain rounds, 4 slots ----
    {
        REQUIRE(restore_all());
        const int sids[4] = {0, 1, 2, 3};
        std::vector<int32_t> seqs[4];
        int32_t cur[4];
        for (int w = 0; w < 4; ++w) { cur[w] = next[w]; seqs[w].assign(1, cur[w]); }
        for (int i = 0; i < kGen; ++i) {
            int32_t nxt[4] = {};
            REQUIRE(r.forward_batch_plain_w(sids, cur, 4, nxt, nullptr, &err));
            for (int w = 0; w < 4; ++w) { cur[w] = nxt[w]; seqs[w].push_back(nxt[w]); }
        }
        for (int w = 0; w < 4; ++w) {
            if (!ref_kernels) CHECK(seqs[w] == ref[w]);
            out.tokens["plain_w4.s" + std::to_string(w)] = seqs[w];
        }
    }

    // ---- multi-slot greedy MTP rounds: 4 slots, 2 slots in another order, 3 slots with a draft depth of 2 ----
    {
        const int s4[4] = {0, 1, 2, 3};
        REQUIRE(restore_all());
        REQUIRE(multi_mtp("mtp_w4", s4, 4, 0, out));
        CHECK(out.tokens["mtp_w4.s0"] == out.tokens["mtp_w4.s1"]);   // the same state gives the same tokens
        const int s2[2] = {3, 1};
        REQUIRE(restore_all());
        REQUIRE(multi_mtp("mtp_w2", s2, 2, 0, out));
        const int s3[3] = {0, 1, 2};
        REQUIRE(restore_all());
        REQUIRE(multi_mtp("mtp_w3k2", s3, 3, 2, out));
    }

    // ---- sampled rounds ----
    REQUIRE(sampled(out.sampled));

    // ---- suffix drafts. The suffix index of a slot gets "prompt, reference tokens, prompt": the tail of the
    //      context has a match whose continuation is the reference, so each draft token is correct.
    {
        std::vector<int32_t> seed = env.prompt[0];
        seed.insert(seed.end(), ref[0].begin(), ref[0].end());
        seed.insert(seed.end(), env.prompt[0].begin(), env.prompt[0].end());
        // Single stream, K = 4: 4 rounds give 20 tokens, all drafts accepted.
        REQUIRE(restore(0, &seed));
        r.bind_slot(0);
        std::vector<int32_t> seq(1, next[0]);
        int accepted = 0;
        for (int round = 0; round < 4; ++round) {
            std::vector<int32_t> em;
            int acc = 0;
            REQUIRE(r.decode_mtp_round(seq.back(), 4, em, acc, &err));
            REQUIRE(!em.empty());
            seq.insert(seq.end(), em.begin(), em.end());
            accepted += acc;
        }
        std::printf("  [suffix single] tokens=%d accepted_drafts=%d\n", static_cast<int>(seq.size()) - 1, accepted);
        CHECK(same_prefix(ref[0], seq, std::min(seq.size(), ref[0].size())));
        if (suffix_on && !ref_kernels) CHECK(accepted == 16);
        seq.resize(std::min(seq.size(), static_cast<size_t>(5)));
        out.tokens["suffix_single"] = seq;
        // Two slots with a suffix match (no draft pass at all), K = 5.
        const int both[2] = {0, 1};
        const int acc_both[2] = {suffix_on ? 5 : -1, suffix_on ? 5 : -1};
        REQUIRE(restore(0, &seed) && restore(1, &seed));
        REQUIRE(multi_mtp("suffix_w2", both, 2, 0, out, acc_both));
        // One slot with a suffix match beside one slot with MTP drafts.
        const int mixed[2] = {0, 2};
        const int acc_mixed[2] = {suffix_on ? 5 : -1, -1};
        REQUIRE(restore(0, &seed) && restore(2));
        REQUIRE(multi_mtp("suffix_mixed", mixed, 2, 0, out, acc_mixed));
    }

    out.graph_fork = r.graph_fork();
    out.ple_early = r.ple_early_read();
    out.fork_regions = r.fork_regions();
    out.fork_faults = r.fork_faults();
    out.early_tokens = r.ple_early_stats().early_tokens;
    out.late_tokens = r.ple_early_stats().late_tokens;
    out.suffix_copies = r.serving_counters().suffix_sync_copies;
    out.invalidations = r.serving_counters().single_graph_invalidations;
    out.captures = ink4060::DecodeCudaGraph::total_captures();
    CHECK(out.fork_faults == 0);
    CHECK(r.ple_early_stats().rounds > 0);
    return true;
}

void Scenario::finish() {
    for (int s = 0; s < 4; ++s) r.release_checkpoint(ck[s]);
    for (int s = 0; s < 4; ++s) r.reset_slot(s);
    CHECK(r.kv_pool().free_page_count() == pages_total);
}

// More checks on the runner of the default configuration (after run()).
bool Scenario::extras(const Result& base) {
    // ---- set_graph_fork at run time: the graphs are dropped and made again, the bits do not change ----
    {
        const struct { int mask; int in_force; } steps[] = {{0, 0}, {8, 0}, {2, 2}, {31, 23}};
        for (const auto& st : steps) {
            const uint64_t caps0 = ink4060::DecodeCudaGraph::total_captures();
            CHECK(r.set_graph_fork(st.mask));
            CHECK(r.graph_fork() == st.in_force);
            REQUIRE(restore(0));
            r.bind_slot(0);
            std::vector<int32_t> seq;
            uint64_t h = kFnv0;
            REQUIRE(decode_plain(next[0], seq, &h));
            CHECK(seq == ref[0]);
            CHECK(h == base.decode_logits);
            CHECK(ink4060::DecodeCudaGraph::total_captures() >= caps0 + 2);   // both graphs of the plain step
        }
        CHECK(r.fork_faults() == 0);
    }

    // ---- PLE lookahead across prefill calls (slot 3, prompt 2). Reference: one call. ----
    const std::vector<int32_t>& p = env.prompt[2];
    const int n = static_cast<int>(p.size());
    REQUIRE(n >= 256 + 16);
    int32_t nx_ref = -1;
    std::vector<uint16_t> lg_ref;
    REQUIRE(prefill(3, p, nx_ref, &lg_ref));
    CHECK(nx_ref == next[3]);
    auto two_calls = [&](int slot, int lookahead, int32_t& nx, std::vector<uint16_t>& lg) {
        r.reset_slot(slot);
        r.bind_slot(slot);
        int32_t t = -1;
        return r.forward_tokens(p.data(), 128, t, nullptr, false, &err, true, lookahead) &&
               r.forward_tokens(p.data() + 128, n - 128, nx, &lg, false, &err, true);
    };
    {
        // Hit: the second call starts with the 128 tokens that the first call named.
        const uint64_t h0 = r.ple_lookahead_hits(), m0 = r.ple_lookahead_misses();
        int32_t nx = -1;
        std::vector<uint16_t> lg;
        REQUIRE(two_calls(3, n - 128, nx, lg));
        CHECK(r.ple_lookahead_hits() == h0 + 1);
        CHECK(r.ple_lookahead_misses() == m0);
        CHECK(nx == nx_ref);
        CHECK(lg == lg_ref);
        CHECK(r.slot_seq_pos(3) == n);
    }
    {
        // Miss: the first call named 64 tokens, the first chunk of the second call has 128.
        const uint64_t h0 = r.ple_lookahead_hits(), m0 = r.ple_lookahead_misses();
        int32_t nx = -1;
        std::vector<uint16_t> lg;
        REQUIRE(two_calls(3, 64, nx, lg));
        CHECK(r.ple_lookahead_hits() == h0);
        CHECK(r.ple_lookahead_misses() == m0 + 1);
        CHECK(nx == nx_ref);
        CHECK(lg == lg_ref);
    }
    {
        // Miss: the next prefill call is on another slot. A lookahead of 8 tokens or less starts no read.
        const uint64_t h0 = r.ple_lookahead_hits(), m0 = r.ple_lookahead_misses();
        r.reset_slot(3);
        r.bind_slot(3);
        int32_t t = -1;
        REQUIRE(r.forward_tokens(p.data(), 128, t, nullptr, false, &err, true, n - 128));
        int32_t nx = -1;
        std::vector<uint16_t> lg;
        REQUIRE(prefill(1, p, nx, &lg));
        CHECK(r.ple_lookahead_hits() == h0);
        CHECK(r.ple_lookahead_misses() == m0 + 1);
        CHECK(nx == nx_ref);
        CHECK(lg == lg_ref);
        REQUIRE(two_calls(3, 8, nx, lg));
        CHECK(r.ple_lookahead_hits() == h0);
        CHECK(r.ple_lookahead_misses() == m0 + 1);
        CHECK(lg == lg_ref);
    }
    {
        // QWEN4_PREFILL_TRACE prints one line for each chunk and changes no bit.
        set_env_var("QWEN4_PREFILL_TRACE", "1");
        int32_t nx = -1;
        std::vector<uint16_t> lg;
        const bool ok = prefill(3, p, nx, &lg);
        set_env_var("QWEN4_PREFILL_TRACE", nullptr);
        REQUIRE(ok);
        CHECK(nx == nx_ref);
        CHECK(lg == lg_ref);
    }

    // ---- MTP tail fill (set_mtp_fill_from). The MTP ring of one of 4 slots has 1,024 tokens. A prompt of 1,200
    //      tokens with a fill from token 1,200 - 1,024 - 16 gives the same MTP rounds as the full fill.
    {
        const int ring = r.mtp_ring_tokens();
        CHECK(ring == 1024);
        const int big = ring + 176;
        std::vector<int32_t> ids(static_cast<size_t>(big));
        for (int i = 0; i < big; ++i) ids[static_cast<size_t>(i)] = 2610 + ((i * 131 + (i / 97) * 17) % 3000);
        struct Fill { int32_t nx = -1; std::vector<uint16_t> lg; std::vector<int32_t> seq; std::vector<int> acc; int mtp_pos = -1; uint64_t skipped = 0; };
        auto run_fill = [&](int fill_from, Fill& f) {
            const uint64_t s0 = r.mtp_fill_skipped_tokens();
            r.set_mtp_fill_from(fill_from);
            const bool ok = prefill(2, ids, f.nx, &f.lg);
            r.set_mtp_fill_from(0);
            if (!ok) return false;
            f.skipped = r.mtp_fill_skipped_tokens() - s0;
            f.mtp_pos = r.slot_mtp_seq_pos(2);
            f.seq.assign(1, f.nx);
            for (int round = 0; round < 8; ++round) {
                std::vector<int32_t> em;
                int acc = 0;
                if (!r.decode_mtp_round(f.seq.back(), 4, em, acc, &err)) return false;
                f.seq.insert(f.seq.end(), em.begin(), em.end());
                f.acc.push_back(acc);
            }
            return true;
        };
        Fill full, tail, neg;
        REQUIRE(run_fill(0, full));
        REQUIRE(run_fill(big - ring - 16, tail));
        REQUIRE(run_fill(-5, neg));   // a value below 0 is the full fill
        std::printf("  [tail fill] skipped=%llu mtp_pos=%d tokens=%zu\n", static_cast<unsigned long long>(tail.skipped), tail.mtp_pos, tail.seq.size());
        CHECK(full.skipped == 0);
        CHECK(neg.skipped == 0);
        CHECK(tail.skipped > 0 && tail.skipped <= static_cast<uint64_t>(big - ring - 16));
        CHECK(full.mtp_pos == big - 1);
        CHECK(tail.mtp_pos == full.mtp_pos);
        CHECK(tail.nx == full.nx);
        CHECK(tail.lg == full.lg);
        CHECK(tail.seq == full.seq);
        CHECK(tail.acc == full.acc);
        CHECK(neg.seq == full.seq);
        CHECK(neg.acc == full.acc);
    }

    // ---- sampled rounds two times from the same state: the same tokens ----
    {
        std::vector<int32_t> again;
        REQUIRE(sampled(again));
        CHECK(again == base.sampled);
    }
    return true;
}

// Runner with wide prefill: one call with a chunk of 2,048 tokens against calls of 1,024 tokens (2 chunks) with PLE
// lookahead. Chunks of this size are not bit-stable from run to run (atomicAdd in the routed MoE kernel), so the
// logits are compared with a tolerance: a wrong state or a wrong position gives a relative difference near 1.
// The decoded tokens are compared when the two prefill results have the same bits.
bool Scenario::wide_chunks() {
    REQUIRE(r.prefill_wide() && r.prefill_chunk_cap() == 2048);
    const int n = 2048 + 252;
    std::vector<int32_t> ids(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) ids[static_cast<size_t>(i)] = 2610 + ((i * 131 + (i / 97) * 17) % 3000);
    struct Run { int32_t nx = -1; std::vector<uint16_t> lg; std::vector<int32_t> seq; std::vector<int> acc; };
    auto decode = [&](Run& x) {
        x.seq.assign(1, x.nx);
        for (int round = 0; round < 8; ++round) {
            std::vector<int32_t> em;
            int acc = 0;
            if (!r.decode_mtp_round(x.seq.back(), 4, em, acc, &err)) return false;
            x.seq.insert(x.seq.end(), em.begin(), em.end());
            x.acc.push_back(acc);
        }
        return true;
    };
    Run one, calls;
    set_env_var("QWEN4_PREFILL_CHUNK", nullptr);   // chunks of 2,048 and 252 tokens
    bool ok = prefill(2, ids, one.nx, &one.lg) && decode(one);
    const uint64_t h0 = r.ple_lookahead_hits(), m0 = r.ple_lookahead_misses();
    r.reset_slot(2);
    r.bind_slot(2);
    int32_t t = -1;
    ok = ok && r.forward_tokens(ids.data(), 1024, t, nullptr, false, &err, true, 1024) &&
         r.forward_tokens(ids.data() + 1024, 1024, t, nullptr, false, &err, true, 252) &&
         r.forward_tokens(ids.data() + 2048, 252, calls.nx, &calls.lg, false, &err, true) && decode(calls);
    set_env_var("QWEN4_PREFILL_CHUNK", "128");
    REQUIRE(ok);
    CHECK(r.ple_lookahead_hits() == h0 + 2);
    CHECK(r.ple_lookahead_misses() == m0);
    float rel = 0.0f, margin = 0.0f;
    const float d = logit_diff(one.lg, calls.lg, &rel, &margin);
    CHECK(static_cast<int>(one.lg.size()) == env.info.vocab_size);
    CHECK(d < 2.0f);
    CHECK(rel <= 0.08f);
    if (margin > 2.0f * d) CHECK(calls.nx == one.nx);
    const size_t n_cmp = std::min(one.seq.size(), calls.seq.size());
    CHECK(n_cmp >= 9);
    const bool same_bits = (calls.lg == one.lg);
    if (same_bits) CHECK(same_prefix(one.seq, calls.seq, n_cmp));
    CHECK(r.slot_seq_pos(2) == n + static_cast<int>(calls.seq.size()) - 1);
    std::printf("  [wide chunk] next=%d/%d max|dlogit|=%.4f rel_rms=%.4f same_bits=%d tokens=%zu/%zu accepted counts %s\n",
                one.nx, calls.nx, d, rel, same_bits ? 1 : 0, one.seq.size(), calls.seq.size(),
                one.acc == calls.acc ? "equal" : "different");
    return true;
}

struct Config {
    const char* name;
    qwen4::tiny::EnvList env;
    bool decode_bits;     // the plain decode logits have the bits of the default path
    bool same_drafts;     // the drafts are those of the default path (accepted counts and sampled tokens are equal)
    bool wide_setter;     // set_prefill_wide(true) before init
};

bool run_config(const Env& env, const Config& cfg, Result& out, const Result* base) {
    std::printf("=== config: %s ===\n", cfg.name);
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& kv : cfg.env) set_env_var(kv.first, kv.second.c_str());
    auto runner = std::make_unique<Qwen4CudaRunner>();
    if (cfg.wide_setter) runner->set_prefill_wide(true);
    std::string err;
    bool ok = runner->init(env.dir.string(), 4096, true, 128, &err, 4);
    for (const auto& kv : cfg.env) set_env_var(kv.first, nullptr);
    if (!ok) {
        std::printf("[FAIL] init (%s): %s\n", cfg.name, err.c_str());
        ++g_fail;
        return false;
    }
    Scenario sc(*runner, env);
    for (const auto& kv : cfg.env) {
        if (kv.first == "QWEN4_SUFFIX_DRAFT" && kv.second == "0") sc.suffix_on = false;
    }
    const uint64_t caps0 = ink4060::DecodeCudaGraph::total_captures();
    ok = sc.run(out);
    out.captures -= caps0;
    if (ok && !base) ok = sc.extras(out);
    if (ok && runner->prefill_wide()) ok = sc.wide_chunks();
    size_t vram_free = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free, &vram_total);
    const double vram_mib = (static_cast<double>(g_vram_free0) - static_cast<double>(vram_free)) / 1048576.0;
    if (!ok) std::printf("[FAIL] stopped (%s): %s\n", cfg.name, sc.err.c_str());
    // State that the switch must give.
    const bool wide = runner->prefill_wide();
    CHECK(runner->prefill_chunk_cap() == (wide ? 2048 : 1024));
    if (ok) sc.finish();
    runner->shutdown();
    CHECK(runner->graph_fork() == 0);
    CHECK(runner->max_slots() == 1);
    runner.reset();
    std::printf("  graph_fork=%d fork_regions=%llu ple_early=%d early=%llu late=%llu suffix_copies=%llu invalidations=%llu "
                "captures=%llu wide=%d vram=%.0f MiB (%.1f s)\n", out.graph_fork,
                static_cast<unsigned long long>(out.fork_regions), out.ple_early ? 1 : 0,
                static_cast<unsigned long long>(out.early_tokens), static_cast<unsigned long long>(out.late_tokens),
                static_cast<unsigned long long>(out.suffix_copies), static_cast<unsigned long long>(out.invalidations),
                static_cast<unsigned long long>(out.captures), wide ? 1 : 0, vram_mib,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (!ok || !base) return ok;

    // ---- equality with the default path ----
    CHECK(out.next[0] == base->next[0] && out.next[1] == base->next[1] && out.next[2] == base->next[2]);
    CHECK(out.prefill_logits == base->prefill_logits);
    if (cfg.decode_bits) CHECK(out.decode_logits == base->decode_logits);
    CHECK(out.tokens.size() == base->tokens.size());
    for (const auto& kv : base->tokens) {
        const auto it = out.tokens.find(kv.first);
        const bool same = it != out.tokens.end() && it->second == kv.second;
        if (!same) {
            std::printf("[FAIL] %s: tokens of '%s' differ from the default path\n", cfg.name, kv.first.c_str());
            ++g_fail;
        }
    }
    if (cfg.same_drafts) {
        CHECK(out.accepted == base->accepted);
        CHECK(out.sampled == base->sampled);
    }
    return true;
}

bool make_env(Env& env, const char* tag) {
    namespace fs = std::filesystem;
    env.dir = fs::temp_directory_path() /
        (std::string("qwen4_tiny_") + tag + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::string err;
    if (!qwen4::tiny::write_tiny_model(env.dir, qwen4::tiny::TinyModelOptions{}, &err, &env.info)) {
        std::printf("[FAIL] generator: %s\n", err.c_str());
        return false;
    }
    qwen4::Qwen4Tokenizer tok;
    if (!tok.load(env.dir.string(), &err)) {
        std::printf("[FAIL] tokenizer: %s\n", err.c_str());
        return false;
    }
    const int min_tokens[3] = {150, 180, 280};
    for (int i = 0; i < 3; ++i) {
        env.prompt[i] = make_prompt(tok, 4242u + 977u * static_cast<uint32_t>(i), min_tokens[i]);
        std::printf("[prompt %d] %d tokens\n", i, static_cast<int>(env.prompt[i].size()));
    }
    return true;
}

void remove_env(const Env& env) {
    std::error_code ec;
    std::filesystem::remove_all(env.dir, ec);
    CHECK(!std::filesystem::exists(env.dir));
}

// ---------------------------------------------------------------------------------------------------------------
// Mode 1: reference switches against the default path
// ---------------------------------------------------------------------------------------------------------------
int mode_switches() {
    Env env;
    if (!make_env(env, "switches")) { remove_env(env); return 1; }
    set_env_var("QWEN4_PREFILL_CHUNK", "128");
    size_t vram_total = 0;
    cudaMemGetInfo(&g_vram_free0, &vram_total);

    Result base;
    const Config def{"default", {}, true, true, false};
    bool ok = run_config(env, def, base, nullptr);
    if (ok) {
        CHECK(base.graph_fork == 23);
        CHECK(base.fork_regions > 0);
        CHECK(base.ple_early);
        CHECK(base.early_tokens > 0);
        CHECK(base.late_tokens > 0);
        CHECK(base.suffix_copies == 0);
        CHECK(base.invalidations >= 2);   // slot 0 -> slot 2 -> slot 3 in the plain decode part
        CHECK(base.captures > 0);
        CHECK(base.accepted.at("mtp_w4") > 0);

        const Config cfgs[] = {
            {"QWEN4_GRAPH_FORK=0 (one chain)", {{"QWEN4_GRAPH_FORK", "0"}}, true, true, false},
            {"QWEN4_GRAPH_FORK=5", {{"QWEN4_GRAPH_FORK", "5"}}, true, true, false},
            {"QWEN4_GRAPH_FORK=26 (bits 2 and 16; bit 8 is not used)", {{"QWEN4_GRAPH_FORK", "26"}}, true, true, false},
            {"QWEN4_PLE_EARLY=0", {{"QWEN4_PLE_EARLY", "0"}}, true, true, false},
            {"QWEN4_SLOT_SYNC_LEGACY=1", {{"QWEN4_SLOT_SYNC_LEGACY", "1"}}, true, true, false},
            {"QWEN4_GRAPH_SLOT_LAZY=0", {{"QWEN4_GRAPH_SLOT_LAZY", "0"}}, true, true, false},
            {"QWEN4_PREFILL_WIDE=1", {{"QWEN4_PREFILL_WIDE", "1"}}, true, true, false},
            {"set_prefill_wide(true)", {}, true, true, true},
            {"QWEN4_MTP_CORE_BLOCKS=64", {{"QWEN4_MTP_CORE_BLOCKS", "64"}}, true, false, false},
            {"QWEN4_SUFFIX_DRAFT=0", {{"QWEN4_SUFFIX_DRAFT", "0"}}, true, false, false},
            {"QWEN4_CUDA_GRAPH=0 (no graphs)", {{"QWEN4_CUDA_GRAPH", "0"}}, false, false, false},
        };
        for (const Config& cfg : cfgs) {
            Result res;
            if (!run_config(env, cfg, res, &base)) { ok = false; continue; }
            const std::string name = cfg.name;
            if (name.rfind("QWEN4_GRAPH_FORK=0", 0) == 0) {
                CHECK(res.graph_fork == 0);
                CHECK(res.fork_regions == 0);
            } else if (name.rfind("QWEN4_GRAPH_FORK=5", 0) == 0) {
                CHECK(res.graph_fork == 5);
                CHECK(res.fork_regions > 0 && res.fork_regions < base.fork_regions);
            } else if (name.rfind("QWEN4_GRAPH_FORK=26", 0) == 0) {
                CHECK(res.graph_fork == 18);
                CHECK(res.fork_regions > 0 && res.fork_regions < base.fork_regions);
            } else if (name.rfind("QWEN4_PLE_EARLY=0", 0) == 0) {
                CHECK(!res.ple_early);
                CHECK(res.early_tokens == 0);
                CHECK(res.late_tokens > base.late_tokens);
            } else if (name.rfind("QWEN4_SLOT_SYNC_LEGACY=1", 0) == 0) {
                CHECK(res.suffix_copies > 0);
                CHECK(res.invalidations == base.invalidations);
            } else if (name.rfind("QWEN4_GRAPH_SLOT_LAZY=0", 0) == 0) {
                CHECK(res.invalidations > base.invalidations);
                CHECK(res.captures >= base.captures);
            } else if (name.rfind("QWEN4_CUDA_GRAPH=0", 0) == 0) {
                CHECK(res.captures == 0);
                CHECK(res.fork_regions == 0);
                CHECK(res.early_tokens == 0);
            }
            if (name.rfind("QWEN4_GRAPH_SLOT_LAZY=0", 0) != 0 && name.rfind("QWEN4_CUDA_GRAPH=0", 0) != 0 && cfg.same_drafts) {
                CHECK(res.captures == base.captures);
            }
        }
    }
    set_env_var("QWEN4_PREFILL_CHUNK", nullptr);
    remove_env(env);
    return (ok && g_fail == 0) ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------
// Mode 2: error paths that a test can reach without fault injection
// ---------------------------------------------------------------------------------------------------------------
bool errors_body(const Env& env) {
    const std::string dir = env.dir.string();
    const std::vector<int32_t>& p0 = env.prompt[0];
    auto runner = std::make_unique<Qwen4CudaRunner>();
    Qwen4CudaRunner& r = *runner;
    std::string err;

    // ---- init ----
    CHECK(!r.init((env.dir / "no_such_model").string(), 4096, true, 128, &err, 4));
    CHECK(!err.empty());
    err.clear();
    CHECK(!r.init(dir, 8, true, 128, &err, 1));
    CHECK(err.find("capacity_tokens must be >= 16") != std::string::npos);

    // ---- a KV pool of 64 tokens (4 pages), 2 slots; max_slots above 4 is limited to 4, below 1 to 1 ----
    REQUIRE(r.init(dir, 64, true, 128, &err, 9));
    CHECK(r.max_slots() == 4);
    REQUIRE(r.init(dir, 64, true, 128, &err, 0));
    CHECK(r.max_slots() == 1);
    REQUIRE(r.init(dir, 64, true, 128, &err, 2));
    CHECK(r.max_slots() == 2);
    CHECK(r.kv_pool().num_pages() == 4);
    CHECK(r.kv_pool().free_page_count() == 4);

    // Slot ids out of range and bad arguments.
    CHECK(!r.bind_slot(-1));
    CHECK(!r.bind_slot(2));
    CHECK(r.active_slot() == 0);
    r.reset_slot(7);
    CHECK(r.slot_seq_pos(7) == 0 && r.slot_seq_pos(-1) == 0);
    CHECK(r.slot_mtp_seq_pos(7) == 0 && r.slot_mtp_seq_pos(-1) == 0);
    r.seed_slot_suffix(7, p0.data(), 4);
    r.seed_slot_suffix(0, nullptr, 4);
    r.seed_slot_suffix(0, p0.data(), 0);
    int32_t nx = -1;
    CHECK(!r.forward_tokens(p0.data(), 0, nx, nullptr, false, &err));
    Qwen4CudaRunner::SlotCheckpoint ck;
    err.clear();
    CHECK(!r.export_slot_checkpoint(2, ck, &err));
    CHECK(err.find("invalid slot_id") != std::string::npos);
    err.clear();
    CHECK(!r.restore_slot_checkpoint(-1, ck, &err));
    CHECK(err.find("invalid slot_id") != std::string::npos);
    {
        const int good[2] = {0, 1}, bad[2] = {0, 2};
        const int32_t toks[4] = {5, 6, 7, 8};
        int32_t nxt[4] = {};
        std::vector<int32_t> em[4];
        int acc[4] = {};
        maxout::SamplingParams sps[4]{};
        const uint64_t salts[4] = {16, 32, 48, 64};
        err.clear();
        CHECK(!r.forward_batch_plain_w(good, toks, 0, nxt, nullptr, &err));
        CHECK(err == "forward_batch_plain_w: invalid W");
        CHECK(!r.forward_batch_plain_w(good, toks, 3, nxt, nullptr, &err));   // more than max_slots
        CHECK(!r.forward_batch_plain_w(bad, toks, 2, nxt, nullptr, &err));
        CHECK(err == "forward_batch_plain_w: invalid slot id");
        CHECK(!r.decode_mtp_batch_w_round(good, toks, 3, em, acc, &err));
        CHECK(err == "decode_mtp_batch_w_round: invalid W");
        CHECK(!r.decode_mtp_batch_w_round(bad, toks, 2, em, acc, &err));
        CHECK(err == "decode_mtp_batch_w_round: invalid slot_id");
        CHECK(!r.decode_mtp_batch_w_sampled_round(good, toks, sps, salts, nullptr, 3, em, acc, &err));
        CHECK(err == "decode_mtp_batch_w_sampled_round: invalid args");
        CHECK(!r.decode_mtp_batch_w_sampled_round(good, toks, nullptr, salts, nullptr, 2, em, acc, &err));
        CHECK(!r.decode_mtp_batch_w_sampled_round(good, toks, sps, nullptr, nullptr, 2, em, acc, &err));
        CHECK(!r.decode_mtp_batch_w_sampled_round(bad, toks, sps, salts, nullptr, 2, em, acc, &err));
        CHECK(err == "decode_mtp_batch_w_sampled_round: invalid slot_id");
    }
    r.reset_slot(0);   // the call with one good and one bad slot id gave a page to the good slot
    CHECK(r.kv_pool().free_page_count() == 4);

    // KV pool exhausted: prefill.
    err.clear();
    r.bind_slot(0);
    CHECK(!r.forward_tokens(p0.data(), 100, nx, nullptr, false, &err, true));
    CHECK(err.find("KV pool exhausted") != std::string::npos);
    r.reset_slot(0);
    CHECK(r.kv_pool().free_page_count() == 4);
    // KV pool exhausted: plain decode steps. 40 tokens take 3 pages; the pool ends at 64 tokens.
    REQUIRE(r.forward_tokens(p0.data(), 40, nx, nullptr, false, &err, true));
    CHECK(r.kv_pool().free_page_count() == 1);
    int steps = 0;
    err.clear();
    for (; steps < 40; ++steps) {
        int32_t t = nx;
        if (!r.forward_tokens(&t, 1, nx, nullptr, false, &err)) break;
    }
    CHECK(steps == 24);
    CHECK(err == "KV pool exhausted at 65 tokens");
    CHECK(r.slot_seq_pos(0) == 64);
    CHECK(r.kv_pool().free_page_count() == 0);
    // KV pool exhausted: speculative rounds of one slot and of two slots.
    {
        std::vector<int32_t> em;
        int acc = 0;
        err.clear();
        CHECK(!r.decode_mtp_round(nx, 3, em, acc, &err));
        CHECK(err.find("KV pool exhausted") != std::string::npos);
        err.clear();
        CHECK(!r.decode_mtp_tree_round(nx, em, acc, &err, 9));
        CHECK(err.find("KV pool exhausted") != std::string::npos);
        err.clear();
        CHECK(!r.decode_mtp_adapt_tree_round(nx, em, acc, &err));
        CHECK(err.find("KV pool exhausted") != std::string::npos);
    }
    r.reset_slot(0);
    CHECK(r.kv_pool().free_page_count() == 4);
    {
        // Slot 0: 40 tokens (3 pages). Slot 1: 12 tokens (1 page). 4 plain steps fill the page of slot 1.
        int32_t cur[2] = {-1, -1};
        r.bind_slot(0);
        REQUIRE(r.forward_tokens(p0.data(), 40, cur[0], nullptr, false, &err, true));
        r.bind_slot(1);
        REQUIRE(r.forward_tokens(p0.data(), 12, cur[1], nullptr, false, &err, true));
        CHECK(r.kv_pool().free_page_count() == 0);
        const int sids[2] = {0, 1};
        int n_ok = 0;
        err.clear();
        for (; n_ok < 20; ++n_ok) {
            int32_t nxt[2] = {};
            if (!r.forward_batch_plain_w(sids, cur, 2, nxt, nullptr, &err)) break;
            cur[0] = nxt[0];
            cur[1] = nxt[1];
        }
        CHECK(n_ok == 4);
        CHECK(err == "KV pool exhausted at 17 tokens");
        std::vector<int32_t> em[2];
        int acc[2] = {};
        err.clear();
        CHECK(!r.decode_mtp_batch_w_round(sids, cur, 2, em, acc, &err));
        CHECK(err.find("KV pool exhausted") != std::string::npos);
        maxout::SamplingParams sps[2]{};
        sps[0].temperature = sps[1].temperature = 0.7f;
        const uint64_t salts[2] = {16, 32};
        err.clear();
        CHECK(!r.decode_mtp_batch_w_sampled_round(sids, cur, sps, salts, nullptr, 2, em, acc, &err));
        CHECK(err.find("KV pool exhausted") != std::string::npos);
    }
    // The slots give all pages back, and the runner works again.
    r.reset_slot(0);
    r.reset_slot(1);
    CHECK(r.kv_pool().free_page_count() == 4);
    r.bind_slot(0);
    REQUIRE(r.forward_tokens(p0.data(), 20, nx, nullptr, false, &err, true));
    CHECK(r.slot_seq_pos(0) == 20);

    // ---- SSD checkpoint files that are not there or not valid ----
    {
        const std::string none = (env.dir / "no_such_checkpoint.bin").string();
        std::vector<int32_t> toks;
        uint64_t bytes = 0;
        err.clear();
        CHECK(!Qwen4CudaRunner::peek_ssd_checkpoint_file(none, r.model_fingerprint(), toks, bytes, &err));
        CHECK(!err.empty());
        bool invalid = false;
        CHECK(!r.load_ssd_checkpoint_to_slot(0, none, nullptr, &err, &invalid));
        CHECK(!r.load_ssd_checkpoint_to_slot(5, none, nullptr, &err, &invalid));
    }

    // ---- the PLE reader is closed (the row file is not available): each forward and decode path returns the
    //      error of the reader, and a new init gives the results of before.
    REQUIRE(r.init(dir, 4096, true, 128, &err, 4));
    Scenario sc(r, env);
    std::vector<uint16_t> lg_ref;
    std::vector<int32_t> ref;
    for (int s = 0; s < 4; ++s) {
        REQUIRE(sc.prefill(s, sc.prompt_of(s), sc.next[s], s == 0 ? &lg_ref : nullptr));
        if (s != 1) REQUIRE(r.export_slot_checkpoint(s, sc.ck[s], &err));
    }
    r.bind_slot(0);
    REQUIRE(sc.decode_plain(sc.next[0], ref, nullptr));
    REQUIRE(sc.restore_all());
    r.bind_slot(0);
    r.ple_reader_mut().close();
    CHECK(!r.ple_reader().is_open());
    const std::string closed = "PleNvmeReader is not open";
    {
        const int sids[2] = {2, 3};
        const int32_t cur[2] = {sc.next[2], sc.next[3]};
        int32_t nxt[2] = {};
        std::vector<int32_t> em[2];
        std::vector<int32_t> em1;
        int acc[2] = {};
        int acc1 = 0;
        maxout::SamplingParams sps[2]{};
        sps[0].temperature = sps[1].temperature = 0.7f;
        const uint64_t salts[2] = {16, 32};
        int32_t t = sc.next[0];
        auto is_closed = [&](bool ok, const char* what) {
            const bool good = !ok && err == closed;
            if (!good) { std::printf("[FAIL] closed PLE reader, %s: ok=%d err='%s'\n", what, ok ? 1 : 0, err.c_str()); ++g_fail; }
            err.clear();
        };
        // Multi-slot rounds first (slots 2 and 3 are in the state of their checkpoints).
        is_closed(r.decode_mtp_batch_w_round(sids, cur, 2, em, acc, &err), "multi-slot MTP round");
        is_closed(r.decode_mtp_batch_w_sampled_round(sids, cur, sps, salts, nullptr, 2, em, acc, &err), "sampled round");
        is_closed(r.forward_batch_plain_w(sids, cur, 2, nxt, nullptr, &err), "multi-slot plain round");
        // Single-stream paths on slot 0.
        is_closed(r.decode_mtp_round(t, 3, em1, acc1, &err), "MTP round");
        is_closed(r.decode_mtp_adapt_tree_round(t, em1, acc1, &err), "adapt tree round");
        is_closed(r.decode_mtp_tree_round(t, em1, acc1, &err, 9), "tree round");
        is_closed(r.forward_tokens(&t, 1, nx, nullptr, false, &err), "plain decode step");
        is_closed(r.forward_tokens(&t, 1, nx, nullptr, true, &err), "eager step");
        r.reset_slot(1);
        r.bind_slot(1);
        is_closed(r.forward_tokens(p0.data(), 100, nx, nullptr, false, &err, true), "prefill chunk");
        is_closed(r.forward_tokens(p0.data(), 100, nx, nullptr, false, &err, true, 32), "prefill chunk with lookahead");
    }
    for (int s = 0; s < 4; ++s) r.release_checkpoint(sc.ck[s]);
    r.shutdown();
    REQUIRE(r.init(dir, 4096, true, 128, &err, 4));
    CHECK(r.ple_reader().is_open());
    {
        std::vector<uint16_t> lg;
        std::vector<int32_t> seq;
        int32_t n0 = -1;
        REQUIRE(sc.prefill(0, p0, n0, &lg));
        CHECK(n0 == sc.next[0]);
        CHECK(lg == lg_ref);
        REQUIRE(sc.decode_plain(n0, seq, nullptr));
        CHECK(seq == ref);
    }
    r.shutdown();
    return true;
}

int mode_errors() {
    Env env;
    if (!make_env(env, "errors")) { remove_env(env); return 1; }
    set_env_var("QWEN4_PREFILL_CHUNK", "128");
    const bool ok = errors_body(env);
    set_env_var("QWEN4_PREFILL_CHUNK", nullptr);
    remove_env(env);
    return (ok && g_fail == 0) ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------
// Mode 3: indexer score variants of the chunk prefill. QWEN4_IDX_SCRATCH_OLD and QWEN4_IDX_KERNEL_BY_BATCH are
// read one time for each process, so each variant is a child process that prints a hash of its results. With
// chunks of 256 query rows (whole 64-row tiles) and a context below 8,192 tokens the 3 variants give each row
// to the same score kernel: the bits are the same.
// ---------------------------------------------------------------------------------------------------------------
int mode_idx_child(const char* model_dir) {
    set_env_var("QWEN4_PREFILL_CHUNK", "256");
    auto runner = std::make_unique<Qwen4CudaRunner>();
    std::string err;
    if (!runner->init(model_dir, 4096, true, 128, &err, 1)) {
        std::printf("[FAIL] init: %s\n", err.c_str());
        return 1;
    }
    Qwen4CudaRunner& r = *runner;
    const int budget = r.config().indexer_budget;
    // 2,304 tokens in chunks of 256 (the chunk at 2,048 is the first above the indexer budget), one call of 256
    // tokens more, then 12 tokens (fewer than 16 query rows: scalar score kernel on the default path).
    const int n_a = 2304, n_b = 256, n_c = 12;
    std::vector<int32_t> ids(static_cast<size_t>(n_a + n_b + n_c));
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = 2610 + static_cast<int32_t>((i * 131 + (i / 97) * 17) % 3000);
    uint64_t h = kFnv0;
    int32_t nx = -1;
    std::vector<uint16_t> lg;
    bool ok = n_a > budget;
    ok = ok && r.forward_tokens(ids.data(), n_a, nx, &lg, false, &err, true);
    h = hash_logits(lg, h);
    ok = ok && r.forward_tokens(ids.data() + n_a, n_b, nx, &lg, false, &err, true);
    h = hash_logits(lg, h);
    ok = ok && r.forward_tokens(ids.data() + n_a + n_b, n_c, nx, &lg, false, &err, true);
    h = hash_logits(lg, h);
    std::vector<int32_t> seq(1, nx);
    for (int i = 0; ok && i < 16; ++i) {
        ok = r.forward_tokens(&seq.back(), 1, nx, &lg, false, &err);
        h = hash_logits(lg, h);
        seq.push_back(nx);
    }
    std::vector<int32_t> mseq(1, seq.back());
    for (int round = 0; ok && round < 6; ++round) {
        std::vector<int32_t> em;
        int acc = 0;
        ok = r.decode_mtp_adapt_tree_round(mseq.back(), em, acc, &err);
        mseq.insert(mseq.end(), em.begin(), em.end());
    }
    const int pos = r.seq_pos();
    r.shutdown();
    if (!ok) {
        std::printf("[FAIL] idx child: %s\n", err.c_str());
        return 1;
    }
    std::printf("[idx-hash] pos=%d logits=%016llx tokens=%016llx rounds=%016llx\n", pos, static_cast<unsigned long long>(h),
                static_cast<unsigned long long>(Qwen4CudaRunner::hash_tokens_fnv1a(seq.data(), seq.size())),
                static_cast<unsigned long long>(Qwen4CudaRunner::hash_tokens_fnv1a(mseq.data(), mseq.size())));
    return 0;
}

int mode_idx(const char* self) {
    Env env;
    if (!make_env(env, "idx")) { remove_env(env); return 1; }
    struct Var { const char* name; qwen4::tiny::EnvList env; };
    const Var vars[] = {
        {"default", {}},
        {"default (again)", {}},
        {"QWEN4_IDX_SCRATCH_OLD=1", {{"QWEN4_IDX_SCRATCH_OLD", "1"}}},
        {"QWEN4_IDX_KERNEL_BY_BATCH=1", {{"QWEN4_IDX_KERNEL_BY_BATCH", "1"}}},
    };
    std::string first;
    for (const Var& v : vars) {
        qwen4::tiny::EnvList e = v.env;
        e.emplace_back("QWEN4_PLE_RAM_MIB", "16");
        const qwen4::tiny::ProcResult pr = qwen4::tiny::run_process(self, {"idx-child", env.dir.string()}, e);
        std::printf("---- %s: exit code %d ----\n%s", v.name, pr.exit_code, pr.out.c_str());
        CHECK(pr.started);
        CHECK(pr.exit_code == 0);
        std::smatch m;
        const std::regex re(R"(\[idx-hash\] pos=(\d+) logits=[0-9a-f]{16} tokens=[0-9a-f]{16} rounds=[0-9a-f]{16})");
        const bool found = std::regex_search(pr.out, m, re);
        CHECK(found);
        if (!found) continue;
        CHECK(std::atoi(m[1].str().c_str()) >= 2304 + 256 + 12 + 16 + 6);
        if (first.empty()) first = m[0].str();
        CHECK(m[0].str() == first);   // position, logits bits and tokens of the default path
    }
    CHECK(!first.empty());
    remove_env(env);
    return g_fail == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------
// Mode 4: automatic size of the KV pool (kv_capacity_tokens <= 0). One slot: 300,032 tokens; a runner with wide
// prefill gives 7,680 tokens back. The tiny model has one QSA layer, so this pool has about 183 MiB (the MTP head
// is not loaded here, to keep the process below 0.7 GiB of VRAM). A runner with the automatic pool gives the bits
// of a runner with a pool of 4,096 tokens.
// ---------------------------------------------------------------------------------------------------------------
int mode_auto_kv() {
    Env env;
    if (!make_env(env, "autokv")) { remove_env(env); return 1; }
    set_env_var("QWEN4_PREFILL_CHUNK", "128");
    size_t free0 = 0, total = 0;
    cudaMemGetInfo(&free0, &total);
    struct Auto { bool ok = false; int capacity = 0; int32_t nx = -1; std::vector<uint16_t> lg; std::vector<int32_t> seq; };
    // kv_tokens 0 = automatic size. forward = false: only init and the state checks. Measured: the wide runner with
    // the automatic pool and a forward pass has 705 MiB of VRAM, this test as it is has 665 MiB.
    auto run = [&](const char* tag, int kv_tokens, bool wide, bool forward) {
        Auto a;
        auto runner = std::make_unique<Qwen4CudaRunner>();
        if (wide) runner->set_prefill_wide(true);
        std::string err;
        if (!runner->init(env.dir.string(), kv_tokens, false, 16, &err, 1)) {
            std::printf("[FAIL] init (%s): %s\n", tag, err.c_str());
            ++g_fail;
            return a;
        }
        Qwen4CudaRunner& r = *runner;
        a.capacity = r.kv_pool().capacity_tokens();
        CHECK(!r.weights().mtp().loaded);
        CHECK(r.prefill_wide() == wide);
        CHECK(r.prefill_chunk_cap() == (wide ? 2048 : 1024));
        CHECK(r.kv_pool().free_page_count() == r.kv_pool().num_pages());
        a.ok = true;
        if (forward) {
            const std::vector<int32_t>& p = env.prompt[0];
            a.ok = r.forward_tokens(p.data(), static_cast<int>(p.size()), a.nx, &a.lg, false, &err);
            a.seq.assign(1, a.nx);
            for (int i = 0; a.ok && i < 8; ++i) {
                int32_t nxt = -1;
                a.ok = r.forward_tokens(&a.seq.back(), 1, nxt, nullptr, false, &err);
                a.seq.push_back(nxt);
            }
            // Without the MTP head a speculative round is one plain step.
            std::vector<int32_t> em;
            int acc = -1;
            a.ok = a.ok && r.decode_mtp_round(a.seq.back(), 3, em, acc, &err);
            CHECK(em.size() == 1 && acc == 0);
            if (em.size() == 1) a.seq.push_back(em[0]);
            CHECK(r.slot_seq_pos(0) == static_cast<int>(p.size()) + 9);
        }
        size_t free1 = 0;
        cudaMemGetInfo(&free1, &total);
        std::printf("[auto kv] %s: capacity=%d tokens, kv pool %.1f MiB, free VRAM change %.0f MiB\n", tag, a.capacity,
                    r.kv_pool().total_vram_bytes() / 1048576.0, (static_cast<double>(free0) - static_cast<double>(free1)) / 1048576.0);
        if (!a.ok) { std::printf("[FAIL] auto kv (%s): %s\n", tag, err.c_str()); ++g_fail; }
        r.reset_slot(0);
        CHECK(r.kv_pool().free_page_count() == r.kv_pool().num_pages());
        r.shutdown();
        return a;
    };
    const Auto wide = run("automatic size, wide prefill", 0, true, false);
    const Auto large = run("automatic size", 0, false, true);
    const Auto small = run("4,096 tokens", 4096, false, true);
    CHECK(large.capacity == 300032);
    CHECK(wide.capacity == 300032 - 7680);
    CHECK(small.capacity == 4096);
    CHECK(wide.ok && large.ok && small.ok);
    // The size of the pool changes no result bit.
    CHECK(large.nx == small.nx);
    CHECK(large.lg == small.lg);
    CHECK(large.seq == small.seq && small.seq.size() == 10);
    set_env_var("QWEN4_PREFILL_CHUNK", nullptr);
    remove_env(env);
    return g_fail == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    set_env_var("QWEN4_PLE_RAM_MIB", "16");
    const std::string mode = argc >= 2 ? argv[1] : "switches";
    int rc = 2;
    if (mode == "switches") rc = mode_switches();
    else if (mode == "errors") rc = mode_errors();
    else if (mode == "idx") rc = mode_idx(argv[0]);
    else if (mode == "auto_kv") rc = mode_auto_kv();
    else if (mode == "idx-child" && argc == 3) return mode_idx_child(argv[2]);
    else std::printf("usage: test_tiny_switches [switches|errors|idx|auto_kv]\n");
    if (rc != 0 || g_fail) {
        std::printf("test_tiny_switches %s: FAILED (%d checks)\n", mode.c_str(), g_fail);
        return 1;
    }
    std::printf("test_tiny_switches %s: all checks passed\n", mode.c_str());
    return 0;
}
