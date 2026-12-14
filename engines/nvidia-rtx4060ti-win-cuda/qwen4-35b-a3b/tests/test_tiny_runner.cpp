// GPU smoke test of the runner on the synthetic tiny model (tests/tiny_model.hpp). No production model.
//
// The test writes the tiny model to the temp directory, starts Qwen4CudaRunner on it and compares paths with each
// other: prefill chunk sizes, plain decode, checkpoint restore, MTP rounds, tree rounds and multi-slot rounds.
// The weights are random, so each check is an equality (or a tolerance) between two paths of the engine.
// VRAM: about 0.6 GiB. Run time: some seconds.

#include "engine/qwen4_cuda_runner.hpp"
#include "kernels/exl3_gemv_gemm.cuh"
#include "tiny_model.hpp"
#include "tokenizer/qwen4_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

using qwen4::Qwen4CudaRunner;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("[FAIL] %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define REQUIRE(c) do { if (!(c)) { std::printf("[FAIL] %s:%d %s (stop)\n", __FILE__, __LINE__, #c); return false; } } while (0)

static void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}

static float f16_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            int shift = 0;
            while ((m & 0x400u) == 0) { m <<= 1; ++shift; }
            m &= 0x3ffu;
            f = s | (static_cast<uint32_t>(127 - 14 - shift) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

struct LogitStats {
    bool finite = true;
    double mean = 0.0, sd = 0.0;
    float top1 = 0.0f, top2 = 0.0f;
    int argmax = -1;
};

static LogitStats logit_stats(const std::vector<uint16_t>& l) {
    LogitStats s;
    double sum = 0.0, sq = 0.0;
    float b1 = -1e30f, b2 = -1e30f;
    for (size_t i = 0; i < l.size(); ++i) {
        const float v = f16_to_f32(l[i]);
        if (!std::isfinite(v)) s.finite = false;
        sum += v;
        sq += static_cast<double>(v) * v;
        if (v > b1) { b2 = b1; b1 = v; s.argmax = static_cast<int>(i); }
        else if (v > b2) { b2 = v; }
    }
    const double n = static_cast<double>(std::max<size_t>(1, l.size()));
    s.mean = sum / n;
    s.sd = std::sqrt(std::max(0.0, sq / n - s.mean * s.mean));
    s.top1 = b1;
    s.top2 = b2;
    return s;
}

// Largest absolute difference; *rel_rms = RMS of the difference / RMS of `a`.
static float max_abs_diff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, float* rel_rms) {
    *rel_rms = 1e30f;
    if (a.size() != b.size() || a.empty()) return 1e30f;
    float d = 0.0f;
    double sq_d = 0.0, sq_a = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float x = f16_to_f32(a[i]);
        const float e = x - f16_to_f32(b[i]);
        d = std::max(d, std::fabs(e));
        sq_d += static_cast<double>(e) * e;
        sq_a += static_cast<double>(x) * x;
    }
    *rel_rms = static_cast<float>(std::sqrt(sq_d / std::max(sq_a, 1e-30)));
    return d;
}

static void print_seq(const char* tag, const std::vector<int32_t>& s) {
    std::printf("%s:", tag);
    for (int32_t t : s) std::printf(" %d", t);
    std::printf("\n");
}

static bool same_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b, size_t n) {
    if (a.size() < n || b.size() < n) return false;
    return std::equal(a.begin(), a.begin() + static_cast<ptrdiff_t>(n), b.begin());
}

struct Test {
    Qwen4CudaRunner runner;
    qwen4::tiny::TinyModelInfo info;
    std::string err;
    std::vector<int32_t> prompt[3];
    static constexpr int kGen = 40;

    // Two prefill paths of the same computation. They use different kernels (FP16 sums in another order), so the
    // logits are not the same bits: the difference must be small against the logits (a wrong state or a wrong
    // position gives a relative difference near 1), and the next token is the same when the top-2 margin of the
    // reference is larger than the difference.
    void check_close(const char* tag, const std::vector<uint16_t>& ref, int32_t ref_next,
                     const std::vector<uint16_t>& got, int32_t got_next) {
        float rel = 0.0f;
        const float d = max_abs_diff(ref, got, &rel);
        const LogitStats st = logit_stats(ref);
        std::printf("[cmp] %-30s max|dlogit|=%.4f rel_rms=%.4f margin=%.4f next=%d/%d\n", tag, d, rel,
                    st.top1 - st.top2, ref_next, got_next);
        CHECK(rel <= 0.08f);
        if (st.top1 - st.top2 > 2.0f * d) CHECK(ref_next == got_next);
    }

    bool prefill(int slot, const std::vector<int32_t>& ids, int32_t& next, std::vector<uint16_t>* logits) {
        runner.reset_slot(slot);
        runner.bind_slot(slot);
        return runner.forward_tokens(ids.data(), static_cast<int>(ids.size()), next, logits, false, &err, true);
    }

    bool restore(int slot, const Qwen4CudaRunner::SlotCheckpoint& ck, const std::vector<int32_t>& ids) {
        if (!runner.restore_slot_checkpoint(slot, ck, &err)) return false;
        runner.seed_slot_suffix(slot, ids.data(), static_cast<int>(ids.size()));
        return true;
    }

    // Greedy decode with single-token steps. The result has `first` and kGen more tokens.
    bool decode_plain(int32_t first, std::vector<int32_t>& seq, bool check_logits) {
        seq.assign(1, first);
        for (int i = 0; i < kGen; ++i) {
            int32_t nxt = -1;
            std::vector<uint16_t> lg;
            REQUIRE(runner.forward_tokens(&seq.back(), 1, nxt, check_logits ? &lg : nullptr, false, &err));
            if (check_logits) {
                const LogitStats st = logit_stats(lg);
                CHECK(st.finite);
                CHECK(st.argmax == nxt);
            }
            seq.push_back(nxt);
        }
        return true;
    }

    template <typename Round>
    bool decode_rounds(const char* tag, int32_t first, std::vector<int32_t>& seq, Round&& round) {
        seq.assign(1, first);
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
        std::printf("[dec] %-22s rounds=%d tokens=%d accepted_drafts=%d\n", tag, rounds,
                    static_cast<int>(seq.size()) - 1, accepted);
        // The tiny model gives both results: drafts that the verify pass takes and drafts that it refuses.
        CHECK(accepted > 0);
        CHECK(rounds > (kGen + 7) / 8);
        return true;
    }

    bool run(const std::filesystem::path& dir);
};

bool Test::run(const std::filesystem::path& dir) {
    // ---- tokenizer and config on the generated files ----
    qwen4::Qwen4Tokenizer tok;
    REQUIRE(tok.load(dir.string(), &err));
    CHECK(tok.vocab_size() == info.vocab_size);
    CHECK(tok.eos_id() == info.eos_id);
    CHECK(tok.im_start_id() == info.im_start_id);
    CHECK(tok.im_end_id() == info.im_end_id);
    {
        const std::string text = "the quick brown fox jumps over the lazy dog, 42 times!\nNext line.";
        const std::vector<int32_t> ids = tok.encode(text);
        CHECK(!ids.empty() && ids.size() < text.size());   // some tokens have more than one byte
        CHECK(tok.decode(ids) == text);
        const std::vector<int32_t> chat = tok.encode_chat_prompt("system text", "user text", false);
        CHECK(chat.size() > 4 && chat[0] == info.im_start_id);
        CHECK(std::count(chat.begin(), chat.end(), info.im_end_id) == 2);
        CHECK(std::count(chat.begin(), chat.end(), info.think_open_id) == 1);
    }
    qwen4::Qwen4Config cfg;
    REQUIRE(qwen4::load_qwen4_config(dir.string(), cfg, &err));
    CHECK(cfg.num_hidden_layers == info.num_layers);
    CHECK(cfg.num_full_layers() == info.num_full_layers);
    CHECK(cfg.vocab_size == info.vocab_size);
    CHECK(cfg.eos_token_id == info.eos_id);
    CHECK(cfg.im_end_token_id == info.im_end_id);
    CHECK(cfg.has_mtp);

    // ---- prompts: text of pseudo-random lower-case words ----
    for (int p = 0; p < 3; ++p) {
        std::string text;
        uint32_t x = 12345u + 977u * static_cast<uint32_t>(p);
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
            if (static_cast<int>(tok.encode(text).size()) >= 300 + 40 * p) break;
        }
        prompt[p] = tok.encode_chat_prompt("", text, false);
        std::printf("[prompt %d] %d tokens\n", p, static_cast<int>(prompt[p].size()));
    }
    const std::vector<int32_t>& P = prompt[0];
    const int N = static_cast<int>(P.size());

    // ---- init ----
    const auto t_init = std::chrono::steady_clock::now();
    REQUIRE(runner.init(dir.string(), 4096, true, 128, &err, 4));
    std::printf("[init] %.2f s, weights %.1f MiB, kv %.1f MiB, kv tokens %d, mtp ring %d, graph_fork=%d\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init).count(),
                runner.weights().slab_bytes() / 1048576.0, runner.kv_pool().total_vram_bytes() / 1048576.0,
                runner.kv_pool().capacity_tokens(), runner.mtp_ring_tokens(), runner.graph_fork());
    CHECK(runner.max_slots() == 4);
    CHECK(runner.weights().mtp().loaded);
    CHECK(runner.config().num_hidden_layers == info.num_layers);
    CHECK(runner.ple_reader().total_rows() == info.ple_total_rows);
    CHECK(runner.model_fingerprint() != 0);
    const int pages_total = runner.kv_pool().num_pages();
    CHECK(runner.kv_pool().free_page_count() == pages_total);

    const bool ref_kernels = qwen4::exl3_force_reference();
    // ---- prefill: 3 chunks of 128 (slot 0), one chunk (slot 1), 8-token steps (slot 2), 2 calls + lookahead (slot 3)
    int32_t next0 = -1, next1 = -1, next2 = -1, next3 = -1;
    std::vector<uint16_t> lg0, lg1, lg2, lg3;
    // All prefill calls of this test use chunks of 128 tokens, but the one-chunk call of slot 1.
    set_env("QWEN4_PREFILL_CHUNK", "128");
    REQUIRE(prefill(0, P, next0, &lg0));
    CHECK(runner.slot_seq_pos(0) == N);
    std::printf("[prefill] seq_pos=%d mtp_seq_pos=%d\n", runner.slot_seq_pos(0), runner.slot_mtp_seq_pos(0));
    {
        const LogitStats st = logit_stats(lg0);
        std::printf("[prefill] next=%d logits mean=%.3f sd=%.3f top1=%.3f top2=%.3f\n", next0, st.mean, st.sd, st.top1, st.top2);
        CHECK(static_cast<int>(lg0.size()) == info.vocab_size);
        CHECK(st.finite);
        CHECK(st.sd > 0.05);
        CHECK(st.argmax == next0);
    }
    set_env("QWEN4_PREFILL_CHUNK", nullptr);
    REQUIRE(prefill(1, P, next1, &lg1));
    set_env("QWEN4_PREFILL_CHUNK", "128");
    check_close("chunk 128 vs one chunk", lg0, next0, lg1, next1);

    runner.reset_slot(2);
    runner.bind_slot(2);
    for (int off = 0; off < N; off += 8) {
        const int n = std::min(8, N - off);
        REQUIRE(runner.forward_tokens(P.data() + off, n, next2, (off + n == N) ? &lg2 : nullptr, false, &err, true));
    }
    CHECK(runner.slot_seq_pos(2) == N);
    check_close("chunk 128 vs steps of 8", lg0, next0, lg2, next2);

    runner.reset_slot(3);
    runner.bind_slot(3);
    {
        const int n_a = 200;
        const uint64_t hits0 = runner.ple_lookahead_hits();
        REQUIRE(runner.forward_tokens(P.data(), n_a, next3, nullptr, false, &err, true, N - n_a));
        REQUIRE(runner.forward_tokens(P.data() + n_a, N - n_a, next3, &lg3, false, &err, true));
        // The reference kernels (QWEN4_CUDA_REF=1) do not use the chunk prefill path, so there is no lookahead.
        if (!ref_kernels) CHECK(runner.ple_lookahead_hits() == hits0 + 1);
        check_close("chunk 128 vs 2 calls+lookahead", lg0, next0, lg3, next3);
    }

    // ---- plain decode, then the same decode after a checkpoint restore ----
    Qwen4CudaRunner::SlotCheckpoint ck0;
    REQUIRE(runner.export_slot_checkpoint(0, ck0, &err));
    CHECK(ck0.seq_pos == N);
    CHECK(static_cast<int>(ck0.pages.size()) == (N + 15) / 16);
    CHECK(ck0.host_bytes() > 0);
    runner.bind_slot(0);
    std::vector<int32_t> seq_plain;
    REQUIRE(decode_plain(next0, seq_plain, true));
    print_seq("[plain]", seq_plain);
    {
        std::set<int32_t> distinct(seq_plain.begin(), seq_plain.end());
        std::printf("[plain] distinct tokens: %d of %d\n", static_cast<int>(distinct.size()), static_cast<int>(seq_plain.size()));
        CHECK(distinct.size() >= 3);
        for (int32_t t : seq_plain) CHECK(t >= 0 && t < info.vocab_size);
    }
    CHECK(runner.slot_seq_pos(0) == N + kGen);

    std::vector<int32_t> seq;
    REQUIRE(restore(0, ck0, P));
    runner.bind_slot(0);
    CHECK(runner.slot_seq_pos(0) == N);
    REQUIRE(decode_plain(next0, seq, false));
    CHECK(seq == seq_plain);

    // ---- single-stream speculative rounds: the tokens are those of plain decode ----
    for (int k : {3, 1, 7}) {
        REQUIRE(restore(0, ck0, P));
        runner.bind_slot(0);
        char tag[32];
        std::snprintf(tag, sizeof(tag), "mtp K=%d", k);
        REQUIRE(decode_rounds(tag, next0, seq, [&](int32_t cur, std::vector<int32_t>& em, int& acc) {
            return runner.decode_mtp_round(cur, k, em, acc, &err);
        }));
        CHECK(same_prefix(seq, seq_plain, seq_plain.size()));
        if (!same_prefix(seq, seq_plain, seq_plain.size())) print_seq(tag, seq);
    }
    for (int tree_t : {13, 9}) {
        REQUIRE(restore(0, ck0, P));
        runner.bind_slot(0);
        char tag[32];
        std::snprintf(tag, sizeof(tag), "tree T=%d", tree_t);
        REQUIRE(decode_rounds(tag, next0, seq, [&](int32_t cur, std::vector<int32_t>& em, int& acc) {
            return runner.decode_mtp_tree_round(cur, em, acc, &err, tree_t);
        }));
        CHECK(same_prefix(seq, seq_plain, seq_plain.size()));
        if (!same_prefix(seq, seq_plain, seq_plain.size())) print_seq(tag, seq);
    }
    {
        REQUIRE(restore(0, ck0, P));
        runner.bind_slot(0);
        REQUIRE(decode_rounds("adapt tree", next0, seq, [&](int32_t cur, std::vector<int32_t>& em, int& acc) {
            return runner.decode_mtp_adapt_tree_round(cur, em, acc, &err);
        }));
        CHECK(same_prefix(seq, seq_plain, seq_plain.size()));
        if (!same_prefix(seq, seq_plain, seq_plain.size())) print_seq("adapt tree", seq);
    }

    // ---- multi-slot rounds. Slots 0 and 1: the same state (checkpoint of slot 0). Slots 2 and 3: other prompts.
    int32_t nextp[4] = {next0, next0, -1, -1};
    Qwen4CudaRunner::SlotCheckpoint ck2, ck3;
    REQUIRE(prefill(2, prompt[1], nextp[2], nullptr));
    REQUIRE(prefill(3, prompt[2], nextp[3], nullptr));
    REQUIRE(runner.export_slot_checkpoint(2, ck2, &err));
    REQUIRE(runner.export_slot_checkpoint(3, ck3, &err));
    auto restore_all = [&]() {
        return restore(0, ck0, P) && restore(1, ck0, P) && restore(2, ck2, prompt[1]) && restore(3, ck3, prompt[2]);
    };
    const int sids[4] = {0, 1, 2, 3};

    // Reference of slots 2 and 3: single-stream plain decode.
    std::vector<int32_t> ref[4];
    ref[0] = seq_plain;
    ref[1] = seq_plain;
    for (int s = 2; s < 4; ++s) {
        runner.bind_slot(s);
        REQUIRE(decode_plain(nextp[s], ref[s], false));
    }

    for (int W : {4, 2, 3, 1}) {
        REQUIRE(restore_all());
        std::vector<int32_t> out[4];
        int32_t cur[4];
        for (int w = 0; w < W; ++w) { cur[w] = nextp[w]; out[w].assign(1, cur[w]); }
        for (int i = 0; i < kGen; ++i) {
            int32_t nxt[4] = {};
            std::vector<uint16_t> lgs[4];
            REQUIRE(runner.forward_batch_plain_w(sids, cur, W, nxt, (i == 0) ? lgs : nullptr, &err));
            for (int w = 0; w < W; ++w) {
                if (i == 0) {
                    const LogitStats st = logit_stats(lgs[w]);
                    CHECK(st.finite);
                    CHECK(st.argmax == nxt[w]);
                }
                cur[w] = nxt[w];
                out[w].push_back(nxt[w]);
            }
        }
        for (int w = 0; w < W; ++w) {
            CHECK(runner.slot_seq_pos(w) == static_cast<int>(prompt[w < 2 ? 0 : w - 1].size()) + kGen);
            const bool same = (out[w] == ref[w]);
            std::printf("[plain W=%d] slot %d %s\n", W, w, same ? "= single-stream" : "DIFFERENT");
            // The reference kernels give no bit-equal rows for different batch sizes: no token equality there.
            if (!ref_kernels) CHECK(same);
            if (!same) print_seq("  got", out[w]);
        }
        if (W >= 2) CHECK(out[0] == out[1]);
    }

    for (int W : {4, 2, 3, 1}) {
        REQUIRE(restore_all());
        std::vector<int32_t> out[4];
        int32_t cur[4];
        int accepted = 0, rounds = 0;
        for (int w = 0; w < W; ++w) { cur[w] = nextp[w]; out[w].assign(1, cur[w]); }
        while (true) {
            bool done = true;
            for (int w = 0; w < W; ++w) done = done && static_cast<int>(out[w].size()) >= kGen + 1;
            if (done) break;
            std::vector<int32_t> em[4];
            int acc[4] = {};
            REQUIRE(runner.decode_mtp_batch_w_round(sids, cur, W, em, acc, &err));
            for (int w = 0; w < W; ++w) {
                REQUIRE(!em[w].empty());
                CHECK(static_cast<int>(em[w].size()) == acc[w] + 1);
                out[w].insert(out[w].end(), em[w].begin(), em[w].end());
                cur[w] = out[w].back();
                accepted += acc[w];
            }
            ++rounds;
        }
        std::printf("[mtp W=%d] rounds=%d accepted_drafts=%d\n", W, rounds, accepted);
        CHECK(accepted > 0);
        CHECK(rounds > (kGen + 5) / 6);
        for (int w = 0; w < W; ++w) {
            const bool same = same_prefix(out[w], ref[w], ref[w].size());
            if (!ref_kernels) CHECK(same);
            if (!same) print_seq("  got", out[w]);
        }
        // Slots 0 and 1 have the same state and the same tokens: the same result in each round.
        if (W >= 2) CHECK(out[0] == out[1]);
    }
    std::printf("[stats] ple early: rounds=%llu early=%llu late=%llu; fork regions=%llu faults=%llu; captures=%llu\n",
                static_cast<unsigned long long>(runner.ple_early_stats().rounds),
                static_cast<unsigned long long>(runner.ple_early_stats().early_tokens),
                static_cast<unsigned long long>(runner.ple_early_stats().late_tokens),
                static_cast<unsigned long long>(runner.fork_regions()),
                static_cast<unsigned long long>(runner.fork_faults()),
                static_cast<unsigned long long>(ink4060::DecodeCudaGraph::total_captures()));
    CHECK(runner.fork_faults() == 0);
    // The early PLE read and the graph branches exist only in captured graphs (not with QWEN4_CUDA_GRAPH=0 or
    // QWEN4_CUDA_REF=1).
    const bool graphs = ink4060::DecodeCudaGraph::total_captures() > 0 && !ref_kernels;
    if (graphs && runner.ple_early_read()) CHECK(runner.ple_early_stats().early_tokens > 0);
    if (graphs && runner.graph_fork() != 0) CHECK(runner.fork_regions() > 0);
    // One line for a comparison between runs with different reference switches (environment variables).
    {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&h](const void* p, size_t n) {
            const auto* b = static_cast<const uint8_t*>(p);
            for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
        };
        for (int s = 0; s < 4; ++s) mix(ref[s].data(), ref[s].size() * sizeof(int32_t));
        const uint64_t h_tok = h;
        mix(lg0.data(), lg0.size() * sizeof(uint16_t));
        std::printf("[hash] tokens=%016llx tokens+prefill_logits=%016llx\n",
                    static_cast<unsigned long long>(h_tok), static_cast<unsigned long long>(h));
    }

    // ---- page accounting: all pages are free after the slots and the checkpoints are released ----
    runner.release_checkpoint(ck0);
    runner.release_checkpoint(ck2);
    runner.release_checkpoint(ck3);
    for (int s = 0; s < 4; ++s) runner.reset_slot(s);
    CHECK(runner.kv_pool().free_page_count() == pages_total);
    runner.shutdown();
    return true;
}

// test_tiny_runner                      the test (model in the temp directory, removed at the end)
// test_tiny_runner --write-model <dir>  only writes the tiny model with the default options to <dir> (no GPU use);
//                                       for manual runs of the bench and the server on the tiny model
int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    if (argc == 3 && std::string(argv[1]) == "--write-model") {
        qwen4::tiny::TinyModelInfo wi;
        std::string werr;
        if (!qwen4::tiny::write_tiny_model(argv[2], qwen4::tiny::TinyModelOptions{}, &werr, &wi)) {
            std::printf("[FAIL] %s\n", werr.c_str());
            return 1;
        }
        std::printf("tiny model: %s, %.1f MiB, vocab %d, eos %d, im_end %d\n", argv[2], wi.total_bytes / 1048576.0,
                    wi.vocab_size, wi.eos_id, wi.im_end_id);
        return 0;
    }
    const fs::path dir = fs::temp_directory_path() /
        ("qwen4_tiny_runner_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    set_env("QWEN4_PLE_RAM_MIB", "16");

    Test* t = new Test();
    qwen4::tiny::TinyModelOptions opt;
    const auto t0 = std::chrono::steady_clock::now();
    const bool gen_ok = qwen4::tiny::write_tiny_model(dir, opt, &t->err, &t->info);
    std::printf("[gen] ok=%d %.2f s, %.1f MiB (model %.1f, mtp %.1f, ngram %.1f)\n", gen_ok ? 1 : 0,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                t->info.total_bytes / 1048576.0, t->info.model_file_bytes / 1048576.0,
                t->info.mtp_file_bytes / 1048576.0, t->info.ngram_file_bytes / 1048576.0);
    bool ok = gen_ok;
    if (!gen_ok) std::printf("[FAIL] generator: %s\n", t->err.c_str());
    if (ok) {
        // Options that break a rule of the product code are refused.
        qwen4::tiny::TinyModelOptions bad = opt;
        std::string e;
        bad.layer_pattern = "FLLL";
        CHECK(!qwen4::tiny::write_tiny_model(dir / "bad", bad, &e));
        bad = opt;
        bad.vocab_size = 16100;
        CHECK(!qwen4::tiny::write_tiny_model(dir / "bad", bad, &e));
        bad = opt;
        bad.num_experts = 8;
        CHECK(!qwen4::tiny::write_tiny_model(dir / "bad", bad, &e));
        CHECK(!fs::exists(dir / "bad"));

        const auto t1 = std::chrono::steady_clock::now();
        ok = t->run(dir);
        if (!ok) std::printf("[FAIL] stopped: %s\n", t->err.c_str());
        std::printf("[run] %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
    }
    delete t;   // closes the PLE file before the directory is removed
    std::error_code ec;
    fs::remove_all(dir, ec);
    CHECK(!fs::exists(dir));
    if (!ok || g_fail) {
        std::printf("test_tiny_runner: FAILED (%d checks)\n", g_fail);
        return 1;
    }
    std::printf("test_tiny_runner: all checks passed\n");
    return 0;
}
