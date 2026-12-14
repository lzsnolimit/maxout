// GPU test of the self pair prefill (INK4060_PF_SELF) in the scheduler loop (ContinuousScheduler::worker_loop) on
// the miniature model (tests/mini_model.hpp). No sockets: the test makes the scheduler, puts requests in its queue
// and reads the events of each request. Also the failure paths of the self pair in the runner.
//   equal output   INK4060_PF_SELF=1 and =2 give the same tokens as =0 and as plain greedy decode; self pair
//                  steps > 0 only with the switch on; a system prefix checkpoint at the end of the second chunk
//   drafter        the same with the DSpark drafter (drafter blocks of the two chunks)
//   failure        a pair that goes past RunnerConfig::max_seq_len: the runner runs the two chunks one at a time,
//                  chunk B does not run after a failed chunk A, the request ends with the error of a single chunk
//   evict          a self pair that needs idle prefix-cache blocks moved from VRAM to RAM first
//   resume         a decoding stream that the pool pauses and that prefills its tokens again with self pairs
//   runner         prefill_with_taps with self pairs and a failed tap callback; prefill_pair_with_taps that cannot
//                  pair a self pair and has a failed chunk A
#include "cache/cuda_backend.hpp"
#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "core/config.hpp"
#include "engine/dspark.hpp"
#include "engine/model_runner.hpp"
#include "format/ik4060_loader.hpp"
#include "server/http_server.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace ink4060;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#include "mini_model.hpp"

namespace {

constexpr int kChunk = 64;

void set_env(const char* key, const char* value) {
#if defined(_WIN32)
    _putenv_s(key, value ? value : "");
#else
    if (value) setenv(key, value, 1);
    else unsetenv(key);
#endif
}

struct Rig {
    std::string path;
    std::shared_ptr<CudaMemoryBackend> be;
    InklingConfig cfg;
    BpeTokenizer tok;
};

// Model weights, KV pool, prefix cache, runner and (optional) drafter of one scheduler.
struct Stack {
    Ik4060ModelWeights weights;
    std::unique_ptr<DynamicKvPool> pool;
    std::unique_ptr<PrefixCache> pcache;
    ModelRunner runner;
    Ik4060ModelWeights dweights;
    std::unique_ptr<DSparkDrafter> drafter;
};

int make_stack(const Rig& rig, Stack& s, size_t pool_blocks, int max_seq_len, bool with_drafter) {
    std::string err;
    CHECK(s.weights.load(rig.path, rig.be, false, &err));
    const KvLayout layout = KvLayout::from_config(rig.cfg, true, true);
    s.pool = std::make_unique<DynamicKvPool>(layout, pool_blocks * layout.global_block_bytes(), 4, rig.be);
    s.pcache = std::make_unique<PrefixCache>(*s.pool, 64ULL * 1024 * 1024);
    RunnerConfig rc{};
    rc.max_prefill_chunk = kChunk;
    rc.max_seq_len = max_seq_len;
    rc.use_cuda_graph = false;
    rc.use_l2_pinning = true;
    rc.enable_dspark = true;          // tap buffer (drafter ingest and the tap callbacks of the runner tests)
    rc.moe_prefill_batch = true;      // pair prefill scratch
    rc.prefill_pair2 = 0;
    rc.prefill_self_pair = 0;         // the scheduler makes the self pairs, not the runner
    if (!s.runner.init(s.weights, *s.pool, rig.be, rc, &err)) {
        std::fprintf(stderr, "runner.init failed: %s\n", err.c_str());
        return 1;
    }
    CHECK(s.runner.moe_prefill_batch_ready() && !s.runner.prefill_self_pair_calls());
    if (with_drafter) {
        CHECK(s.dweights.load(rig.path, rig.be, true, &err));
        s.drafter = std::make_unique<DSparkDrafter>();
        if (!s.drafter->init(s.dweights, rig.be, 2048, kChunk, 4, &err)) {
            std::fprintf(stderr, "DSparkDrafter::init failed: %s\n", err.c_str());
            return 1;
        }
        CHECK(s.drafter->is_ready());
    }
    return 0;
}

struct ReqSpec {
    std::vector<int32_t> prompt;
    int max_tokens = 8;
    int system_prefix_aligned = 0;
    bool use_dspark = false;
};

struct ReqOut {
    bool done = false;
    std::string text;
    std::string finish_reason;
    std::string error;
    int completion_tokens = 0;
    uint64_t id = 0;
};

struct RunOut {
    std::vector<ReqOut> req;
    SchedProfileStats sched{};
    uint64_t runner_self_pairs = 0;   // ModelRunner::prefill_self_pairs() during the run
};

// One scheduler with INK4060_PF_SELF=pf_self (INK4060_MOE_PF_BATCH=1). All requests are in the queue before the
// scheduler thread starts, so the first admission pass takes them in this order.
int run_sched(const Rig& rig, Stack& s, const char* pf_self, const std::vector<ReqSpec>& specs, RunOut& out,
              const char* trace_path = nullptr) {
    set_env("INK4060_MOE_PF_BATCH", "1");
    set_env("INK4060_PF_SELF", pf_self);
    set_env("INK4060_ADMIT_WARMUP", "0");
    set_env("INK4060_SCHED_TRACE", trace_path);
    ServerConfig scfg{};
    scfg.prefill_chunk_tokens = kChunk;
    scfg.max_active_requests = 4;
    scfg.default_use_dspark = s.drafter != nullptr;
    out = RunOut{};
    out.req.resize(specs.size());
    std::mutex mu;
    std::condition_variable cv;
    const uint64_t self0 = ModelRunner::prefill_self_pairs();
    {
        ContinuousScheduler sched(s.runner, s.drafter.get(), *s.pool, *s.pcache, rig.tok, rig.cfg, scfg);
        for (size_t k = 0; k < specs.size(); ++k) {
            auto req = std::make_shared<InferenceRequest>();
            req->prompt_ids = specs[k].prompt;
            req->cache_key_ids = specs[k].prompt;
            req->max_tokens = specs[k].max_tokens;
            req->system_prefix_aligned = specs[k].system_prefix_aligned;
            req->use_dspark = specs[k].use_dspark;
            req->stream = true;
            ReqOut* o = &out.req[k];
            req->on_event = [&mu, &cv, o](const std::string& delta, bool finished, const std::string& reason,
                                          const RequestTimings& t, const std::string& error) -> bool {
                std::lock_guard<std::mutex> lk(mu);
                o->text += delta;
                if (finished) {
                    o->done = true;
                    o->finish_reason = reason;
                    o->error = error;
                    o->completion_tokens = t.completion_tokens;
                    cv.notify_all();
                }
                return true;
            };
            out.req[k].id = sched.enqueue(req);
        }
        sched.start();
        {
            std::unique_lock<std::mutex> lk(mu);
            const bool all = cv.wait_for(lk, std::chrono::seconds(600), [&]() {
                for (const auto& o : out.req) {
                    if (!o.done) return false;
                }
                return true;
            });
            if (!all) {
                std::fprintf(stderr, "FAIL: requests not finished after 600 s\n");
                return 1;
            }
        }
        // The loop publishes its host times at the start of an iteration; an idle loop runs one every 50 ms.
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        out.sched = sched.metrics().sched;
        sched.stop();
    }
    out.runner_self_pairs = ModelRunner::prefill_self_pairs() - self0;
    set_env("INK4060_SCHED_TRACE", nullptr);
    return 0;
}

// The token ids of a text of the test tokenizer ("t<id>." for each token).
std::vector<int32_t> ids_of(const std::string& text) {
    std::vector<int32_t> ids;
    size_t p = 0;
    while (p < text.size()) {
        if (text[p] != 't') return {-1};
        const size_t dot = text.find('.', p);
        if (dot == std::string::npos) return {-1};
        ids.push_back(static_cast<int32_t>(std::atoi(text.substr(p + 1, dot - p - 1).c_str())));
        p = dot + 1;
    }
    return ids;
}

// Plain greedy decode on the runner of the stack: the first token from the prefill and n - 1 decode steps.
int plain_ref(Stack& s, const std::vector<int32_t>& prompt, int n, std::vector<int32_t>& out) {
    std::string err;
    const SamplingParams greedy{};
    SequenceKvState seq{};
    seq.local_slot_id = s.pool->acquire_local_slot();
    CHECK(seq.local_slot_id >= 0);
    int32_t next = -1;
    CHECK(s.runner.prefill(seq, prompt.data(), static_cast<int>(prompt.size()), true, &next, nullptr, &err));
    out.assign(1, next);
    while (static_cast<int>(out.size()) < n) {
        CHECK(s.runner.decode_step(seq, out.back(), greedy, &next, nullptr, &err));
        out.push_back(next);
    }
    seq.release_all(*s.pool);
    return 0;
}

std::vector<int32_t> make_prompt(uint64_t seed, int n) {
    Rng rng;
    rng.s = seed;
    std::vector<int32_t> p;
    for (int i = 0; i < n; ++i) p.push_back(static_cast<int32_t>(rng.next() % 500));
    return p;
}

// The expected output of a request that ends by its length: the first max_tokens tokens of greedy decode, or the
// tokens before the EOS token.
std::vector<int32_t> expected_ids(const std::vector<int32_t>& ref, int max_tokens, int32_t eos) {
    std::vector<int32_t> e;
    for (int i = 0; i < max_tokens && i < static_cast<int>(ref.size()); ++i) {
        if (ref[static_cast<size_t>(i)] == eos) break;
        e.push_back(ref[static_cast<size_t>(i)]);
    }
    return e;
}

// equal output + drafter. Prompt of 330 tokens with a system prefix of 128 tokens, chunks of 64:
// [0,64)+[64,128) is a self pair (the second chunk ends at the system prefix: its checkpoint), [128,192)+[192,256) is
// a self pair, [256,320) ends at the last full block (checkpoint: it cannot be the first chunk of a pair) and runs
// alone, [320,330) is the final chunk.
int test_equal_output(const Rig& rig, bool with_drafter) {
    const char* label = with_drafter ? "drafter" : "plain";
    const std::vector<int32_t> prompt = make_prompt(0xA11CEULL, 330);
    constexpr int kMax = 12;
    std::vector<int32_t> ref;
    RunOut r[3];
    const char* modes[3] = {"0", "1", "2"};
    for (int m = 0; m < 3; ++m) {
        Stack s;
        if (make_stack(rig, s, 256, 1024, with_drafter) != 0) return 1;
        if (m == 0 && plain_ref(s, prompt, kMax, ref) != 0) return 1;
        ReqSpec spec;
        spec.prompt = prompt;
        spec.max_tokens = kMax;
        spec.system_prefix_aligned = 128;
        spec.use_dspark = with_drafter;
        if (run_sched(rig, s, modes[m], {spec}, r[m]) != 0) return 1;
        CHECK(r[m].req[0].error.empty());
        CHECK(r[m].sched.policy.pf_self == m);
    }
    const std::vector<int32_t> want = expected_ids(ref, kMax, rig.cfg.eos_token_id);
    for (int m = 0; m < 3; ++m) {
        const std::vector<int32_t> got = ids_of(r[m].req[0].text);
        if (got != want) {
            std::fprintf(stderr, "[%s] mode %d text '%s' (%zu ids), finish %s; greedy reference %zu ids\n", label, m,
                         r[m].req[0].text.c_str(), got.size(), r[m].req[0].finish_reason.c_str(), want.size());
        }
        CHECK(got == want);
        CHECK(r[m].req[0].text == r[0].req[0].text && r[m].req[0].finish_reason == r[0].req[0].finish_reason);
        CHECK(r[m].sched.prefill_pair_fallbacks == 0);
    }
    CHECK(r[0].sched.prefill_self_pair_steps == 0 && r[0].runner_self_pairs == 0);
    for (int m = 1; m < 3; ++m) {
        CHECK(r[m].sched.prefill_self_pair_steps == 2 && r[m].runner_self_pairs == 2);
        // Two pairs (4 chunks) and two single chunks in place of 6 single chunks.
        CHECK(r[m].sched.host.prefill_calls + 2 == r[0].sched.host.prefill_calls);
    }
    std::printf("[PASS] equal output (%s): INK4060_PF_SELF=0/1/2 give the %zu greedy tokens; self pair steps %llu/%llu/%llu; "
                "prefill calls %llu/%llu/%llu\n",
                label, want.size(), static_cast<unsigned long long>(r[0].sched.prefill_self_pair_steps),
                static_cast<unsigned long long>(r[1].sched.prefill_self_pair_steps),
                static_cast<unsigned long long>(r[2].sched.prefill_self_pair_steps),
                static_cast<unsigned long long>(r[0].sched.host.prefill_calls),
                static_cast<unsigned long long>(r[1].sched.host.prefill_calls),
                static_cast<unsigned long long>(r[2].sched.host.prefill_calls));
    return 0;
}

// failure. Runner max_seq_len 512, prompt of 600 tokens: four self pairs up to position 512, then the pair
// [512,576)+[576,592) goes past 512. The runner runs chunk A alone (it fails: past 512) and does not run chunk B;
// the request ends with the error of chunk A, the same error as without the switch.
int test_failure(const Rig& rig) {
    const std::vector<int32_t> prompt = make_prompt(0xFA11ULL, 600);
    RunOut r[2];
    const char* modes[2] = {"0", "1"};
    for (int m = 0; m < 2; ++m) {
        Stack s;
        if (make_stack(rig, s, 256, 512, false) != 0) return 1;
        ReqSpec spec;
        spec.prompt = prompt;
        spec.max_tokens = 4;
        if (run_sched(rig, s, modes[m], {spec}, r[m]) != 0) return 1;
        CHECK(r[m].req[0].finish_reason == "error");
        CHECK(r[m].req[0].error == "Sequence length exceeds RunnerConfig::max_seq_len");
        CHECK(r[m].req[0].text.empty() && r[m].req[0].completion_tokens == 0);
    }
    CHECK(r[0].sched.prefill_self_pair_steps == 0 && r[0].sched.prefill_pair_fallbacks == 0);
    CHECK(r[1].sched.prefill_self_pair_steps == 4 && r[1].sched.prefill_pair_fallbacks == 1);
    CHECK(r[1].runner_self_pairs == 4);
    std::printf("[PASS] failure: a self pair past max_seq_len falls back to single chunks and ends the request with '%s' "
                "(as without the switch); self pairs %llu, fallbacks %llu\n",
                r[1].req[0].error.c_str(), static_cast<unsigned long long>(r[1].sched.prefill_self_pair_steps),
                static_cast<unsigned long long>(r[1].sched.prefill_pair_fallbacks));
    return 0;
}

// evict. Pool of 24 blocks. Request 1 (200 tokens) leaves its prefix (checkpoint at 192 = 12 blocks) in the prefix
// cache in VRAM. Request 2 (330 tokens) runs its first self pair with the 12 free blocks; its second self pair needs
// 8 blocks and only 4 are free: the scheduler moves idle cache blocks to RAM first.
int test_evict(const Rig& rig) {
    const std::vector<int32_t> p1 = make_prompt(0xE1ULL, 200);
    const std::vector<int32_t> p2 = make_prompt(0xE2ULL, 330);
    constexpr int kMax = 6;
    std::vector<int32_t> ref;
    {
        Stack big;
        if (make_stack(rig, big, 256, 1024, false) != 0) return 1;
        if (plain_ref(big, p2, kMax, ref) != 0) return 1;
    }
    Stack s;
    if (make_stack(rig, s, 24, 1024, false) != 0) return 1;
    RunOut r1, r2;
    ReqSpec a;
    a.prompt = p1;
    a.max_tokens = 1;
    if (run_sched(rig, s, "1", {a}, r1) != 0) return 1;
    CHECK(r1.req[0].error.empty());
    CHECK(s.pcache->stats().vram_blocks_cached >= 12);
    ReqSpec b;
    b.prompt = p2;
    b.max_tokens = kMax;
    if (run_sched(rig, s, "1", {b}, r2) != 0) return 1;
    CHECK(r2.req[0].error.empty());
    CHECK(ids_of(r2.req[0].text) == expected_ids(ref, kMax, rig.cfg.eos_token_id));
    CHECK(r2.sched.prefill_self_pair_steps == 2 && r2.sched.prefill_pair_fallbacks == 0);
    CHECK(r2.sched.headroom_evict_calls >= 1 && r2.sched.headroom_evict_blocks >= 4);
    std::printf("[PASS] evict: self pair after a move of %llu idle cache blocks VRAM -> RAM (%llu moves); greedy tokens equal\n",
                static_cast<unsigned long long>(r2.sched.headroom_evict_blocks),
                static_cast<unsigned long long>(r2.sched.headroom_evict_calls));
    return 0;
}

// resume. Two decoding streams that together need more KV blocks than the pool has (the admission reserve of a
// stream counts at most 256 generated tokens): the pool pauses one of them. It prefills its tokens again when the
// other stream ends, with self pairs (trace events "pfS" after the end of its prompt).
int test_resume(const Rig& rig) {
    constexpr int kMax = 400;
    const std::string trace = (std::filesystem::temp_directory_path() / "ink4060_pf_self_resume_trace.txt").string();
    Stack s;
    // Admission reserves (40 + 264) / 16 = 19 and (330 + 264) / 16 = 38 blocks: 57. The streams grow to 28 + 46.
    if (make_stack(rig, s, 57, 1024, false) != 0) return 1;
    // Prompts whose greedy decode has no EOS token in kMax tokens, so that the two streams decode at the same time
    // until the pool is full (the first such seed of a fixed list: the same prompts in each run).
    auto pick = [&](uint64_t seed0, int len, std::vector<int32_t>& p) -> int {
        for (uint64_t seed = seed0; seed < seed0 + 16; ++seed) {
            p = make_prompt(seed, len);
            std::vector<int32_t> ref;
            if (plain_ref(s, p, kMax, ref) != 0) return 1;
            if (std::find(ref.begin(), ref.end(), rig.cfg.eos_token_id) == ref.end()) return 0;
        }
        std::fprintf(stderr, "FAIL: no prompt without EOS in %d greedy tokens\n", kMax);
        return 1;
    };
    std::vector<int32_t> pa, pb;
    if (pick(0x510ULL, 40, pa) != 0 || pick(0x520ULL, 330, pb) != 0) return 1;
    RunOut r;
    ReqSpec a, b;
    a.prompt = pa;
    a.max_tokens = kMax;
    b.prompt = pb;
    b.max_tokens = kMax;
    if (run_sched(rig, s, "2", {a, b}, r, trace.c_str()) != 0) return 1;
    for (const auto& o : r.req) {
        if (!o.error.empty()) std::fprintf(stderr, "resume: request error '%s'\n", o.error.c_str());
        CHECK(o.error.empty());
    }
    std::printf("[INFO] resume run: finish %s/%s, tokens %d/%d, victim pauses %llu, evict calls %llu\n",
                r.req[0].finish_reason.c_str(), r.req[1].finish_reason.c_str(), r.req[0].completion_tokens,
                r.req[1].completion_tokens, static_cast<unsigned long long>(r.sched.victim_pauses),
                static_cast<unsigned long long>(r.sched.headroom_evict_calls));
    CHECK(r.sched.victim_pauses >= 1);
    // "J <t_ms> <id> pfS <chunk> <pos0> <ms>": a self pair chunk at or after the end of the prompt of the request.
    int resume_pfs = 0, prompt_pfs = 0;
    {
        std::ifstream in(trace);
        CHECK(in.good());
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            std::string j, ev;
            double t = 0.0;
            unsigned long long id = 0;
            long long chunk = 0, pos0 = 0;
            if (!(ls >> j >> t >> id >> ev >> chunk >> pos0) || j != "J" || ev != "pfS") continue;
            const size_t plen = (id == r.req[0].id) ? pa.size() : pb.size();
            if (pos0 + chunk > static_cast<long long>(plen)) ++resume_pfs;
            else ++prompt_pfs;
        }
    }
    std::remove(trace.c_str());
    std::printf("[INFO] resume: self pair chunks %d in the prompt and %d in a resumed prefill\n", prompt_pfs, resume_pfs);
    CHECK(resume_pfs >= 2 && (resume_pfs % 2) == 0);
    CHECK(static_cast<uint64_t>(resume_pfs + prompt_pfs) == 2 * r.sched.prefill_self_pair_steps);
    std::printf("[PASS] resume: a paused stream prefills its tokens again with self pairs\n");
    return 0;
}

// runner: failure paths of the self pair in the runner.
int test_runner_failures(const Rig& rig) {
    Stack s;
    if (make_stack(rig, s, 256, 1024, false) != 0) return 1;
    const std::vector<int32_t> toks = make_prompt(0x7A9ULL, 200);
    std::string err;
    int calls_a = 0, calls_b = 0;
    auto fail_tap = [&](const __nv_bfloat16*, int, int, std::string* e) -> bool {
        ++calls_a;
        if (e) *e = "tap failed";
        return false;
    };
    auto ok_tap = [&](const __nv_bfloat16*, int, int, std::string*) -> bool {
        ++calls_b;
        return true;
    };
    {   // one prefill_with_taps call that runs its first two chunks as a self pair; the tap of chunk A fails
        CHECK(s.runner.set_prefill_self_pair_calls(true));
        SequenceKvState seq{};
        seq.local_slot_id = s.pool->acquire_local_slot();
        CHECK(seq.local_slot_id >= 0);
        const uint64_t self0 = ModelRunner::prefill_self_pairs();
        CHECK(!s.runner.prefill_with_taps(seq, toks.data(), 200, false, fail_tap, nullptr, nullptr, &err));
        CHECK(err == "tap failed" && calls_a == 1 && seq.num_tokens == 0);
        CHECK(ModelRunner::prefill_self_pairs() == self0 + 1);
        s.runner.set_prefill_self_pair_calls(false);
        seq.release_all(*s.pool);
    }
    {   // a self pair that cannot pair (chunk B has more rows than a chunk): the two single calls; chunk A fails, so
        // chunk B does not run and gets the error of chunk A
        calls_a = 0;
        SequenceKvState seq{};
        seq.local_slot_id = s.pool->acquire_local_slot();
        CHECK(seq.local_slot_id >= 0);
        ModelRunner::PrefillPairSlice xa, xb;
        xa.seq = &seq; xa.tokens = toks.data(); xa.num_tokens = 20; xa.tap_cb = fail_tap;
        xb.seq = &seq; xb.tokens = toks.data() + 20; xb.num_tokens = kChunk + 1; xb.tap_cb = ok_tap;
        xb.follows_a = true;
        bool batched = true;
        s.runner.prefill_pair_with_taps(xa, xb, &batched);
        CHECK(!batched && !xa.ok && !xb.ok && xa.err == "tap failed" && xb.err == "tap failed");
        CHECK(calls_a == 1 && calls_b == 0);
        seq.release_all(*s.pool);
    }
    std::printf("[PASS] runner: a failed tap of chunk A fails a self pair in prefill_with_taps; chunk B does not run "
                "after a failed chunk A in the single-call path\n");
    return 0;
}

// Test tokenizer: token i is the text "t<i>." (all 512 ids of the mini model, no special tokens).
std::string test_tokenizer_json(int vocab) {
    std::string j = "{\"version\":\"1.0\",\"added_tokens\":[],\"model\":{\"type\":\"BPE\",\"vocab\":{";
    for (int i = 0; i < vocab; ++i) {
        if (i > 0) j += ",";
        j += "\"t" + std::to_string(i) + ".\":" + std::to_string(i);
    }
    j += "},\"merges\":[]}}";
    return j;
}

}  // namespace

int main() {
    Rig rig;
    rig.path = (std::filesystem::temp_directory_path() / "ink4060_mini_pf_self_sched.ik4060").string();
    CpuWeights cw;
    CHECK(build_mini_48visit_model(rig.path, rig.cfg, cw, true));
    rig.be = std::make_shared<CudaMemoryBackend>();
    std::string err;
    CHECK(rig.tok.load_from_json_str(test_tokenizer_json(rig.cfg.vocab_size), &err));
    CHECK(rig.tok.decode_token(17, false) == "t17.");

    int rc = 0;
    if (rc == 0) rc = test_runner_failures(rig);
    if (rc == 0) rc = test_equal_output(rig, false);
    if (rc == 0) rc = test_equal_output(rig, true);
    if (rc == 0) rc = test_failure(rig);
    if (rc == 0) rc = test_evict(rig);
    if (rc == 0) rc = test_resume(rig);
    std::remove(rig.path.c_str());
    if (rc != 0) return rc;
    std::printf("[PASS] self pair prefill in the scheduler loop on the mini model\n");
    return 0;
}
