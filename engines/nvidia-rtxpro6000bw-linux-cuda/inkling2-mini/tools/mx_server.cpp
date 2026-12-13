// mx_server: OpenAI-compatible HTTP service of this engine (docs/SERVER.md).
// Now: --fake-engine only (deterministic fake engine, no device). The CUDA engine attaches through the same
// Engine and KvPool interfaces (src/sched/engine.hpp) later; this program then builds it instead of the fake.
//
//   mx_server --tokenizer PATH/tokenizer.json --fake-engine [--host 127.0.0.1] [--port 0] [--port-file F]
//             [--streams 16] [--chunk 2048] [--chunks-per-step 1] [--first-burst 0] [--kv-tokens 2000000]
//             [--prefix-cache] [--max-queue 1024]
//             [--default-max-tokens 1024] [--model-id inkling-2-mini]
//             [--fake-round-us 0] [--fake-row-us 0] [--fake-prefill-us-per-token 0] [--fake-eos-after 0]
//             [--fake-max-new 1] [--fake-checkpoints]
//   mx_server --tokenizer PATH/tokenizer.json --real-engine --model DIR [--expert-weights hf|bf16|exact]
//             [--stream-ctx 32768] [--mem-limit-gib 80] [--kv-backend auto|mapped|fixed] [--no-draft] [--attn-def 1|2|3]
//             [the options above without the --fake ones]
// --attn-def 1|2 (default 2 with the device engine since 2026-12-10; 1 is the switch back): the definition of the attention numerics, BatchOptions::attn_def
// (docs/ARCHITECTURE.md section 4.1). It CHANGES the output bits: version 2 has its own reference path
// (MX_REF=1 mx_decode --ref-single --attn-def 2). It reaches the plain adapter and the adapter with speculative
// rounds; the draft model does not read it. The start line prints "attn def N".
// A4: --default-temperature T (a build with the protocol hook MX_PROTOCOL_HAS_DEFAULT_SP): the temperature of a
// request that has no temperature field (default 0: greedy; 1.0 is the generation_config.json of the checkpoint,
// which vLLM applies by default). --prefix-extend (a build with the scheduler hook MX_SCHED_HAS_PREFIX_EXTEND;
// needs the prefix cache): a request whose prompt starts with the prompt of a parked slot prefills
// only its new tokens. With --draft a sampled request (no penalties) also runs speculative rounds.
// A6: --default-seed random|N (default random): the seed of a request that has no seed field; random = a new
// seed per request (as vLLM); N (for example 0, the old rule) = that seed for every such request (tests).
// --default-temperature takes a strict number (a bad value is refused).
// DEFAULTS (owner rule of 2026-12-10): with --real-engine the options that do not change the output are ON:
// prefix cache, prefix extension, draft model, --chunks-per-step 16, --first-burst 4. Off switches: --no-prefix-cache,
// --no-prefix-extend, --no-draft. With --fake-engine the defaults are as before (off, 1, 0).
// A3 hook: --draft (a build with cmake/a3.cmake and the CUDA engine): speculative decode rounds with
// the bundled draft model (src/sched/real_engine_spec.hpp). A greedy request gets 1 to 8 tokens per round; other
// requests run plain rounds. The memory of the draft model is not in the plan of --mem-limit-gib.
// --real-engine exists in a build with the CUDA engine (cmake/n1.cmake defines MX_HAVE_REAL_ENGINE): the
// multi-stream engine core (src/sched/real_engine.hpp). Its KV pool is the largest pool below --mem-limit-gib
// (--kv-tokens is not used); a stream can have --stream-ctx positions at most.
// S1 hook (prefill node S1, src/engine/s1_prefill.hpp; environment switches MX_S1_SCRATCH and MX_S1_CHUNK): with
// --real-engine a prefill chunk has MX_S1_CHUNK rows (default 4096; 0 = off) while no stream decodes, when the
// engine can take it; --chunk stays the size while streams decode (MX_S1_BUSY=1, default 0: the larger chunk then
// too, when the step has the chunks left). The line "s1_prefill: {...}" prints the plan.
// Port 0 lets the system choose a free port; the program prints "listening on HOST:PORT" and, with --port-file,
// writes the port number to that file. SIGINT or SIGTERM ends it.
#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>

#include "sched/fake_engine.hpp"
#ifdef MX_HAVE_REAL_ENGINE
#include "sched/real_engine.hpp"
#endif
#ifdef MX_HAVE_SPEC_ENGINE   // A3 hook
#include "sched/real_engine_spec.hpp"
#endif
#include "sched/scheduler.hpp"
#include "server/api.hpp"
#include "server/http.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

namespace {

volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

[[noreturn]] void usage(const char* msg) {
    std::fprintf(stderr, "mx_server: %s\n(see the head of tools/mx_server.cpp for the options)\n", msg);
    std::exit(2);
}

long long num(const char* flag, const char* v) {
    char* e = nullptr;
    const long long x = std::strtoll(v, &e, 10);
    if (!v[0] || *e) usage((std::string("bad number for ") + flag).c_str());
    return x;
}

}  // namespace

int main(int argc, char** argv) {
    std::string host = "127.0.0.1", tokenizer, port_file, model_id = "inkling-2-mini";
    int port = 0;
    bool fake = false, real = false;
    bool draft = false;   // A3 hook; set from the switches and the defaults below
    mx::ServerSwitches sw;   // options that do not change the output: -1 = not given (resolve_server_defaults)
    double default_temperature = 0.0;   // A4
    bool prefix_extend = false;         // A4
    bool random_seed = true;            // A6: --default-seed random (default) or N
    uint64_t default_seed = 0;
    std::string model_dir, expert_weights = "hf", kv_backend = "auto";
    int64_t stream_ctx = 32768;
    double mem_limit_gib = mx::kServerMemLimitGibDefault;
    int attn_def = 0;   // --attn-def 1|2; 0 = not given (resolve_attn_def)
    mx::SchedConfig sc;
    int64_t kv_tokens = 2000000;
    int default_max_tokens = 1024;
    mx::FakeEngineConfig fc;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) usage(("missing value for " + a).c_str());
            return argv[++i];
        };
        if (a == "--host") host = val();
        else if (a == "--port") port = static_cast<int>(num("--port", val()));
        else if (a == "--port-file") port_file = val();
        else if (a == "--tokenizer") tokenizer = val();
        else if (a == "--model-id") model_id = val();
        else if (a == "--fake-engine") fake = true;
        else if (a == "--real-engine") real = true;
        else if (a == "--draft") sw.draft = 1;   // A3 hook
        else if (a == "--no-draft") sw.draft = 0;
        else if (a == "--default-temperature") {   // A4; strict number since A6 (review R7-N6)
            if (!mx::parse_number_option(val(), 0.0, 2.0, default_temperature)) usage("--default-temperature must be a number in 0..2");
        } else if (a == "--default-seed") {        // A6
            if (!mx::parse_seed_option(val(), random_seed, default_seed)) usage("--default-seed must be 'random' or an unsigned integer");
        }
        else if (a == "--prefix-extend") sw.prefix_extend = 1;                           // A4
        else if (a == "--no-prefix-extend") sw.prefix_extend = 0;
        else if (a == "--model") model_dir = val();
        else if (a == "--expert-weights") expert_weights = val();
        else if (a == "--kv-backend") kv_backend = val();
        else if (a == "--stream-ctx") stream_ctx = num("--stream-ctx", val());
        else if (a == "--mem-limit-gib") mem_limit_gib = std::atof(val());
        else if (a == "--attn-def") {
            if (!mx::parse_attn_def_option(val(), attn_def)) usage("--attn-def must be 1, 2 or 3");   // A3v3 hook: 3
        }
        else if (a == "--streams") sc.max_streams = static_cast<int>(num("--streams", val()));
        else if (a == "--chunk") sc.chunk_tokens = static_cast<int>(num("--chunk", val()));
        else if (a == "--chunks-per-step") sw.chunks_per_step = static_cast<int>(num("--chunks-per-step", val()));
        else if (a == "--prefix-cache") sw.prefix_cache = 1;
        else if (a == "--no-prefix-cache") sw.prefix_cache = 0;
        else if (a == "--fake-checkpoints") fc.checkpoints = true;
        else if (a == "--first-burst") sw.first_burst = static_cast<int>(num("--first-burst", val()));
        else if (a == "--max-queue") sc.max_queue = static_cast<int>(num("--max-queue", val()));
        else if (a == "--kv-tokens") kv_tokens = num("--kv-tokens", val());
        else if (a == "--default-max-tokens") default_max_tokens = static_cast<int>(num("--default-max-tokens", val()));
        else if (a == "--fake-round-us") fc.round_us = num("--fake-round-us", val());
        else if (a == "--fake-row-us") fc.round_us_per_row = num("--fake-row-us", val());
        else if (a == "--fake-prefill-us-per-token") fc.prefill_us_per_token = num("--fake-prefill-us-per-token", val());
        else if (a == "--fake-eos-after") fc.eos_after = static_cast<int>(num("--fake-eos-after", val()));
        else if (a == "--fake-max-new") fc.max_new_per_row = sc.max_new_per_row = static_cast<int>(num("--fake-max-new", val()));
        else if (a == "--help" || a == "-h") usage("help");
        else usage(("unknown option " + a).c_str());
    }
#ifndef MX_HAVE_REAL_ENGINE
    if (real) usage("this build has no device engine; use --fake-engine");
    (void)stream_ctx;
    (void)mem_limit_gib;
#endif
    if (fake == real) usage("give --fake-engine or --real-engine");
    if (real && model_dir.empty()) usage("--real-engine needs --model");
    if (attn_def >= 2 && !real) usage("--attn-def 2 or 3 needs --real-engine");   // A3v3 hook: 3
    attn_def = mx::resolve_attn_def(attn_def, real);
    // Options that do not change the output are ON by default with the device engine (owner rule of 2026-12-10;
    // resolve_server_defaults in src/server/protocol.hpp). An explicit switch wins; --no-prefix-cache,
    // --no-prefix-extend and --no-draft turn each off.
    {
#ifdef MX_HAVE_SPEC_ENGINE
        const bool has_spec = true;
#else
        const bool has_spec = false;
#endif
#ifdef MX_SCHED_HAS_PREFIX_EXTEND
        const bool has_extend = true;
#else
        const bool has_extend = false;
#endif
        if (sw.chunks_per_step == 0 || sw.chunks_per_step < -1) usage("--chunks-per-step must be >= 1");
        if (sw.first_burst < -1) usage("--first-burst must be >= 0");
        const mx::ServerDefaults sd = mx::resolve_server_defaults(sw, real, has_spec, has_extend);
        sc.prefix_cache = sd.prefix_cache;
        prefix_extend = sd.prefix_extend;
        draft = sd.draft;
        sc.chunks_per_step = sd.chunks_per_step;
        sc.first_burst = sd.first_burst;
    }
    // A3 hook: the draft model needs the device engine; a row can then give up to 8 tokens in a round.
    if (draft && !real) usage("--draft needs --real-engine");
#ifndef MX_HAVE_SPEC_ENGINE
    if (draft) usage("this build has no speculative rounds (cmake/a3.cmake with the CUDA engine)");
#endif
    if (draft) sc.max_new_per_row = 8;
    // A4: the two switches need the hooks of the scheduler and of the protocol parser.
    if (!(default_temperature >= 0.0 && default_temperature <= 2.0)) usage("--default-temperature must be in 0..2");
#ifdef MX_SCHED_HAS_PREFIX_EXTEND
    sc.prefix_extend = prefix_extend;
#else
    if (prefix_extend) usage("this build has no --prefix-extend (scheduler hook of worker A4)");
#endif
#ifndef MX_PROTOCOL_HAS_DEFAULT_SP
    if (default_temperature != 0.0) usage("this build has no --default-temperature (protocol hook of worker A4)");
#endif
    if (tokenizer.empty()) usage("--tokenizer is required");
    try {
        sc.validate();
    } catch (const std::exception& e) {
        usage(e.what());
    }

    mx::BpeTokenizer tok;
    std::string err;
    if (!tok.load_from_file(tokenizer, &err)) {
        std::fprintf(stderr, "mx_server: %s\n", err.c_str());
        return 1;
    }

    // Fake output: a reasoning part, then answer text that cycles through the words of a fixed sentence.
    auto id = [&](const char* s) { return tok.token_to_id(s); };
    const std::vector<int32_t> think = tok.encode("Let me think.", false);
    fc.slots = sc.max_streams;
    fc.eos_id = tok.eos_token_id();
    fc.script.push_back(id("<|message_model|>"));
    fc.script.push_back(id("<|content_thinking|>"));
    fc.script.insert(fc.script.end(), think.begin(), think.end());
    fc.script.push_back(id("<|end_message|>"));
    fc.script.push_back(id("<|message_model|>"));
    fc.script.push_back(id("<|content_text|>"));
    fc.text_ids = tok.encode(" The quick brown fox jumps over the lazy dog.", false);
    for (int32_t t : fc.script)
        if (t < 0) {
            std::fprintf(stderr, "mx_server: the tokenizer lacks a special token of the chat format\n");
            return 1;
        }

    std::unique_ptr<mx::Engine> engine;
    std::unique_ptr<mx::KvPool> counting_pool;
    mx::KvPool* pool_ptr = nullptr;
    if (real) {
#ifdef MX_HAVE_REAL_ENGINE
        try {
            mx::BatchOptions bo;
            bo.model_dir = model_dir;
            bo.streams = sc.max_streams;
            bo.max_chunk = sc.chunk_tokens;
            bo.stream_ctx = stream_ctx;
            bo.mem_limit_gib = mem_limit_gib;
            bo.expert_weights = expert_weights == "exact" ? mx::ExpertWeightDef::kExact
                                : expert_weights == "bf16" ? mx::ExpertWeightDef::kBf16 : mx::ExpertWeightDef::kHfLoader;
            bo.kv_backend = kv_backend == "mapped" ? 1 : kv_backend == "fixed" ? 2 : 0;
            bo.attn_def = attn_def;   // both adapters below get this copy of the options
            bo.idle_chunk = true;     // S1 hook (prefill node S1): the engine takes the larger chunk when its plan permits
#ifdef MX_BATCH_HAS_CHECKPOINT
            // Prefix cache on the device: one shadow slab per slot (0.158 GiB), allocated before the pool plan.
            bo.checkpoints = sc.prefix_cache;
#endif
            // A3 hook: with --draft the adapter with speculative rounds takes the place of RealEngine.
            mx::BatchEngine* be = nullptr;
#ifdef MX_HAVE_SPEC_ENGINE
            if (draft) {
                auto se = std::make_unique<mx::RealEngineSpec>(bo);
                pool_ptr = &se->pool();
                be = &se->batch();
                std::printf("draft: on, loader_gib=%.2f, device memory outside the plan about %.2f GiB\n", se->draft_alloc_gib(),
                            mx::spec_extra_gib(bo.streams, be->memory().stream_ctx));
                engine = std::move(se);
            }
#endif
            if (!engine) {
                auto re = std::make_unique<mx::RealEngine>(bo);
                pool_ptr = &re->pool();
                be = &re->batch();
                engine = std::move(re);
            }
            kv_tokens = pool_ptr->tokens_total();
            sc.chunk_tokens_idle = be->idle_chunk();   // S1 hook (prefill node S1): 0 = off
            sc.chunk_idle_busy = be->idle_chunk_busy();
            std::printf("s1_prefill: %s\n", be->s1_stats().c_str());
            const mx::BatchMemReport mr = be->memory();   // A3 hook
            std::printf("memory: weights_gib=%.2f work_gib=%.2f slabs_gib=%.2f pool_gib=%.2f total_gib=%.2f card_used_gib=%.2f "
                        "pool_tokens=%lld pool_pages=%lld page_tokens=%lld stream_ctx=%lld backend=%s note=\"%s\"\n",
                        mr.weights_gib, mr.work_gib, mr.slabs_gib, mr.pool_gib, mr.total_gib, mr.card_used_gib,
                        static_cast<long long>(mr.pool_tokens), static_cast<long long>(mr.pool_pages), static_cast<long long>(mr.page_tokens),
                        static_cast<long long>(mr.stream_ctx), mr.mapped_pages ? "mapped" : "fixed", mr.backend_note.c_str());
            std::fflush(stdout);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "mx_server: %s\n", e.what());
            return 1;
        }
#endif
    } else {
        engine = std::make_unique<mx::FakeEngine>(fc);
        counting_pool = std::make_unique<mx::CountingKvPool>(kv_tokens);
        pool_ptr = counting_pool.get();
    }
    mx::KvPool& pool = *pool_ptr;
    mx::Scheduler sched(sc, *engine, pool);
    mx::ApiConfig ac;
    ac.model_id = model_id;
    ac.engine_name = real ? "cuda" : "fake";
    ac.limits.default_max_tokens = default_max_tokens;
#ifdef MX_PROTOCOL_HAS_DEFAULT_SP
    ac.limits.default_sp.temperature = static_cast<float>(default_temperature);   // A4
#endif
    ac.limits.random_seed = random_seed;   // A6
    ac.limits.default_sp.seed = default_seed;
    ac.max_context = real ? std::min<int64_t>(stream_ctx, kv_tokens) : kv_tokens;
    mx::ApiServer api(ac, tok, sched);
    mx::HttpServer http([&](mx::HttpRequest& r, mx::HttpConn& c) { api.handle(r, c); });

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);
    sched.start();
    try {
        http.start(host, port);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mx_server: %s\n", e.what());
        sched.stop();
        return 1;
    }
    if (!port_file.empty()) {
        std::ofstream f(port_file + ".tmp");
        f << http.port() << "\n";
        f.close();
        std::rename((port_file + ".tmp").c_str(), port_file.c_str());
    }
    std::printf("listening on %s:%d (engine %s, streams %d, chunk %d, kv tokens %lld, default temperature %g, prefix cache %d, prefix extend %d, "
                "draft %d, chunks per step %d, first burst %d, default seed %s, attn def %d)\n",
                host.c_str(), http.port(), real ? "cuda" : "fake", sc.max_streams, sc.chunk_tokens, static_cast<long long>(kv_tokens), default_temperature,
                sc.prefix_cache ? 1 : 0, prefix_extend ? 1 : 0, draft ? 1 : 0, sc.chunks_per_step, sc.first_burst,
                random_seed ? "random" : std::to_string(default_seed).c_str(), attn_def);
    std::fflush(stdout);
    while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    sched.stop();   // ends all requests; their connection threads then end
    http.stop();
    std::printf("stopped\n");
    return 0;
}
