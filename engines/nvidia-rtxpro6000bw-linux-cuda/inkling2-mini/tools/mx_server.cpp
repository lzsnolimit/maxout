// mx_server: OpenAI-compatible HTTP service of this engine (docs/SERVER.md).
// Now: --fake-engine only (deterministic fake engine, no device). The CUDA engine attaches through the same
// Engine and KvPool interfaces (src/sched/engine.hpp) later; this program then builds it instead of the fake.
//
//   mx_server --tokenizer PATH/tokenizer.json --fake-engine [--host 127.0.0.1] [--port 0] [--port-file F]
//             [--streams 16] [--chunk 2048] [--chunks-per-step 1] [--kv-tokens 2000000] [--max-queue 1024]
//             [--default-max-tokens 1024] [--model-id inkling-2-mini]
//             [--fake-round-us 0] [--fake-row-us 0] [--fake-prefill-us-per-token 0] [--fake-eos-after 0]
//             [--fake-max-new 1]
// Port 0 lets the system choose a free port; the program prints "listening on HOST:PORT" and, with --port-file,
// writes the port number to that file. SIGINT or SIGTERM ends it.
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>

#include "sched/fake_engine.hpp"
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
    bool fake = false;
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
        else if (a == "--streams") sc.max_streams = static_cast<int>(num("--streams", val()));
        else if (a == "--chunk") sc.chunk_tokens = static_cast<int>(num("--chunk", val()));
        else if (a == "--chunks-per-step") sc.chunks_per_step = static_cast<int>(num("--chunks-per-step", val()));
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
    if (!fake) usage("this build has no device engine yet; use --fake-engine");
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

    std::unique_ptr<mx::Engine> engine = std::make_unique<mx::FakeEngine>(fc);
    mx::CountingKvPool pool(kv_tokens);
    mx::Scheduler sched(sc, *engine, pool);
    mx::ApiConfig ac;
    ac.model_id = model_id;
    ac.engine_name = "fake";
    ac.limits.default_max_tokens = default_max_tokens;
    ac.max_context = kv_tokens;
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
    std::printf("listening on %s:%d (engine fake, streams %d, chunk %d, kv tokens %lld)\n", host.c_str(), http.port(),
                sc.max_streams, sc.chunk_tokens, static_cast<long long>(kv_tokens));
    std::fflush(stdout);
    while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    sched.stop();   // ends all requests; their connection threads then end
    http.stop();
    std::printf("stopped\n");
    return 0;
}
