// HTTP API on top of the scheduler: POST /v1/chat/completions (stream true and false), GET /v1/models,
// GET /health, GET /api/status. The connection thread of a request parses, renders the template, tokenizes and
// submits; the scheduler thread only pushes bytes into the outbox of the request (it never writes a socket);
// the connection thread sends them and sets the cancel flag when the client goes away.
#pragma once

#include <atomic>
#include <cstdint>
#include <string>

#include "sched/scheduler.hpp"
#include "server/http.hpp"
#include "server/protocol.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "tokenizer/output_parser.hpp"

namespace mx {

struct ApiConfig {
    std::string model_id = "inkling-2-mini";
    std::string engine_name = "fake";    // shown in /api/status
    ProtocolLimits limits;
    size_t outbox_max_bytes = 4u * 1024u * 1024u;
    int64_t max_context = 1 << 20;       // prompt + max_tokens limit of one request
};

class ApiServer {
public:
    ApiServer(ApiConfig cfg, const BpeTokenizer& tok, Scheduler& sched);
    void handle(HttpRequest& req, HttpConn& conn);

    struct Counters {
        std::atomic<int64_t> requests{0}, chat{0}, chat_stream{0}, bad_request{0}, refused{0}, not_found{0},
            client_gone{0}, completed{0};
    };
    const Counters& counters() const { return n_; }
    std::string status_json() const;

private:
    void chat(HttpRequest& req, HttpConn& conn);
    ApiConfig cfg_;
    const BpeTokenizer& tok_;
    Scheduler& sched_;
    SpecialIds ids_;
    Counters n_;
    std::atomic<uint64_t> seq_{0};
    int64_t started_unix_ = 0;
};

}  // namespace mx
