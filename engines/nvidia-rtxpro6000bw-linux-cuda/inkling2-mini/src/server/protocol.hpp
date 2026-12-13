// OpenAI chat-completions protocol: request parsing and the JSON of responses and SSE chunks.
// Fields read (others are ignored): model, messages, stream, stream_options.include_usage, max_tokens,
// max_completion_tokens, temperature, top_p, top_k, min_p, seed, stop, ignore_eos, presence_penalty,
// frequency_penalty, repetition_penalty, n (must be 1), tools, reasoning_effort,
// chat_template_kwargs.reasoning_effort.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/sampling.hpp"
#include "server/json.hpp"
#include "tokenizer/chat_template.hpp"
#include "tokenizer/output_parser.hpp"

namespace mx {

#define MX_PROTOCOL_HAS_DEFAULT_SP 1   // A4 hook: ProtocolLimits::default_sp
struct ProtocolLimits {
    int default_max_tokens = 1024;   // when the request has no max_tokens
    SamplingParams default_sp;       // A4 hook: sampling fields that the request leaves out (server defaults, as the
                                     // generation_config.json of a checkpoint for vLLM); default: greedy
    bool random_seed = true;         // A6 (review R7-N2): a request without a seed gets a new random seed (as vLLM
                                     // does); false: it gets default_sp.seed (0: the old rule, for tests)
    int max_stop_strings = 16;
};
#define MX_PROTOCOL_HAS_RANDOM_SEED 1   // A6: ProtocolLimits::random_seed

// A new random seed per call (thread-safe): a counter mixed with a start value from std::random_device and the
// clock, so two calls never give the same seed in one process.
uint64_t draw_request_seed();

// Server options (tools/mx_server.cpp; review R7-N6): a strict number (the whole text, finite, lo..hi), and a
// seed option "random" or an unsigned integer. false on a bad value.
bool parse_number_option(const char* text, double lo, double hi, double& out);
bool parse_seed_option(const char* text, bool& random, uint64_t& seed);

// Defaults of mx_server for the options that do not change the output (owner rule of 2026-12-10, CONTRACT.md:
// a useful option is on by default; only an option that affects quality needs the owner's confirmation).
// A field of ServerSwitches is -1 when the command line did not give it, else the given value.
// With the device engine: prefix cache on, prefix extension on (when the build has it and the cache is on),
// speculative rounds with the draft model on (when the build has them), 16 chunks per step, first burst 4
// (the configuration of the claim run, baselines/RESULTS.md). With the fake engine (tests): as before.
struct ServerSwitches {
    int prefix_cache = -1, prefix_extend = -1, draft = -1, chunks_per_step = -1, first_burst = -1;
};
struct ServerDefaults {
    bool prefix_cache = false, prefix_extend = false, draft = false;
    int chunks_per_step = 1, first_burst = 0;
};
inline ServerDefaults resolve_server_defaults(const ServerSwitches& s, bool real, bool has_spec, bool has_extend) {
    ServerDefaults d;
    d.prefix_cache = s.prefix_cache >= 0 ? s.prefix_cache != 0 : real;
    d.prefix_extend = s.prefix_extend >= 0 ? s.prefix_extend != 0 : (real && has_extend && d.prefix_cache);
    d.draft = s.draft >= 0 ? s.draft != 0 : (real && has_spec);
    d.chunks_per_step = s.chunks_per_step >= 0 ? s.chunks_per_step : (real ? 16 : 1);
    d.first_burst = s.first_burst >= 0 ? s.first_burst : (real ? 4 : 0);
    return d;
}

// Server option --attn-def 1|2 (tools/mx_server.cpp): the definition of the attention numerics of the device engine
// (BatchOptions::attn_def; docs/ARCHITECTURE.md section 4.1). The option CHANGES the output bits (version 2 is
// another definition, each with its own reference path), so it is not a part of ServerSwitches. The default is
// this one constant. Strict text: only "1" or "2"; false on any other text, `out` is then unchanged.
// Default since 2026-12-10: version 2 with the device engine (verdict of the independent quality review, CONTRACT.md:
// its rounding points are those of the publisher's transformers code; `--attn-def 1` is the switch back). The fake
// engine has no attention: 1. A value given on the command line wins (given = 0: not given).
// Default of --mem-limit-gib: the plan of weights, work buffers and KV pool. The card of this engine has 96 GB and
// the engine has it alone; the draft model and its buffers are outside the plan (about 4 GiB at 16 streams). With
// the old value 30 the server with no option (draft model on) found no KV pool for 16 streams of 32,768 tokens.
constexpr double kServerMemLimitGibDefault = 80.0;
constexpr int kServerAttnDefDefault = 2;
constexpr int resolve_attn_def(int given, bool real) { return given != 0 ? given : (real ? kServerAttnDefDefault : 1); }
inline bool parse_attn_def_option(const char* text, int& out) {
    if (!text || (text[0] != '1' && text[0] != '2' && text[0] != '3') || text[1] != '\0') return false;   // A3v3 hook: 3 (docs/ARCHITECTURE.md section 4.2; not the default)
    out = text[0] - '0';
    return true;
}

struct ChatRequest {
    std::string model;
    bool stream = false;
    bool include_usage = false;
    int max_tokens = 0;
    SamplingParams sp;
    std::vector<std::string> stop;
    bool ignore_eos = false;
    ChatTemplateInput tmpl;           // messages (tool-call arguments already parsed), tools, reasoning_effort
};

// false and a message on a bad request (the message is safe to return to the client).
bool parse_chat_request(const std::string& body, const ProtocolLimits& lim, ChatRequest& out, std::string& err);

// SSE frame of one JSON event: "data: <json>\n\n".
std::string sse_frame(const std::string& json);
inline const char* sse_done() { return "data: [DONE]\n\n"; }

struct ResponseIds {
    std::string id;        // "chatcmpl-..."
    int64_t created = 0;   // Unix seconds
    std::string model;
};

// Stream chunks.
std::string chunk_role(const ResponseIds& ids);                                       // delta {role, content ""}
std::string chunk_delta(const ResponseIds& ids, const OutputDelta& d, int tool_index_base);  // content / reasoning / tool_calls
std::string chunk_finish(const ResponseIds& ids, const std::string& finish_reason);
// cached_tokens > 0 adds usage.prompt_tokens_details.cached_tokens (prefix cache hit).
std::string chunk_usage(const ResponseIds& ids, int64_t prompt_tokens, int64_t completion_tokens, int64_t cached_tokens = 0);
std::string error_json(const std::string& message, const std::string& type, int code);

// Whole response (stream false).
std::string completion_json(const ResponseIds& ids, const OutputDelta& all, const std::string& finish_reason,
                            int64_t prompt_tokens, int64_t completion_tokens, int64_t cached_tokens = 0);

}  // namespace mx
