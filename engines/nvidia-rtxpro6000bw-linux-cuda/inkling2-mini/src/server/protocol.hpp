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
    int max_stop_strings = 16;
};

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
