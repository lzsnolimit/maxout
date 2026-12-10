// Chat template of thinkingmachines/Inkling-2-Mini (chat_template.jinja at commit fcd43a42), written in C++.
// No Jinja engine: each rule of the template is a line of chat_template.cpp, with the template line in a
// comment. The text is the same as the text that transformers renders from the template (Python json.dumps
// with ensure_ascii=False for its tojson filter); tests/cpp/test_tok_template.cpp checks this against reference
// strings rendered from the official template.
//
// Supported: system, user, assistant and tool messages; text content as a string or as a list of parts;
// assistant reasoning_content (<|content_thinking|>); assistant tool_calls (arguments must be a JSON object;
// the HTTP layer parses an OpenAI arguments string first); tool names from `name` or from `tool_call_id`;
// the tool declaration block; reasoning_effort as a name or a number. Image parts are rendered as the template
// does (one placeholder token); the engine has no vision input, so the HTTP layer refuses them.
//
// The template adds no generation prompt: the prompt ends after the last message (or after the effort line).
// The model then writes "<|message_model|>" itself.
#pragma once

#include <string>

#include "server/json.hpp"

namespace mx {

struct ChatTemplateInput {
    Json messages;          // array of message objects
    Json tools;             // null, or array of tool objects
    Json reasoning_effort;  // null (default 0.9), string ("none".."max") or number in [0, 0.99]
};

// Returns false and sets *err on the same inputs where the template raises an exception.
bool render_chat_template(const ChatTemplateInput& in, std::string& out, std::string* err = nullptr);

// Text of the effort number as Jinja prints a Python float ("0" for 0.0).
std::string effort_text(double num);

}  // namespace mx
