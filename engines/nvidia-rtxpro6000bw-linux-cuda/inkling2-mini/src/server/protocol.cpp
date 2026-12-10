#include "server/protocol.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <random>

namespace mx {

uint64_t draw_request_seed() {
    static const uint64_t base = [] {
        std::random_device rd;
        const uint64_t r = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        return splitmix64(r ^ static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    }();
    static std::atomic<uint64_t> n{0};
    // splitmix64 is a bijection, so distinct counter values give distinct seeds.
    return splitmix64(base + 0x9E3779B97F4A7C15ULL * n.fetch_add(1, std::memory_order_relaxed));
}

bool parse_number_option(const char* text, double lo, double hi, double& out) {
    if (text == nullptr || text[0] == 0) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(text, &end);
    if (errno != 0 || end == text || *end != 0 || !std::isfinite(v) || v < lo || v > hi) return false;
    out = v;
    return true;
}

bool parse_seed_option(const char* text, bool& random, uint64_t& seed) {
    if (text == nullptr || text[0] == 0) return false;
    if (std::string(text) == "random") {
        random = true;
        return true;
    }
    if (text[0] < '0' || text[0] > '9') return false;   // no sign, no space
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(text, &end, 10);
    if (errno != 0 || *end != 0) return false;
    random = false;
    seed = static_cast<uint64_t>(v);
    return true;
}

namespace {

bool number_field(const Json& b, const char* key, double lo, double hi, double& out, std::string& err) {
    const Json* v = b.get(key);
    if (!v || v->is_null()) return true;
    if (!v->is_number() || !std::isfinite(v->as_double()) || v->as_double() < lo || v->as_double() > hi) {
        err = std::string("'") + key + "' must be a number in [" + Json::python_float(lo) + ", " + Json::python_float(hi) + "]";
        return false;
    }
    out = v->as_double();
    return true;
}

bool int_field(const Json& b, const char* key, int64_t lo, int64_t hi, int64_t& out, bool& present, std::string& err) {
    const Json* v = b.get(key);
    present = false;
    if (!v || v->is_null()) return true;
    if (!v->is_int() || v->as_int() < lo || v->as_int() > hi) {
        err = std::string("'") + key + "' must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]";
        return false;
    }
    out = v->as_int();
    present = true;
    return true;
}

bool bool_field(const Json& b, const char* key, bool& out, std::string& err) {
    const Json* v = b.get(key);
    if (!v || v->is_null()) return true;
    if (!v->is_bool()) {
        err = std::string("'") + key + "' must be a boolean";
        return false;
    }
    out = v->as_bool();
    return true;
}

// Copies the messages; parses OpenAI tool-call arguments strings into objects (the template needs objects);
// refuses image and audio parts (no vision input in this engine).
bool canonical_messages(const Json& in, Json& out, std::string& err) {
    if (!in.is_array() || in.size() == 0) {
        err = "'messages' must be a non-empty array";
        return false;
    }
    out = Json::array();
    for (const Json& m : in.items()) {
        if (!m.is_object()) {
            err = "each message must be an object";
            return false;
        }
        Json mm = Json::object();
        for (const auto& kv : m.members()) {
            if (kv.first == "content" && kv.second.is_array()) {
                for (const Json& p : kv.second.items()) {
                    const Json* t = p.get("type");
                    if (t && t->is_string() && t->str() != "text" && t->str() != "input_text") {
                        err = "content part type '" + t->str() + "' is not supported (text only)";
                        return false;
                    }
                }
                mm.set(kv.first, kv.second);
            } else if (kv.first == "tool_calls" && kv.second.is_array()) {
                Json tcs = Json::array();
                for (const Json& tc : kv.second.items()) {
                    Json t2 = Json::object();
                    for (const auto& f : tc.members()) {
                        if (f.first == "function" && f.second.is_object()) {
                            Json fn = Json::object();
                            for (const auto& g : f.second.members()) {
                                if (g.first == "arguments" && g.second.is_string()) {
                                    if (g.second.str().empty()) {
                                        fn.set("arguments", Json::object());
                                        continue;
                                    }
                                    try {
                                        fn.set("arguments", Json::parse(g.second.str()));
                                    } catch (const std::exception& e) {
                                        err = std::string("tool call arguments are not valid JSON: ") + e.what();
                                        return false;
                                    }
                                } else {
                                    fn.set(g.first, g.second);
                                }
                            }
                            t2.set("function", std::move(fn));
                        } else {
                            t2.set(f.first, f.second);
                        }
                    }
                    tcs.push(std::move(t2));
                }
                mm.set("tool_calls", std::move(tcs));
            } else {
                mm.set(kv.first, kv.second);
            }
        }
        out.push(std::move(mm));
    }
    return true;
}

Json base(const ResponseIds& ids, const char* object) {
    Json j = Json::object();
    j.set("id", Json::string(ids.id));
    j.set("object", Json::string(object));
    j.set("created", Json::integer(ids.created));
    j.set("model", Json::string(ids.model));
    return j;
}

Json tool_calls_json(const std::vector<ToolCallOut>& tcs, int index_base, bool with_index) {
    Json arr = Json::array();
    int i = index_base;
    for (const auto& tc : tcs) {
        Json t = Json::object();
        if (with_index) t.set("index", Json::integer(i++));
        t.set("id", Json::string(tc.id));
        t.set("type", Json::string("function"));
        Json fn = Json::object();
        fn.set("name", Json::string(tc.name));
        fn.set("arguments", Json::string(tc.arguments));
        t.set("function", std::move(fn));
        arr.push(std::move(t));
    }
    return arr;
}

std::string choice_chunk(const ResponseIds& ids, Json delta, const Json& finish) {
    Json j = base(ids, "chat.completion.chunk");
    Json ch = Json::object();
    ch.set("index", Json::integer(0));
    ch.set("delta", std::move(delta));
    ch.set("logprobs", Json());
    ch.set("finish_reason", finish);
    Json arr = Json::array();
    arr.push(std::move(ch));
    j.set("choices", std::move(arr));
    return j.dump();
}

Json usage_json(int64_t p, int64_t c, int64_t cached) {
    Json u = Json::object();
    u.set("prompt_tokens", Json::integer(p));
    u.set("completion_tokens", Json::integer(c));
    u.set("total_tokens", Json::integer(p + c));
    if (cached > 0) {   // prefix cache hit (the field name of the OpenAI API)
        Json d = Json::object();
        d.set("cached_tokens", Json::integer(cached));
        u.set("prompt_tokens_details", std::move(d));
    }
    return u;
}

}  // namespace

bool parse_chat_request(const std::string& body, const ProtocolLimits& lim, ChatRequest& out, std::string& err) {
    Json b;
    try {
        b = Json::parse(body);
    } catch (const std::exception& e) {
        err = std::string("request body is not valid JSON: ") + e.what();
        return false;
    }
    if (!b.is_object()) {
        err = "request body must be a JSON object";
        return false;
    }
    out = ChatRequest{};
    out.sp = lim.default_sp;   // A4 hook
    if (const Json* m = b.get("model"); m && m->is_string()) out.model = m->str();
    if (!canonical_messages(b.get("messages") ? *b.get("messages") : Json(), out.tmpl.messages, err)) return false;
    if (!bool_field(b, "stream", out.stream, err)) return false;
    if (const Json* so = b.get("stream_options"); so && so->is_object())
        if (!bool_field(*so, "include_usage", out.include_usage, err)) return false;
    if (!bool_field(b, "ignore_eos", out.ignore_eos, err)) return false;

    int64_t v = 0;
    bool has = false;
    if (!int_field(b, "n", 1, 1, v, has, err)) return false;
    out.max_tokens = lim.default_max_tokens;
    if (!int_field(b, "max_completion_tokens", 1, 1 << 30, v, has, err)) return false;
    if (has) out.max_tokens = static_cast<int>(v);
    if (!int_field(b, "max_tokens", 1, 1 << 30, v, has, err)) return false;
    if (has) out.max_tokens = static_cast<int>(v);

    double d = 0.0;
    d = out.sp.temperature;
    if (!number_field(b, "temperature", 0.0, 2.0, d, err)) return false;
    out.sp.temperature = static_cast<float>(d);
    d = out.sp.top_p;
    if (!number_field(b, "top_p", 1e-9, 1.0, d, err)) return false;
    out.sp.top_p = static_cast<float>(d);
    d = out.sp.min_p;
    if (!number_field(b, "min_p", 0.0, 1.0, d, err)) return false;
    out.sp.min_p = static_cast<float>(d);
    d = out.sp.presence_penalty;
    if (!number_field(b, "presence_penalty", -2.0, 2.0, d, err)) return false;
    out.sp.presence_penalty = static_cast<float>(d);
    d = out.sp.frequency_penalty;
    if (!number_field(b, "frequency_penalty", -2.0, 2.0, d, err)) return false;
    out.sp.frequency_penalty = static_cast<float>(d);
    d = out.sp.repetition_penalty;
    if (!number_field(b, "repetition_penalty", 1e-3, 10.0, d, err)) return false;
    out.sp.repetition_penalty = static_cast<float>(d);
    if (!int_field(b, "top_k", -1, 1 << 30, v, has, err)) return false;
    if (has) out.sp.top_k = v < 0 ? 0 : static_cast<int>(v);
    if (const Json* s = b.get("seed"); s && !s->is_null()) {
        if (!s->is_int()) {
            err = "'seed' must be an integer";
            return false;
        }
        out.sp.seed = static_cast<uint64_t>(s->as_int());
    } else if (lim.random_seed) {
        out.sp.seed = draw_request_seed();   // A6: no seed field: a new random seed (review R7-N2)
    }

    if (const Json* s = b.get("stop"); s && !s->is_null()) {
        if (s->is_string()) {
            out.stop.push_back(s->str());
        } else if (s->is_array()) {
            for (const Json& x : s->items()) {
                if (!x.is_string()) {
                    err = "'stop' must be a string or an array of strings";
                    return false;
                }
                out.stop.push_back(x.str());
            }
        } else {
            err = "'stop' must be a string or an array of strings";
            return false;
        }
        if (static_cast<int>(out.stop.size()) > lim.max_stop_strings) {
            err = "too many stop strings";
            return false;
        }
    }

    if (const Json* t = b.get("tools"); t && !t->is_null()) {
        if (!t->is_array()) {
            err = "'tools' must be an array";
            return false;
        }
        out.tmpl.tools = *t;
    }
    if (const Json* r = b.get("reasoning_effort"); r && !r->is_null()) out.tmpl.reasoning_effort = *r;
    if (const Json* k = b.get("chat_template_kwargs"); k && k->is_object())
        if (const Json* r = k->get("reasoning_effort"); r && !r->is_null()) out.tmpl.reasoning_effort = *r;
    return true;
}

std::string sse_frame(const std::string& json) { return "data: " + json + "\n\n"; }

std::string chunk_role(const ResponseIds& ids) {
    Json d = Json::object();
    d.set("role", Json::string("assistant"));
    d.set("content", Json::string(""));
    return choice_chunk(ids, std::move(d), Json());
}

std::string chunk_delta(const ResponseIds& ids, const OutputDelta& od, int tool_index_base) {
    Json d = Json::object();
    if (!od.reasoning.empty()) d.set("reasoning_content", Json::string(od.reasoning));
    if (!od.content.empty()) d.set("content", Json::string(od.content));
    if (!od.tool_calls.empty()) d.set("tool_calls", tool_calls_json(od.tool_calls, tool_index_base, true));
    return choice_chunk(ids, std::move(d), Json());
}

std::string chunk_finish(const ResponseIds& ids, const std::string& finish_reason) {
    return choice_chunk(ids, Json::object(), Json::string(finish_reason));
}

std::string chunk_usage(const ResponseIds& ids, int64_t p, int64_t c, int64_t cached) {
    Json j = base(ids, "chat.completion.chunk");
    j.set("choices", Json::array());
    j.set("usage", usage_json(p, c, cached));
    return j.dump();
}

std::string error_json(const std::string& message, const std::string& type, int code) {
    Json e = Json::object();
    e.set("message", Json::string(message));
    e.set("type", Json::string(type));
    e.set("code", Json::integer(code));
    Json j = Json::object();
    j.set("error", std::move(e));
    return j.dump();
}

std::string completion_json(const ResponseIds& ids, const OutputDelta& all, const std::string& finish_reason,
                            int64_t prompt_tokens, int64_t completion_tokens, int64_t cached_tokens) {
    Json j = base(ids, "chat.completion");
    Json msg = Json::object();
    msg.set("role", Json::string("assistant"));
    msg.set("content", all.content.empty() && !all.tool_calls.empty() ? Json() : Json::string(all.content));
    if (!all.reasoning.empty()) msg.set("reasoning_content", Json::string(all.reasoning));
    if (!all.tool_calls.empty()) msg.set("tool_calls", tool_calls_json(all.tool_calls, 0, false));
    Json ch = Json::object();
    ch.set("index", Json::integer(0));
    ch.set("message", std::move(msg));
    ch.set("logprobs", Json());
    ch.set("finish_reason", Json::string(finish_reason));
    Json arr = Json::array();
    arr.push(std::move(ch));
    j.set("choices", std::move(arr));
    j.set("usage", usage_json(prompt_tokens, completion_tokens, cached_tokens));
    return j.dump();
}

}  // namespace mx
