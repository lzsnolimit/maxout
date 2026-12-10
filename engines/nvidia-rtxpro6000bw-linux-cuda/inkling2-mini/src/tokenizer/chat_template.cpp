#include "tokenizer/chat_template.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace mx {

namespace {

struct TemplateError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[noreturn]] void raise(const std::string& msg) { throw TemplateError(msg); }

// Jinja "x is defined and x": present and truthy.
bool def_truthy(const Json* v) { return v != nullptr && v->truthy(); }

const char* role_token(const std::string& role) {
    if (role == "user") return "<|message_user|>";
    if (role == "assistant") return "<|message_model|>";
    if (role == "system") return "<|message_system|>";
    if (role == "tool") return "<|message_tool|>";
    return nullptr;
}

// Jinja `~` of a value: strings as they are; other values as Python str() would print them.
std::string jinja_str(const Json& v) {
    switch (v.type()) {
        case Json::Type::String: return v.str();
        case Json::Type::Null: return "None";
        case Json::Type::Bool: return v.as_bool() ? "True" : "False";
        default: return v.dump();
    }
}

double effort_number(const Json& eff) {
    // {%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
    if (eff.is_null()) return 0.9;
    double num = 0.0;
    if (eff.is_string()) {
        // {%- set key = eff | trim -%}  (Python str.strip(): white space at both ends)
        std::string key = eff.str();
        auto sp = [](unsigned char c) { return std::isspace(c) != 0; };
        while (!key.empty() && sp(static_cast<unsigned char>(key.back()))) key.pop_back();
        size_t b = 0;
        while (b < key.size() && sp(static_cast<unsigned char>(key[b]))) ++b;
        key.erase(0, b);
        static const std::pair<const char*, double> kMap[] = {{"none", 0.0}, {"minimal", 0.1}, {"low", 0.2},
                                                               {"medium", 0.7}, {"high", 0.9}, {"xhigh", 0.99},
                                                               {"max", 0.99}};
        bool found = false;
        for (const auto& kv : kMap)
            if (key == kv.first) { num = kv.second; found = true; }
        if (!found) raise("Unknown reasoning_effort: " + eff.str());
    } else if (eff.is_number()) {
        num = eff.as_double();  // {%- set num = eff | float -%}
    } else if (eff.is_bool()) {
        num = eff.as_bool() ? 1.0 : 0.0;
    } else {
        raise("reasoning_effort must be in [0.0, 0.99]");
    }
    if (num < 0.0 || num > 0.99) raise("reasoning_effort must be in [0.0, 0.99]");
    return num;
}

void emit_effort(std::string& out, double num) {
    out += "<|message_system|><|content_text|>Thinking effort level: ";
    out += effort_text(num);
    out += "<|end_message|>";
}

void emit_tools(std::string& out, const Json& tools) {
    // {%- if tools -%} ... tool_state.specs | tojson(sort_keys=true, separators=(",", ":"))
    if (!tools.truthy()) return;
    if (!tools.is_array()) raise("tools must be a list");
    Json specs = Json::array();
    for (const Json& tool : tools.items()) {
        if (!tool.is_object()) raise("a tool must be an object");
        const Json* f = tool.get("function");
        const Json& fn = f ? *f : tool;
        if (!fn.is_object()) raise("tool function must be an object");
        const Json* name = fn.get("name");
        if (!name) raise("tool function has no name");
        const Json* desc = fn.get("description");
        const Json* params = fn.get("parameters");
        const Json* type = tool.get("type");
        Json spec = Json::object();
        spec.set("description", def_truthy(desc) ? *desc : Json::string(""));
        spec.set("name", *name);
        spec.set("parameters", def_truthy(params) ? *params : Json::object());
        spec.set("type", def_truthy(type) ? *type : Json::string("function"));
        specs.push(std::move(spec));
    }
    out += "<|message_system|>tool_declare<|content_xml|>";
    out += specs.dump(/*sort_keys=*/true);
    out += "<|end_message|>";
}

std::string header_for(const Json& messages, const Json& msg, const std::string& role) {
    std::string h = role_token(role);
    const Json* name = msg.get("name");
    if (role == "tool") {
        const Json* tcid = msg.get("tool_call_id");
        if (def_truthy(name)) {
            h += jinja_str(*name);
        } else if (def_truthy(tcid)) {
            // Every assistant tool call with this id adds its function name (template loop, no break).
            for (const Json& prev : messages.items()) {
                const Json* pr = prev.get("role");
                const Json* ptc = prev.get("tool_calls");
                if (!pr || !pr->is_string() || pr->str() != "assistant" || !def_truthy(ptc) || !ptc->is_array()) continue;
                for (const Json& tc : ptc->items()) {
                    const Json* id = tc.get("id");
                    const Json* fn = tc.get("function");
                    const Json* fname = fn ? fn->get("name") : nullptr;
                    if (id && fname && id->type() == tcid->type() && id->dump() == tcid->dump()) h += jinja_str(*fname);
                }
            }
        }
    } else if (role == "assistant" && def_truthy(name)) {
        h += jinja_str(*name);
    }
    return h;
}

void emit_tool_calls(std::string& out, const Json& msg, const Json& tool_calls) {
    if (!tool_calls.is_array()) raise("tool_calls must be a list");
    const Json* mname = msg.get("name");
    for (const Json& tc : tool_calls.items()) {
        const Json* fn = tc.get("function");
        const Json* fname = fn ? fn->get("name") : nullptr;
        if (!fname || !fname->is_string()) raise("tool call function name must be a string");
        if (def_truthy(mname) && !(mname->is_string() && mname->str() == fname->str()))
            raise("assistant name " + jinja_str(*mname) + " does not match its tool call " + fname->str());
        const Json* a = fn->get("arguments");
        const Json args = def_truthy(a) ? *a : Json::object();
        if (args.is_string()) raise("tool call arguments must be a parsed object, not a JSON string; canonicalize upstream");
        if (!args.is_object()) raise("tool call arguments must be an object");
        out += "<|message_model|>" + fname->str() + "<|content_invoke_tool_json|>";
        out += "{\"name\":" + fname->dump(true) + ",\"args\":";
        out += "{";
        // args | dictsort(case_sensitive=true); key | tojson; value | tojson(separators=(",", ":")) (no sort_keys)
        std::vector<const Json::Member*> ms;
        for (const auto& m : args.members()) ms.push_back(&m);
        std::sort(ms.begin(), ms.end(), [](const Json::Member* x, const Json::Member* y) { return x->first < y->first; });
        for (size_t i = 0; i < ms.size(); ++i) {
            if (i) out += ",";
            Json::write_string(out, ms[i]->first);
            out += ":";
            out += ms[i]->second.dump(false);
        }
        out += "}}<|end_message|>";
    }
}

void emit_content(std::string& out, const std::string& rtok, const std::string& role, const Json* content, bool asst_has_tc_or_rc) {
    // {%- if message.content is string and (message.content or not (assistant and (tool_calls or reasoning_content))) -%}
    if (content && content->is_string()) {
        if (!content->str().empty() || !asst_has_tc_or_rc) out += rtok + "<|content_text|>" + content->str() + "<|end_message|>";
        return;
    }
    // {%- elif message.content -%}
    if (!def_truthy(content)) return;
    if (!content->is_array()) raise("message content must be a string or a list of parts");
    for (const Json& part : content->items()) {
        if (part.is_string()) {
            out += rtok + "<|content_text|>" + part.str() + "<|end_message|>";
            continue;
        }
        if (!part.is_object()) raise("a content part must be a string or an object");
        const Json* type = part.get("type");
        const std::string t = type ? jinja_str(*type) : "";
        if (!type || t == "text" || t == "input_text") {
            const Json* text = part.get("text");
            out += rtok + "<|content_text|>" + ((text && text->is_string()) ? text->str() : std::string()) + "<|end_message|>";
        } else if (t == "image" || t == "input_image" || t == "image_url") {
            if (role != "user" && role != "tool") raise("Image content is only supported for user and tool messages");
            out += rtok + "<|content_image|><|unused_200054|><|end_message|>";
        } else if (t == "audio" || t == "input_audio" || t == "audio_url") {
            raise("Inkling 2 does not accept audio input");
        } else {
            raise("Unsupported content part type: " + t);
        }
    }
}

}  // namespace

std::string effort_text(double num) {
    // {%- if num == 0.0 -%}0{%- else -%}{{ num }}{%- endif -%}
    if (num == 0.0) return "0";
    return Json::python_float(num);
}

bool render_chat_template(const ChatTemplateInput& in, std::string& out, std::string* err) {
    out.clear();
    try {
        if (!in.messages.is_array()) raise("messages must be a list");
        emit_tools(out, in.tools);
        bool effort_emitted = false;
        double effort = -1.0;  // evaluated when it is first emitted (as the macro is)
        for (const Json& msg : in.messages.items()) {
            if (!msg.is_object()) raise("a message must be an object");
            const Json* r = msg.get("role");
            const std::string role = r ? jinja_str(*r) : "";
            if (!r || !role_token(role)) raise("Unknown message role: " + role);
            if (!effort_emitted && role != "system") {
                if (effort < 0.0) effort = effort_number(in.reasoning_effort);
                emit_effort(out, effort);
                effort_emitted = true;
            }
            const std::string rtok = header_for(in.messages, msg, role);
            const Json* rc = msg.get("reasoning_content");
            const Json* tcs = msg.get("tool_calls");
            const bool asst = role == "assistant";
            if (asst && def_truthy(rc)) out += rtok + "<|content_thinking|>" + jinja_str(*rc) + "<|end_message|>";
            emit_content(out, rtok, role, msg.get("content"), asst && (def_truthy(tcs) || def_truthy(rc)));
            if (asst && def_truthy(tcs)) emit_tool_calls(out, msg, *tcs);
            if (asst) out += "<|content_model_end_sampling|>";
        }
        if (!effort_emitted) emit_effort(out, effort_number(in.reasoning_effort));
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        out.clear();
        return false;
    }
}

}  // namespace mx
