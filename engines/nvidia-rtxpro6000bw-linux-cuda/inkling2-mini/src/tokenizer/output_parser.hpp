// Generated tokens -> OpenAI deltas (content, reasoning_content, tool calls), with stop strings and UTF-8
// hold-back. The channel rules follow `response_template` of tokenizer_config.json (commit fcd43a42):
//   reasoning_content: (<|message_model|>[^<]*)? <|content_thinking|> ... <|end_message|>
//   content:           (<|message_model|>[^<]*)? <|content_text|> | <|content_tool_error|> | <|content_invoke_tool_text|> ... <|end_message|>
//   tool_calls:        (<|message_model|>[^<]*)? <|content_invoke_tool_json|> {"name":..,"args":{..}} <|end_message|>
// "<|content_model_end_sampling|>" is the end of the answer (eos). Text outside any channel counts as content.
// Other special tokens give no text. Header only.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "server/json.hpp"

namespace mx {

struct SpecialIds {
    int32_t message_model = 200001;
    int32_t content_text = 200004;
    int32_t eos = 200006;  // <|content_model_end_sampling|>
    int32_t content_thinking = 200008;
    int32_t end_message = 200010;
    int32_t content_tool_error = 200022;
    int32_t content_invoke_tool_json = 200049;
    int32_t content_invoke_tool_text = 200057;
};

// Length of the longest prefix of `s` that does not end inside an incomplete UTF-8 sequence (the tail that can
// still be completed by later bytes is held back).
inline size_t utf8_safe_prefix(const std::string& s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        const unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0) == 0x80) continue;  // continuation byte: look further back
        size_t need = 1;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        return need > back ? n - back : n;
    }
    return n;
}

// Replaces bytes that are not valid UTF-8 with U+FFFD, so that the JSON text stays valid.
inline std::string utf8_sanitize(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t need = 0;
        uint32_t minv = 0;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) { need = 2; minv = 0x80; }
        else if ((c & 0xF0) == 0xE0) { need = 3; minv = 0x800; }
        else if ((c & 0xF8) == 0xF0) { need = 4; minv = 0x10000; }
        bool ok = need > 0 && i + need <= s.size();
        uint32_t cp = need == 1 ? c : (c & (0x7F >> need));
        for (size_t k = 1; ok && k < need; ++k) {
            const unsigned char d = static_cast<unsigned char>(s[i + k]);
            if ((d & 0xC0) != 0x80) ok = false;
            cp = (cp << 6) | (d & 0x3F);
        }
        if (ok && need > 1 && (cp < minv || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))) ok = false;
        if (ok) {
            o.append(s, i, need);
            i += need;
        } else {
            o += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return o;
}

struct ToolCallOut {
    std::string id;
    std::string name;
    std::string arguments;  // JSON text of the args object
};

struct OutputDelta {
    std::string content;
    std::string reasoning;
    std::vector<ToolCallOut> tool_calls;
    bool empty() const { return content.empty() && reasoning.empty() && tool_calls.empty(); }
};

class OutputParser {
public:
    enum class Channel { None, Header, Reasoning, Content, ToolJson };
    using DecodeFn = std::function<std::string(int32_t)>;      // bytes of a text token
    using SpecialFn = std::function<bool(int32_t)>;            // true for a special token

    OutputParser(SpecialIds ids, DecodeFn decode, SpecialFn is_special, std::vector<std::string> stops, bool ignore_eos)
        : ids_(ids), decode_(std::move(decode)), is_special_(std::move(is_special)), stops_(std::move(stops)),
          ignore_eos_(ignore_eos) {
        for (auto it = stops_.begin(); it != stops_.end();)
            it = it->empty() ? stops_.erase(it) : it + 1;
    }

    // Feeds one generated token. Returns true when generation must end here (eos or a stop string).
    bool push(int32_t tok, OutputDelta& d) {
        if (done_) return true;
        if (tok == ids_.eos) {
            if (ignore_eos_) return false;
            flush_all(d);
            done_ = true;
            stop_kind_ = StopKind::Eos;
            return true;
        }
        if (tok == ids_.message_model) { close_channel(d); ch_ = Channel::Header; return false; }
        if (tok == ids_.content_thinking) { close_channel(d); ch_ = Channel::Reasoning; return false; }
        if (tok == ids_.content_text || tok == ids_.content_tool_error || tok == ids_.content_invoke_tool_text) {
            close_channel(d);
            ch_ = Channel::Content;
            return false;
        }
        if (tok == ids_.content_invoke_tool_json) { close_channel(d); ch_ = Channel::ToolJson; tool_buf_.clear(); return false; }
        if (tok == ids_.end_message) { close_channel(d); ch_ = Channel::None; return false; }
        if (is_special_ && is_special_(tok)) return false;
        const std::string bytes = decode_(tok);
        switch (ch_) {
            case Channel::Header: return false;  // name after <|message_model|>
            case Channel::ToolJson: tool_buf_ += bytes; return false;
            case Channel::Reasoning: return add_text(reasoning_, bytes, d.reasoning, d);
            case Channel::None:
            case Channel::Content: return add_text(content_, bytes, d.content, d);
        }
        return false;
    }

    // End of generation for another reason (length, cancel): emits the held-back text.
    void finish(OutputDelta& d) {
        if (!done_) flush_all(d);
        done_ = true;
    }

    bool stopped_by_stop_string() const { return stop_kind_ == StopKind::StopString; }
    bool stopped_by_eos() const { return stop_kind_ == StopKind::Eos; }
    Channel channel() const { return ch_; }

private:
    enum class StopKind { None, Eos, StopString };
    SpecialIds ids_;
    DecodeFn decode_;
    SpecialFn is_special_;
    std::vector<std::string> stops_;
    bool ignore_eos_;
    Channel ch_ = Channel::None;
    std::string content_, reasoning_, tool_buf_;  // held-back bytes per channel
    bool done_ = false;
    StopKind stop_kind_ = StopKind::None;
    int tool_count_ = 0;

    // Appends bytes to the held-back text of a channel, emits what is safe, and checks the stop strings.
    bool add_text(std::string& held, const std::string& bytes, std::string& out, OutputDelta& d) {
        held += bytes;
        size_t cut = std::string::npos;
        for (const auto& s : stops_) {
            const size_t p = held.find(s);
            if (p != std::string::npos && p < cut) cut = p;
        }
        if (cut != std::string::npos) {
            out += utf8_sanitize(held.substr(0, cut));
            held.clear();
            flush_all(d);
            done_ = true;
            stop_kind_ = StopKind::StopString;
            return true;
        }
        // Keep the longest tail that can be the start of a stop string, and an incomplete UTF-8 tail.
        size_t keep = 0;
        for (const auto& s : stops_)
            for (size_t k = std::min(s.size() - 1, held.size()); k > keep; --k)
                if (held.compare(held.size() - k, k, s, 0, k) == 0) { keep = k; break; }
        size_t emit = held.size() - keep;
        emit = std::min(emit, utf8_safe_prefix(held));
        out += utf8_sanitize(held.substr(0, emit));
        held.erase(0, emit);
        return false;
    }

    void close_channel(OutputDelta& d) {
        if (ch_ == Channel::ToolJson) {
            ToolCallOut tc;
            bool ok = false;
            try {
                const Json j = Json::parse(tool_buf_);
                const Json* name = j.get("name");
                const Json* args = j.get("args");
                if (name && name->is_string()) {
                    tc.name = name->str();
                    tc.arguments = args ? args->dump() : "{}";
                    ok = true;
                }
            } catch (const std::exception&) {
            }
            if (ok) {
                tc.id = "call_" + std::to_string(tool_count_++);
                d.tool_calls.push_back(std::move(tc));
            } else if (!tool_buf_.empty()) {
                d.content += utf8_sanitize(tool_buf_);  // not a valid call: give the text as content
            }
            tool_buf_.clear();
        }
    }

    void flush_all(OutputDelta& d) {
        close_channel(d);
        d.content += utf8_sanitize(content_);
        d.reasoning += utf8_sanitize(reasoning_);
        content_.clear();
        reasoning_.clear();
    }
};

}  // namespace mx
