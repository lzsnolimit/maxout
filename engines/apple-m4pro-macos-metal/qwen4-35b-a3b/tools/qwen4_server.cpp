#include "cache/metal_backend.hpp"
#include "cache/qwen4_kv_pool.hpp"
#include "core/json_lite.hpp"
#include "core/qwen4_config.hpp"
#include "core/qwen4_hlo_config.hpp"
#include "core/sampling.hpp"
#include "engine/qwen4_runner.hpp"
#include "format/mlx_safetensors_loader.hpp"
#include "tokenizer/qwen4_tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace qwen4;

namespace {

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true);
}

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

int64_t unix_sec() {
    using clock = std::chrono::system_clock;
    return std::chrono::duration_cast<std::chrono::seconds>(clock::now().time_since_epoch()).count();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string json_serialize(const JsonValue& v) {
    switch (v.type) {
        case JsonValue::Type::kNull: return "null";
        case JsonValue::Type::kBool: return v.bval ? "true" : "false";
        case JsonValue::Type::kNumber: {
            if (v.is_int) return std::to_string(v.ival);
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.nval);
            return buf;
        }
        case JsonValue::Type::kString: return "\"" + json_escape(v.sval) + "\"";
        case JsonValue::Type::kArray: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i > 0) out += ",";
                out += json_serialize(v.arr[i]);
            }
            out += "]";
            return out;
        }
        case JsonValue::Type::kObject: {
            std::string out = "{";
            bool first = true;
            for (const auto& [k, val] : v.obj) {
                if (!first) out += ",";
                first = false;
                out += "\"" + json_escape(k) + "\":" + json_serialize(val);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}

// Split complete UTF-8 prefix from trailing incomplete multi-byte sequence so SSE never emits broken UTF-8.
size_t valid_utf8_prefix_len(const std::string& s) {
    const size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
    while (i > 0 && (n - i) < 4 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) {
        --i;
    }
    if (i == 0) return n;
    const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t expected = 1;
    if ((lead & 0x80) == 0x00) expected = 1;
    else if ((lead & 0xE0) == 0xC0) expected = 2;
    else if ((lead & 0xF0) == 0xE0) expected = 3;
    else if ((lead & 0xF8) == 0xF0) expected = 4;
    else return n;
    const size_t have = n - (i - 1);
    return (have < expected) ? (i - 1) : n;
}

// Trim a byte count down to a valid UTF-8 character boundary.
size_t clamp_utf8_boundary(const std::string& s, size_t max_bytes) {
    if (max_bytes >= s.size()) return s.size();
    size_t n = max_bytes;
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) {
        --n;
    }
    return n;
}

bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::send(fd, data + off, len - off, 0);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

std::string format_http_json(int status, const char* reason, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    return oss.str();
}

void send_http_json(int fd, int status, const char* reason, const std::string& body) {
    (void)send_str(fd, format_http_json(status, reason, body));
}

std::string format_sse_headers() {
    return "HTTP/1.1 200 OK\r\n"
           "Content-Type: text/event-stream\r\n"
           "Cache-Control: no-cache\r\n"
           "Connection: close\r\n"
           "X-Accel-Buffering: no\r\n\r\n";
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(int fd, HttpRequest& out) {
    std::string buf;
    buf.reserve(4096);
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    constexpr size_t kMaxHeader = 64 * 1024;
    constexpr size_t kMaxBody = 64 * 1024 * 1024;  // 64 MiB for 128K-token long-context prompts!

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > kMaxHeader && hdr_end == std::string::npos) return false;
    }

    const std::string hdr = buf.substr(0, hdr_end);
    size_t line_end = hdr.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? hdr : hdr.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        if (!(iss >> out.method >> out.path)) return false;
        size_t qpos = out.path.find('?');
        if (qpos != std::string::npos) out.path = out.path.substr(0, qpos);
    }

    size_t content_length = 0;
    bool has_content_length = false;
    bool is_chunked = false;
    size_t pos = (line_end == std::string::npos) ? hdr.size() : (line_end + 2);
    while (pos < hdr.size()) {
        size_t next = hdr.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? hdr.substr(pos) : hdr.substr(pos, next - pos);
        pos = (next == std::string::npos) ? hdr.size() : (next + 2);
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = line.substr(0, colon);
        for (char& c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        std::string val = line.substr(colon + 1);
        if (key == "content-length") {
            content_length = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
            has_content_length = true;
        } else if (key == "transfer-encoding") {
            for (char& c : val) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (val.find("chunked") != std::string::npos) is_chunked = true;
        }
    }
    if (content_length > kMaxBody) return false;

    const size_t body_start = hdr_end + 4;
    if (is_chunked) {
        std::string raw = buf.substr(body_start);
        out.body.clear();
        size_t cur = 0;
        while (true) {
            size_t crlf = raw.find("\r\n", cur);
            while (crlf == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, static_cast<size_t>(n));
                if (raw.size() > kMaxBody) return false;
                crlf = raw.find("\r\n", cur);
            }
            std::string sz_str = raw.substr(cur, crlf - cur);
            size_t semi = sz_str.find(';');
            if (semi != std::string::npos) sz_str.resize(semi);
            size_t chunk_sz = static_cast<size_t>(std::strtoull(sz_str.c_str(), nullptr, 16));
            cur = crlf + 2;
            if (chunk_sz == 0) break;
            if (out.body.size() + chunk_sz > kMaxBody) return false;
            while (raw.size() < cur + chunk_sz + 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, static_cast<size_t>(n));
                if (raw.size() > kMaxBody + 65536) return false;
            }
            out.body.append(raw, cur, chunk_sz);
            cur += chunk_sz + 2;
        }
        return true;
    }

    if (!has_content_length) {
        out.body.clear();
        return true;
    }
    out.body = buf.substr(body_start);
    while (out.body.size() < content_length) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        out.body.append(tmp, static_cast<size_t>(n));
    }
    if (out.body.size() > content_length) out.body.resize(content_length);
    return true;
}

using ToolParamTypeMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::vector<ParsedToolCall> tool_calls;
};

std::string trim_ascii_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string extract_text_content(const JsonValue* v) {
    if (!v) return {};
    if (v->is_string()) return v->as_string();
    if (v->is_array()) {
        std::string out;
        for (const auto& item : v->arr) {
            if (item.is_object()) {
                if (const auto* t = item.get("text"); t && t->is_string()) {
                    out += t->as_string();
                }
            } else if (item.is_string()) {
                out += item.as_string();
            }
        }
        return out;
    }
    return {};
}

// Reorder consecutive tool messages to match the preceding assistant's tool_calls order by tool_call_id
// (matching Qwen4ChatEncoder._reorder_tool_results in encoding_qwen4.py).
std::vector<ChatMessage> normalize_qwen4_messages(const std::vector<ChatMessage>& raw_msgs) {
    std::vector<ChatMessage> msgs = raw_msgs;
    for (auto& m : msgs) {
        if (m.role == "developer") m.role = "system";
        if (m.role.empty()) m.role = "user";
    }

    std::vector<ChatMessage> out;
    out.reserve(msgs.size());
    std::unordered_map<std::string, size_t> id_pos;
    size_t i = 0;
    const size_t n = msgs.size();
    while (i < n) {
        if (msgs[i].role == "assistant") {
            id_pos.clear();
            for (size_t pos = 0; pos < msgs[i].tool_calls.size(); ++pos) {
                const auto& cid = msgs[i].tool_calls[pos].id;
                if (!cid.empty() && id_pos.find(cid) == id_pos.end()) {
                    id_pos[cid] = pos;
                }
            }
            out.push_back(msgs[i++]);
            continue;
        }
        if (msgs[i].role != "tool") {
            out.push_back(msgs[i++]);
            continue;
        }
        struct ToolEntry {
            size_t order;
            size_t orig;
            const ChatMessage* msg;
        };
        std::vector<ToolEntry> run;
        bool unresolved = false;
        size_t off = 0;
        while (i < n && msgs[i].role == "tool") {
            auto it = msgs[i].tool_call_id.empty() ? id_pos.end() : id_pos.find(msgs[i].tool_call_id);
            if (it == id_pos.end()) {
                unresolved = true;
                run.push_back({off, off, &msgs[i]});
            } else {
                run.push_back({it->second, off, &msgs[i]});
            }
            ++off;
            ++i;
        }
        if (!unresolved) {
            std::sort(run.begin(), run.end(), [](const ToolEntry& a, const ToolEntry& b) {
                return (a.order != b.order) ? (a.order < b.order) : (a.orig < b.orig);
            });
        }
        for (const auto& te : run) out.push_back(*te.msg);
    }
    return out;
}

// Render one assistant tool call into Qwen4's native XML-ish format (encoding_qwen4.py:_tool_call_segments).
std::string render_qwen4_tool_call_body(const ParsedToolCall& tc) {
    std::string body = "<function=" + tc.name + ">\n";
    std::string args_s = trim_ascii_ws(tc.arguments_json);
    if (!args_s.empty()) {
        JsonValue jargs;
        if (parse_json(args_s, jargs, nullptr) && jargs.is_object()) {
            for (const auto& [k, v] : jargs.obj) {
                body += "<parameter=" + k + ">\n";
                body += v.is_string() ? v.as_string() : json_serialize(v);
                body += "\n</parameter>\n";
            }
        } else {
            body += "<parameter=>\n" + args_s + "\n</parameter>\n";
        }
    }
    body += "</function>\n";
    return body;
}

// Encode OpenAI/Anthropic multi-turn conversation + optional Qwen4 tools into Qwen4 token IDs
// matching Qwen4ChatEncoder (encoding_qwen4.py) exactly.
// If `out_turn_boundaries` is non-null, appends token counts after each completed message turn.
std::vector<int32_t> encode_messages_qwen4(const Qwen4Tokenizer& tok,
                                           const std::vector<ChatMessage>& raw_msgs,
                                           const std::vector<std::string>& tool_defs_json,
                                           bool enable_thinking,
                                           const std::string& reasoning_effort,
                                           std::vector<int>* out_turn_boundaries = nullptr) {
    std::vector<int32_t> ids;
    auto push_seg = [&](const std::string& s, bool allow_sp) {
        if (s.empty()) return;
        auto v = tok.encode(s, allow_sp);
        ids.insert(ids.end(), v.begin(), v.end());
    };

    std::vector<ChatMessage> msgs = normalize_qwen4_messages(raw_msgs);
    const std::string eff = reasoning_effort.empty() ? (enable_thinking ? "high" : "off") : reasoning_effort;

    // Leading reasoning-effort system turn (encoding_qwen4.py:276-288).
    // When tools are present, tools attach to this leading system turn (index 0).
    {
        ChatMessage effort_msg;
        effort_msg.role = "system";
        effort_msg.content = "Reasoning effort is set to " + eff + ".";
        msgs.insert(msgs.begin(), std::move(effort_msg));
    }

    auto render_tools_block = [&]() {
        push_seg("# Tools\n\n"
                 "You may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n"
                 "<tools>\n",
                 true);
        for (const auto& td : tool_defs_json) {
            push_seg(td, false);
            push_seg("\n", true);
        }
        push_seg("</tools>\n\nIf you choose to call a function, use exactly this format:\n", true);
        push_seg("<tool_call>\n", true);
        push_seg("<function={function-name}>\n"
                 "<parameter={parameter-name}>\n"
                 "{parameter-value}\n"
                 "</parameter>\n"
                 "</function>\n",
                 false);
        push_seg("</tool_call>", true);
    };

    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (m.role == "system") {
            push_seg("<|im_start|>system\n", true);
            push_seg(m.content, false);
            if (i == 0 && !tool_defs_json.empty()) {
                if (!m.content.empty()) push_seg("\n\n", true);
                render_tools_block();
            }
            push_seg("<|im_end|>\n", true);
        } else if (m.role == "user") {
            push_seg("<|im_start|>user\n", true);
            push_seg(m.content, false);
            push_seg("<|im_end|>\n", true);
        } else if (m.role == "tool") {
            // Qwen4 uses dedicated <|im_start|>tool\n...\n<|im_end|>\n turns (no <tool_response>).
            push_seg("<|im_start|>tool\n", true);
            push_seg(m.content, false);
            push_seg("\n<|im_end|>\n", true);
        } else if (m.role == "assistant") {
            push_seg("<|im_start|>assistant\n", true);
            const std::string r_trim = trim_ascii_ws(m.reasoning_content);
            push_seg("<think>", true);
            if (!r_trim.empty()) push_seg(r_trim, false);
            push_seg("</think>", true);
            const std::string c_trim = trim_ascii_ws(m.content);
            if (!c_trim.empty()) push_seg(c_trim, false);
            for (const auto& tc : m.tool_calls) {
                push_seg("<tool_call>\n", true);
                push_seg(render_qwen4_tool_call_body(tc), false);
                push_seg("</tool_call>", true);
            }
            push_seg("<|im_end|>", true);
            push_seg("\n", true);
        } else {
            push_seg("<|im_start|>" + m.role + "\n", true);
            push_seg(m.content, false);
            push_seg("<|im_end|>\n", true);
        }
        if (out_turn_boundaries) {
            out_turn_boundaries->push_back(static_cast<int>(ids.size()));
        }
    }

    push_seg("<|im_start|>assistant\n", true);
    push_seg("<think>", true);
    if (!enable_thinking) {
        push_seg("</think>", true);
    }
    return ids;
}

// Parse <think>...</think> and Qwen4 XML <tool_call><function=...><parameter=...>...</function></tool_call>
// (with JSON fallback) from assistant text for OpenAI responses.
struct ParsedAssistantOutput {
    std::string reasoning;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
};

bool parse_qwen4_xml_tool_call(const std::string& inner,
                               const ToolParamTypeMap& param_types,
                               std::string& out_name,
                               std::string& out_args_json) {
    size_t fn_pos = inner.find("<function=");
    if (fn_pos == std::string::npos) return false;
    size_t fn_gt = inner.find('>', fn_pos + 10);
    if (fn_gt == std::string::npos) return false;
    out_name = trim_ascii_ws(inner.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
    if (out_name.empty()) return false;

    size_t body_start = fn_gt + 1;
    if (body_start < inner.size() && inner[body_start] == '\r') ++body_start;
    if (body_start < inner.size() && inner[body_start] == '\n') ++body_start;

    size_t fn_end = inner.rfind("</function>");
    const size_t body_end = (fn_end != std::string::npos && fn_end >= body_start) ? fn_end : inner.size();
    const std::string body = inner.substr(body_start, body_end - body_start);

    const std::unordered_map<std::string, std::string>* fn_schema = nullptr;
    if (auto it = param_types.find(out_name); it != param_types.end()) {
        fn_schema = &it->second;
    }

    // Parse all <parameter=KEY>\nVALUE\n</parameter> entries in order.
    std::vector<std::pair<std::string, std::string>> params;
    size_t cur = 0;
    while (cur < body.size()) {
        size_t p_open = body.find("<parameter=", cur);
        if (p_open == std::string::npos) break;
        size_t p_gt = body.find('>', p_open + 11);
        if (p_gt == std::string::npos) break;
        std::string key = trim_ascii_ws(body.substr(p_open + 11, p_gt - (p_open + 11)));

        size_t val_start = p_gt + 1;
        if (val_start < body.size() && body[val_start] == '\r') ++val_start;
        if (val_start < body.size() && body[val_start] == '\n') ++val_start;

        // Prefer a </parameter> immediately followed by whitespace + (<parameter= or end-of-body)
        // so literal "</parameter>" inside file contents does not prematurely terminate the value!
        size_t p_close = std::string::npos;
        size_t search = val_start;
        while (true) {
            size_t cand = body.find("</parameter>", search);
            if (cand == std::string::npos) break;
            if (p_close == std::string::npos) p_close = cand;
            size_t after = cand + 12;
            while (after < body.size() && (body[after] == ' ' || body[after] == '\t' ||
                                           body[after] == '\r' || body[after] == '\n')) {
                ++after;
            }
            if (after >= body.size() || body.compare(after, 11, "<parameter=") == 0) {
                p_close = cand;
                break;
            }
            search = cand + 12;
        }
        if (p_close == std::string::npos) break;

        size_t val_end = p_close;
        if (val_end > val_start && body[val_end - 1] == '\n') --val_end;
        if (val_end > val_start && body[val_end - 1] == '\r') --val_end;
        std::string val = body.substr(val_start, val_end - val_start);

        if (!key.empty()) {
            params.emplace_back(std::move(key), std::move(val));
        }
        cur = p_close + 12;
    }

    // Serialize parameters as a JSON object string.
    std::string j = "{";
    for (size_t i = 0; i < params.size(); ++i) {
        if (i > 0) j += ",";
        const std::string& k = params[i].first;
        const std::string& v = params[i].second;
        j += "\"" + json_escape(k) + "\":";

        bool force_string = false;
        if (fn_schema) {
            auto pit = fn_schema->find(k);
            if (pit != fn_schema->end() && pit->second == "string") {
                force_string = true;
            }
        }
        if (force_string) {
            j += "\"" + json_escape(v) + "\"";
        } else {
            JsonValue jv;
            if (!v.empty() && parse_json(v, jv, nullptr)) {
                j += json_serialize(jv);
            } else {
                j += "\"" + json_escape(v) + "\"";
            }
        }
    }
    j += "}";
    out_args_json = std::move(j);
    return true;
}

ParsedAssistantOutput parse_assistant_output(const std::string& raw,
                                             bool thinking_opened,
                                             uint64_t req_id,
                                             const ToolParamTypeMap& param_types) {
    ParsedAssistantOutput out;
    std::string rest = raw;

    // 1. Extract thinking block
    if (thinking_opened) {
        size_t end_th = rest.find("</think>");
        if (end_th != std::string::npos) {
            out.reasoning = rest.substr(0, end_th);
            rest = rest.substr(end_th + 8);
            while (!rest.empty() && (rest[0] == '\n' || rest[0] == '\r')) rest.erase(0, 1);
        } else {
            out.reasoning = rest;
            rest.clear();
        }
    } else {
        size_t beg_th = rest.find("<think>");
        size_t end_th = rest.find("</think>");
        if (beg_th != std::string::npos && end_th != std::string::npos && end_th > beg_th) {
            out.reasoning = rest.substr(beg_th + 7, end_th - (beg_th + 7));
            rest = rest.substr(0, beg_th) + rest.substr(end_th + 8);
            while (!rest.empty() && (rest[0] == '\n' || rest[0] == '\r')) rest.erase(0, 1);
        }
    }

    // 2. Extract <tool_call>...</tool_call> blocks (Qwen4 XML primary, JSON fallback)
    size_t pos = 0;
    int tc_idx = 0;
    while (true) {
        size_t b = rest.find("<tool_call>", pos);
        if (b == std::string::npos) {
            out.content += rest.substr(pos);
            break;
        }
        out.content += rest.substr(pos, b - pos);
        size_t e = rest.find("</tool_call>", b + 11);
        if (e == std::string::npos) {
            out.content += rest.substr(b);
            break;
        }
        std::string inner = rest.substr(b + 11, e - (b + 11));
        std::string tc_name, tc_args;
        if (parse_qwen4_xml_tool_call(inner, param_types, tc_name, tc_args)) {
            ParsedToolCall tc;
            tc.id = "call_" + std::to_string(req_id) + "_" + std::to_string(tc_idx++);
            tc.name = std::move(tc_name);
            tc.arguments_json = std::move(tc_args);
            out.tool_calls.push_back(std::move(tc));
        } else {
            JsonValue jtc;
            if (parse_json(inner, jtc, nullptr) && jtc.is_object()) {
                if (const auto* nv = jtc.get("name"); nv && nv->is_string()) {
                    ParsedToolCall tc;
                    tc.id = "call_" + std::to_string(req_id) + "_" + std::to_string(tc_idx++);
                    tc.name = nv->as_string();
                    if (const auto* av = jtc.get("arguments")) {
                        tc.arguments_json = av->is_string() ? av->as_string() : json_serialize(*av);
                    } else {
                        tc.arguments_json = "{}";
                    }
                    out.tool_calls.push_back(std::move(tc));
                }
            }
        }
        pos = e + 12;
    }

    // Trim trailing whitespace from content when tool_calls are present
    while (!out.content.empty() && (out.content.back() == '\n' || out.content.back() == ' ')) {
        if (!out.tool_calls.empty()) out.content.pop_back();
        else break;
    }
    return out;
}

enum class ApiFormat { kOpenAI, kAnthropic };

struct PendingRequest {
    uint64_t req_id = 0;
    int client_fd = -1;
    std::atomic<bool> client_disconnected{false};
    ApiFormat format = ApiFormat::kOpenAI;
    bool stream = false;
    bool enable_thinking = false;
    bool has_tools = false;
    ToolParamTypeMap tool_param_types;
    std::string model_name;
    std::vector<int32_t> prompt_ids;
    std::vector<int> turn_boundaries;
    int max_tokens = 256;
    int max_thinking_tokens = 0;  // 0 = unlimited; >0 forces </think> once thinking budget is reached
    SamplingParams sp;
    std::vector<std::string> stop_seqs;
    double enqueue_ms = 0.0;

    std::mutex done_mu;
    std::condition_variable done_cv;
    bool done = false;
    bool ok = false;
    int http_status = 200;
    std::string err_msg;
    std::string full_text;
    std::string finish_reason = "stop";
    std::string matched_stop_seq;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
};

enum class SlotPhase { kIdle, kPrefilling, kDecoding };

struct ActiveSlot {
    bool busy = false;
    SlotPhase phase = SlotPhase::kIdle;
    bool sse_started = false;
    Qwen4StreamState state;
    std::shared_ptr<PendingRequest> req;
    int prefill_cursor = 0;
    std::vector<int> ckpt_targets;
    size_t ckpt_idx = 0;
    int32_t pending_tok = 0;
    int generated_tokens = 0;
    std::string utf8_buf;
    std::string stop_hold_buf;
    size_t max_stop_len = 0;
    std::string full_text;
    std::string finish_reason = "stop";
    std::string matched_stop_seq;
    bool in_thinking = false;
    bool in_tool_call = false;
    bool thinking_budget_open = false;
    int thinking_tokens = 0;
    bool force_think_end = false;
    bool mtp_ready = false;
    int mtp_steps = 0;
    int mtp_drafts = 0;
    int mtp_accepted = 0;
    std::string sse_tag_buf;
    std::string tool_accum;
    bool client_alive = true;
    int prefix_hit_tokens = 0;
    int peak_ways = 1;
    double start_ms = 0.0;
    double first_tok_ms = 0.0;
    double last_tok_ms = 0.0;
    double max_tpot_ms = 0.0;
};

struct ServerConfig {
    std::string model_dir;
    std::string model_name = "Qwen4-35B-A3B";
    std::string host = "127.0.0.1";
    int port = 18090;
    int kv_tokens = 500000;
    KvQuantMode kv_quant = KvQuantMode::kBf16;
    int max_seq_len = 131072;
    int max_active = 8;
    int chunk = 512;
    int prefill_interleave_chunk = 256;
    int decode_steps_per_chunk = 4;
    int prefix_cache_entries = 64;
    int prefix_ckpt_stride = 8192;
    int mtp_draft = 3;            // 0 = off, 1..4 = adaptive 1-way MTP speculative draft length (3 optimal for 1207 MTP)
    int max_thinking_tokens = 0;  // 0 = unlimited, >0 = default soft thinking budget
    std::string default_reasoning_effort = "off";
    PleMode ple_mode = PleMode::kMmap;
    std::string ssd_cache_dir;    // empty/off = disabled; main() defaults to $HOME/.cache/qwen4-metal/kv_cache
    double ssd_cache_gb = 10.0;   // shared SSD cache budget in GiB (0 = off)
};

class Qwen4ServerEngine {
public:
    bool init(const ServerConfig& scfg, std::string* err) {
        scfg_ = scfg;
        scfg_.max_active = std::clamp(scfg_.max_active, 1, Qwen4Runner::kMaxMultiWays);
        scfg_.chunk = std::clamp(scfg_.chunk, 16, 4096);
        scfg_.prefill_interleave_chunk = std::clamp(scfg_.prefill_interleave_chunk, 16, scfg_.chunk);
        scfg_.decode_steps_per_chunk = std::clamp(scfg_.decode_steps_per_chunk, 1, 32);
        scfg_.prefix_ckpt_stride = std::max(0, (scfg_.prefix_ckpt_stride / Qwen4KvPool::kPageTokens) * Qwen4KvPool::kPageTokens);
        scfg_.mtp_draft = std::clamp(scfg_.mtp_draft, 0, 4);
        scfg_.max_thinking_tokens = std::max(0, scfg_.max_thinking_tokens);

        double t0 = now_ms();
        if (!tok_.load(scfg_.model_dir, err)) return false;
        {
            auto te = tok_.encode("</think>", true);
            if (te.size() == 1) think_end_id_ = te[0];
        }
        std::printf("[qwen4-server] Tokenizer loaded (%d vocab, think_end=%d) in %.1f ms\n",
                    tok_.vocab_size(), think_end_id_, now_ms() - t0);

        t0 = now_ms();
        const bool want_mtp = (scfg_.mtp_draft > 0);
        if (!load_qwen4_weights(scfg_.model_dir, scfg_.ple_mode, want_mtp, weights_, err)) return false;
        std::printf("[qwen4-server] Weights loaded in %.2f s | metal_resident=%.2f GiB | ple_mmap=%.2f GiB | mtp=%s\n",
                    (now_ms() - t0) / 1000.0,
                    static_cast<double>(weights_.resident_metal_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(weights_.mmap_ple_bytes) / (1024.0 * 1024.0 * 1024.0),
                    weights_.mtp.present ? "loaded" : "off");

        Qwen4RunnerConfig rcfg;
        rcfg.max_prefill_chunk = scfg_.chunk;
        rcfg.max_seq_len = scfg_.max_seq_len;
        rcfg.enable_mtp = want_mtp && weights_.mtp.present;
        if (!runner_.init(weights_, rcfg, err)) return false;
        std::printf("[qwen4-server] Runner scratch: %.1f MiB | chunk=%d (interleave=%d, dec_steps=%d) | max_seq=%d | max_active=%d | mtp_draft=%d | default_effort=%s | max_think=%d\n",
                    static_cast<double>(runner_.scratch_bytes()) / (1024.0 * 1024.0),
                    rcfg.max_prefill_chunk, scfg_.prefill_interleave_chunk, scfg_.decode_steps_per_chunk,
                    rcfg.max_seq_len, scfg_.max_active,
                    runner_.mtp_enabled() ? scfg_.mtp_draft : 0,
                    scfg_.default_reasoning_effort.c_str(),
                    scfg_.max_thinking_tokens);

        if (!kv_pool_.init(weights_.cfg, scfg_.kv_tokens, scfg_.kv_quant, err)) return false;
        std::printf("[qwen4-server] Paged %s KV pool: %d tokens (%d pages, %.3f GiB)\n",
                    kv_pool_.is_q8() ? "Q8_G32" : "BF16",
                    kv_pool_.capacity_tokens(), kv_pool_.num_pages,
                    static_cast<double>(kv_pool_.total_bytes) / (1024.0 * 1024.0 * 1024.0));

        prefix_cache_.init(&kv_pool_, scfg_.prefix_cache_entries);
        model_fp_ = compute_model_ssd_fingerprint(scfg_.model_dir, weights_.cfg, scfg_.kv_quant);
        if (!scfg_.ssd_cache_dir.empty() && scfg_.ssd_cache_gb > 0.0) {
            const uint64_t budget_bytes = static_cast<uint64_t>(scfg_.ssd_cache_gb * 1024.0 * 1024.0 * 1024.0);
            (void)ssd_cache_.init(scfg_.ssd_cache_dir, budget_bytes, model_fp_, weights_.cfg, scfg_.kv_quant);
        }

        slots_.resize(scfg_.max_active);
        for (int i = 0; i < scfg_.max_active; ++i) {
            if (!slots_[i].state.init_paged(weights_.cfg, &kv_pool_, scfg_.max_seq_len, runner_.mtp_enabled(), err)) {
                return false;
            }
        }

        // Startup warmup: wire Metal weight slabs (and MTP drafter if enabled) once so first HTTP request is warm!
        {
            double tw0 = now_ms();
            std::vector<int32_t> warm_ids(16, 1000);
            int32_t tok = 0;
            if (!runner_.prefill(slots_[0].state, warm_ids.data(), 16, true, &tok, nullptr, err)) return false;
            SamplingParams sp;
            if (runner_.mtp_enabled()) {
                std::vector<int32_t> emitted;
                if (!slots_[0].state.ensure_pages_for(slots_[0].state.seq_len + scfg_.mtp_draft + 1, err)) return false;
                if (!runner_.mtp_decode_step(slots_[0].state, tok, scfg_.mtp_draft, sp, emitted, err)) return false;
            } else {
                for (int i = 0; i < 2; ++i) {
                    if (!runner_.decode_step(slots_[0].state, tok, sp, &tok, nullptr, err)) return false;
                }
            }
            slots_[0].state.reset(weights_.cfg);
            std::printf("[qwen4-server] Startup Metal warmup complete in %.1f ms\n", now_ms() - tw0);
        }

        stop_outbox_ = false;
        outbox_thread_ = std::thread([this]() { outbox_loop(); });
        worker_ = std::thread([this]() { scheduler_loop(); });
        return true;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            stop_worker_ = true;
        }
        q_cv_.notify_all();
        if (worker_.joinable()) worker_.join();

        // Cleanly close any queued requests that were not admitted before shutdown.
        std::deque<std::shared_ptr<PendingRequest>> leftover;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            leftover.swap(queue_);
        }
        for (auto& req : leftover) {
            if (req->stream) {
                enqueue_outbox(req, format_http_json(503, "Service Unavailable",
                                                     "{\"error\":{\"message\":\"server shutting down\"}}"),
                               true);
            } else {
                std::lock_guard<std::mutex> lk(req->done_mu);
                req->ok = false;
                req->http_status = 503;
                req->err_msg = "server shutting down";
                req->done = true;
                req->done_cv.notify_one();
            }
        }

        {
            std::lock_guard<std::mutex> lk(outbox_mu_);
            stop_outbox_ = true;
        }
        outbox_cv_.notify_all();
        if (outbox_thread_.joinable()) outbox_thread_.join();

        ssd_cache_.shutdown();
        prefix_cache_.clear();
        for (auto& sl : slots_) sl.state.reset(weights_.cfg);
        kv_pool_.shutdown();
    }

    const Qwen4Tokenizer& tokenizer() const { return tok_; }
    const ServerConfig& config() const { return scfg_; }
    uint64_t next_request_id() { return req_seq_.fetch_add(1) + 1; }

    void enqueue(const std::shared_ptr<PendingRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            queue_.push_back(req);
        }
        total_requests_.fetch_add(1);
        q_cv_.notify_one();
    }

    std::string health_json() const {
        size_t q_sz = 0;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            q_sz = queue_.size();
        }
        const SsdCacheTelemetry ssd_t = ssd_cache_.telemetry();
        std::ostringstream oss;
        oss << "{\"status\":\"ok\","
            << "\"model\":\"" << json_escape(scfg_.model_name) << "\","
            << "\"kv_quant\":\"" << kv_pool_.quant_name() << "\","
            << "\"mtp_enabled\":" << (runner_.mtp_enabled() ? "true" : "false") << ","
            << "\"mtp_draft\":" << (runner_.mtp_enabled() ? scfg_.mtp_draft : 0) << ","
            << "\"kv_pool_capacity_tokens\":" << kv_pool_.capacity_tokens() << ","
            << "\"kv_pool_free_tokens\":" << kv_pool_.free_token_capacity() << ","
            << "\"kv_pool_used_pages\":" << kv_pool_.used_page_count() << ","
            << "\"kv_pool_total_pages\":" << kv_pool_.num_pages << ","
            << "\"prefix_cache_entries\":" << prefix_cache_.size() << ","
            << "\"prefix_trie_nodes\":" << prefix_cache_.node_count() << ","
            << "\"ssd_cache_enabled\":" << (ssd_t.enabled ? "true" : "false") << ","
            << "\"ssd_cache_entries\":" << ssd_t.entries << ","
            << "\"ssd_cache_mib\":" << ssd_t.own_disk_mib << ","
            << "\"ssd_cache_budget_mib\":" << ssd_t.budget_mib << ","
            << "\"ssd_cache_hits\":" << ssd_t.hits << ","
            << "\"ssd_cache_writes\":" << ssd_t.writes << ","
            << "\"ssd_cache_evictions\":" << ssd_t.evictions << ","
            << "\"ssd_cache_reused_tokens\":" << ssd_t.reused_tokens << ","
            << "\"ssd_cache_pending_writes\":" << ssd_t.pending_writes << ","
            << "\"active_streams\":" << active_streams_.load() << ","
            << "\"prefilling_streams\":" << prefilling_streams_.load() << ","
            << "\"decoding_streams\":" << decoding_streams_.load() << ","
            << "\"queued_requests\":" << q_sz << ","
            << "\"total_requests\":" << total_requests_.load() << ","
            << "\"total_prompt_tokens\":" << total_prompt_tokens_.load() << ","
            << "\"total_generated_tokens\":" << total_generated_tokens_.load()
            << "}";
        return oss.str();
    }

private:
    struct OutboxItem {
        std::shared_ptr<PendingRequest> req;
        std::string payload;
        bool close_socket = false;
    };

    bool enqueue_outbox(const std::shared_ptr<PendingRequest>& req, std::string payload, bool close_socket = false) {
        if (!req) return false;
        const bool alive = !req->client_disconnected.load(std::memory_order_relaxed);
        if (!alive && !close_socket) return false;
        {
            std::lock_guard<std::mutex> lk(outbox_mu_);
            outbox_.push_back(OutboxItem{req, alive ? std::move(payload) : std::string{}, close_socket});
        }
        outbox_cv_.notify_one();
        return alive;
    }

    void outbox_loop() {
        while (true) {
            OutboxItem item;
            {
                std::unique_lock<std::mutex> lk(outbox_mu_);
                outbox_cv_.wait(lk, [&]() { return !outbox_.empty() || stop_outbox_; });
                if (outbox_.empty() && stop_outbox_) break;
                item = std::move(outbox_.front());
                outbox_.pop_front();
            }
            if (!item.req) continue;
            if (!item.payload.empty() && item.req->client_fd >= 0 &&
                !item.req->client_disconnected.load(std::memory_order_relaxed)) {
                if (!send_str(item.req->client_fd, item.payload)) {
                    item.req->client_disconnected.store(true, std::memory_order_relaxed);
                }
            }
            if (item.close_socket && item.req->client_fd >= 0) {
                ::close(item.req->client_fd);
                item.req->client_fd = -1;
            }
        }
    }

    bool send_sse_start(const std::shared_ptr<PendingRequest>& req_ptr) {
        const PendingRequest& req = *req_ptr;
        if (req.format == ApiFormat::kOpenAI) {
            std::ostringstream oss;
            oss << "data: {\"id\":\"chatcmpl-" << req.req_id << "\","
                << "\"object\":\"chat.completion.chunk\","
                << "\"created\":" << unix_sec() << ","
                << "\"model\":\"" << json_escape(req.model_name) << "\","
                << "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            return enqueue_outbox(req_ptr, oss.str(), false);
        } else {
            std::ostringstream oss;
            oss << "event: message_start\n"
                << "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_" << req.req_id
                << "\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\""
                << json_escape(req.model_name) << "\",\"stop_reason\":null,\"usage\":{\"input_tokens\":"
                << req.prompt_ids.size() << ",\"output_tokens\":0}}}\n\n"
                << "event: content_block_start\n"
                << "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
            return enqueue_outbox(req_ptr, oss.str(), false);
        }
    }

    bool send_sse_delta(const std::shared_ptr<PendingRequest>& req_ptr, const std::string& delta, bool is_reasoning = false) {
        if (delta.empty()) return !req_ptr->client_disconnected.load(std::memory_order_relaxed);
        const PendingRequest& req = *req_ptr;
        if (req.format == ApiFormat::kOpenAI) {
            const char* field = is_reasoning ? "reasoning_content" : "content";
            std::ostringstream oss;
            oss << "data: {\"id\":\"chatcmpl-" << req.req_id << "\","
                << "\"object\":\"chat.completion.chunk\","
                << "\"created\":" << unix_sec() << ","
                << "\"model\":\"" << json_escape(req.model_name) << "\","
                << "\"choices\":[{\"index\":0,\"delta\":{\"" << field << "\":\"" << json_escape(delta)
                << "\"},\"finish_reason\":null}]}\n\n";
            return enqueue_outbox(req_ptr, oss.str(), false);
        } else {
            std::ostringstream oss;
            oss << "event: content_block_delta\n"
                << "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\""
                << json_escape(delta) << "\"}}\n\n";
            return enqueue_outbox(req_ptr, oss.str(), false);
        }
    }

    bool send_sse_tool_calls(const std::shared_ptr<PendingRequest>& req_ptr, const std::vector<ParsedToolCall>& tcs) {
        const PendingRequest& req = *req_ptr;
        if (tcs.empty() || req.format != ApiFormat::kOpenAI) return true;
        std::ostringstream oss;
        for (size_t i = 0; i < tcs.size(); ++i) {
            oss << "data: {\"id\":\"chatcmpl-" << req.req_id << "\","
                << "\"object\":\"chat.completion.chunk\","
                << "\"created\":" << unix_sec() << ","
                << "\"model\":\"" << json_escape(req.model_name) << "\","
                << "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << i
                << ",\"id\":\"" << json_escape(tcs[i].id) << "\",\"type\":\"function\",\"function\":{\"name\":\""
                << json_escape(tcs[i].name) << "\",\"arguments\":\"" << json_escape(tcs[i].arguments_json)
                << "\"}}]},\"finish_reason\":null}]}\n\n";
        }
        return enqueue_outbox(req_ptr, oss.str(), false);
    }

    // Length of the longest suffix of `s` that is a proper prefix of `tag`.
    static size_t partial_tag_suffix_len(const std::string& s, const char* tag, size_t tag_len) {
        const size_t max_k = std::min(s.size(), tag_len - 1);
        for (size_t k = max_k; k > 0; --k) {
            if (s.compare(s.size() - k, k, tag, k) == 0) return k;
        }
        return 0;
    }

    // Flush committed text (after stop-sequence screening) to full_text and optionally SSE stream.
    // Stateful parser using sl.sse_tag_buf guarantees </think>, <tool_call>, and </tool_call>
    // are NEVER split across chunk boundaries regardless of BPE token lengths or stop_seqs!
    bool commit_visible_text(ActiveSlot& sl, const std::string& text, bool final_flush = false) {
        if (!text.empty()) sl.full_text += text;
        auto& req = *sl.req;
        if (!req.stream || !sl.client_alive) return true;
        if (req.client_disconnected.load(std::memory_order_relaxed)) {
            sl.client_alive = false;
            return false;
        }

        if (req.format == ApiFormat::kOpenAI && (req.enable_thinking || req.has_tools)) {
            sl.sse_tag_buf += text;
            while (!sl.sse_tag_buf.empty()) {
                if (sl.in_thinking) {
                    size_t end_th = sl.sse_tag_buf.find("</think>");
                    if (end_th != std::string::npos) {
                        if (end_th > 0 && !send_sse_delta(sl.req, sl.sse_tag_buf.substr(0, end_th), true)) {
                            sl.client_alive = false;
                            return false;
                        }
                        sl.in_thinking = false;
                        sl.sse_tag_buf.erase(0, end_th + 8);
                        while (!sl.sse_tag_buf.empty() &&
                               (sl.sse_tag_buf[0] == '\n' || sl.sse_tag_buf[0] == '\r')) {
                            sl.sse_tag_buf.erase(0, 1);
                        }
                        continue;
                    }
                    const size_t hold = final_flush ? 0 : partial_tag_suffix_len(sl.sse_tag_buf, "</think>", 8);
                    const size_t safe = clamp_utf8_boundary(sl.sse_tag_buf, sl.sse_tag_buf.size() - hold);
                    if (safe > 0) {
                        if (!send_sse_delta(sl.req, sl.sse_tag_buf.substr(0, safe), true)) {
                            sl.client_alive = false;
                            return false;
                        }
                        sl.sse_tag_buf.erase(0, safe);
                    }
                    break;
                } else if (sl.in_tool_call) {
                    size_t end_tc = sl.sse_tag_buf.find("</tool_call>");
                    if (end_tc != std::string::npos) {
                        sl.tool_accum += sl.sse_tag_buf.substr(0, end_tc + 12);
                        sl.in_tool_call = false;
                        sl.sse_tag_buf.erase(0, end_tc + 12);
                        continue;
                    }
                    const size_t hold = final_flush ? 0 : partial_tag_suffix_len(sl.sse_tag_buf, "</tool_call>", 12);
                    const size_t keep_to = sl.sse_tag_buf.size() - hold;
                    if (keep_to > 0) {
                        sl.tool_accum += sl.sse_tag_buf.substr(0, keep_to);
                        sl.sse_tag_buf.erase(0, keep_to);
                    }
                    break;
                } else {
                    size_t tc_pos = req.has_tools ? sl.sse_tag_buf.find("<tool_call>") : std::string::npos;
                    if (tc_pos != std::string::npos) {
                        if (tc_pos > 0 && !send_sse_delta(sl.req, sl.sse_tag_buf.substr(0, tc_pos), false)) {
                            sl.client_alive = false;
                            return false;
                        }
                        sl.in_tool_call = true;
                        sl.sse_tag_buf.erase(0, tc_pos);
                        continue;
                    }
                    const size_t hold = (final_flush || !req.has_tools)
                        ? 0
                        : partial_tag_suffix_len(sl.sse_tag_buf, "<tool_call>", 11);
                    const size_t safe = clamp_utf8_boundary(sl.sse_tag_buf, sl.sse_tag_buf.size() - hold);
                    if (safe > 0) {
                        if (!send_sse_delta(sl.req, sl.sse_tag_buf.substr(0, safe), false)) {
                            sl.client_alive = false;
                            return false;
                        }
                        sl.sse_tag_buf.erase(0, safe);
                    }
                    break;
                }
            }
            return true;
        }

        if (!text.empty() && !send_sse_delta(sl.req, text, false)) {
            sl.client_alive = false;
            return false;
        }
        return true;
    }

    bool emit_token_to_slot(ActiveSlot& sl, int32_t tok) {
        auto& req = *sl.req;
        const auto& cfg = weights_.cfg;
        if (tok == cfg.eos_token_id || tok == cfg.im_end_token_id) {
            sl.finish_reason = "stop";
            return false;
        }
        sl.generated_tokens += 1;
        total_generated_tokens_.fetch_add(1);
        const double t_now = now_ms();
        if (sl.generated_tokens == 1) {
            sl.first_tok_ms = t_now;
            sl.last_tok_ms = t_now;
            sl.max_tpot_ms = 0.0;
        } else {
            const double gap = t_now - sl.last_tok_ms;
            if (gap > sl.max_tpot_ms) sl.max_tpot_ms = gap;
            sl.last_tok_ms = t_now;
        }

        // Preserve <think>, </think>, <tool_call>, </tool_call> special tokens for OpenAI structured parsing!
        std::string piece;
        if (!tok_.is_special(tok)) {
            piece = tok_.decode_token(tok);
        } else {
            std::string sp_txt = tok_.decode_token(tok);
            if (sp_txt == "<think>" || sp_txt == "</think>" ||
                sp_txt == "<tool_call>" || sp_txt == "</tool_call>") {
                piece = sp_txt;
            }
        }

        if (sl.thinking_budget_open) {
            if ((think_end_id_ >= 0 && tok == think_end_id_) || piece == "</think>") {
                sl.thinking_budget_open = false;
                sl.force_think_end = false;
            } else {
                sl.thinking_tokens += 1;
                if (req.max_thinking_tokens > 0 && sl.thinking_tokens >= req.max_thinking_tokens && think_end_id_ >= 0) {
                    sl.force_think_end = true;
                }
            }
        }

        sl.utf8_buf += piece;
        const size_t flush_len = valid_utf8_prefix_len(sl.utf8_buf);
        if (flush_len > 0) {
            sl.stop_hold_buf.append(sl.utf8_buf, 0, flush_len);
            sl.utf8_buf.erase(0, flush_len);
        }

        // Exact substring stop-sequence matching with lookback hold buffer (zero stop leakage!).
        if (sl.max_stop_len > 0 && !sl.stop_hold_buf.empty()) {
            size_t best_pos = std::string::npos;
            size_t best_len = 0;
            const std::string* best_stp = nullptr;
            for (const auto& stp : req.stop_seqs) {
                if (stp.empty()) continue;
                size_t p = sl.stop_hold_buf.find(stp);
                if (p != std::string::npos &&
                    (p < best_pos || (p == best_pos && stp.size() > best_len))) {
                    best_pos = p;
                    best_len = stp.size();
                    best_stp = &stp;
                }
            }
            if (best_stp != nullptr) {
                if (best_pos > 0) {
                    (void)commit_visible_text(sl, sl.stop_hold_buf.substr(0, best_pos));
                }
                sl.stop_hold_buf.clear();
                sl.utf8_buf.clear();
                sl.matched_stop_seq = *best_stp;
                sl.finish_reason = "stop";
                return false;
            }
            // Hold back up to (max_stop_len - 1) trailing bytes so a multi-token stop sequence never leaks!
            const size_t hold_bytes = sl.max_stop_len - 1;
            if (sl.stop_hold_buf.size() > hold_bytes) {
                const size_t safe_flush = clamp_utf8_boundary(sl.stop_hold_buf, sl.stop_hold_buf.size() - hold_bytes);
                if (safe_flush > 0) {
                    std::string ready = sl.stop_hold_buf.substr(0, safe_flush);
                    sl.stop_hold_buf.erase(0, safe_flush);
                    if (!commit_visible_text(sl, ready)) return false;
                }
            }
        } else if (!sl.stop_hold_buf.empty()) {
            std::string ready;
            ready.swap(sl.stop_hold_buf);
            if (!commit_visible_text(sl, ready, false)) return false;
        }

        if (sl.generated_tokens >= req.max_tokens) {
            sl.finish_reason = "length";
            return false;
        }
        sl.pending_tok = tok;
        return true;
    }

    void finish_slot(ActiveSlot& sl, bool ok, const std::string& err_msg, int http_status = 500) {
        auto req = sl.req;
        if (ok) {
            if (!sl.utf8_buf.empty()) {
                sl.stop_hold_buf += sl.utf8_buf;
                sl.utf8_buf.clear();
            }
            std::string tail;
            tail.swap(sl.stop_hold_buf);
            (void)commit_visible_text(sl, tail, true);
        }
        const double end_ms = now_ms();
        const double ttft = (sl.first_tok_ms > 0.0) ? (sl.first_tok_ms - sl.start_ms) : (end_ms - sl.start_ms);
        const double total_ms = end_ms - sl.start_ms;
        const double dec_ms = (sl.first_tok_ms > 0.0 && sl.generated_tokens > 1)
            ? std::max(0.001, end_ms - sl.first_tok_ms)
            : 0.0;
        const double dec_tps = (dec_ms > 0.0) ? (1000.0 * static_cast<double>(sl.generated_tokens - 1) / dec_ms) : 0.0;
        size_t tc_count = 0;
        std::string logged_fin = sl.finish_reason;

        if (req->stream) {
            std::string tail_payload;
            if (sl.client_alive && !req->client_disconnected.load(std::memory_order_relaxed)) {
                if (!ok) {
                    if (!sl.sse_started) {
                        const char* reason = (http_status == 400) ? "Bad Request" :
                                             (http_status == 507) ? "Insufficient Storage" : "Internal Server Error";
                        tail_payload = format_http_json(http_status, reason,
                                                        "{\"error\":{\"message\":\"" + json_escape(err_msg) + "\"}}");
                    } else if (req->format == ApiFormat::kOpenAI) {
                        tail_payload = "data: {\"error\":{\"message\":\"" + json_escape(err_msg) +
                                       "\",\"type\":\"server_error\"}}\n\n";
                    } else {
                        tail_payload = "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"" +
                                       json_escape(err_msg) + "\"}}\n\n";
                    }
                } else if (req->format == ApiFormat::kOpenAI) {
                    std::string final_reason = sl.finish_reason;
                    if (req->has_tools) {
                        auto parsed = parse_assistant_output(sl.full_text, req->enable_thinking, req->req_id,
                                                             req->tool_param_types);
                        if (!parsed.tool_calls.empty()) {
                            tc_count = parsed.tool_calls.size();
                            (void)send_sse_tool_calls(req, parsed.tool_calls);
                            final_reason = "tool_calls";
                        }
                    }
                    logged_fin = final_reason;
                    std::ostringstream oss;
                    oss << "data: {\"id\":\"chatcmpl-" << req->req_id << "\","
                        << "\"object\":\"chat.completion.chunk\","
                        << "\"created\":" << unix_sec() << ","
                        << "\"model\":\"" << json_escape(req->model_name) << "\","
                        << "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << final_reason
                        << "\"}],\"usage\":{\"prompt_tokens\":" << req->prompt_ids.size()
                        << ",\"completion_tokens\":" << sl.generated_tokens
                        << ",\"total_tokens\":" << (req->prompt_ids.size() + sl.generated_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << sl.prefix_hit_tokens << "}}}\n\n"
                        << "data: [DONE]\n\n";
                    tail_payload = oss.str();
                } else {
                    const char* stop_r = !sl.matched_stop_seq.empty() ? "stop_sequence" :
                                         (sl.finish_reason == "length" ? "max_tokens" : "end_turn");
                    std::ostringstream oss;
                    oss << "event: content_block_stop\n"
                        << "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
                        << "event: message_delta\n"
                        << "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" << stop_r
                        << "\",\"stop_sequence\":";
                    if (!sl.matched_stop_seq.empty()) oss << "\"" << json_escape(sl.matched_stop_seq) << "\"";
                    else oss << "null";
                    oss << "},\"usage\":{\"output_tokens\":" << sl.generated_tokens << "}}\n\n"
                        << "event: message_stop\n"
                        << "data: {\"type\":\"message_stop\"}\n\n";
                    tail_payload = oss.str();
                }
            }
            // Hand final payload + close sentinel to StreamOutbox so socket closes ONLY after all queued bytes flush!
            (void)enqueue_outbox(req, std::move(tail_payload), true);
        } else {
            std::lock_guard<std::mutex> lk(req->done_mu);
            req->ok = ok;
            req->http_status = ok ? 200 : http_status;
            req->err_msg = err_msg;
            req->full_text = sl.full_text;
            req->finish_reason = sl.finish_reason;
            req->matched_stop_seq = sl.matched_stop_seq;
            req->prompt_tokens = static_cast<int>(req->prompt_ids.size());
            req->cached_tokens = sl.prefix_hit_tokens;
            req->completion_tokens = sl.generated_tokens;
            req->ttft_ms = ttft;
            req->total_ms = end_ms - sl.start_ms;
            req->done = true;
            req->done_cv.notify_one();
        }

        if (sl.mtp_drafts > 0) {
            const double acc_pct = 100.0 * static_cast<double>(sl.mtp_accepted) / static_cast<double>(sl.mtp_drafts);
            std::printf("[qwen4-req] id=%llu ok=%d ways=%d prompt=%zu hit=%d gen=%d ttft=%.1fms dec=%.2f tok/s max_tpot=%.1fms total=%.1fms fin=%s tcs=%zu mtp=%.0f%%(%d/%d) kv=%d/%d\n",
                        static_cast<unsigned long long>(req->req_id),
                        ok ? 1 : 0,
                        sl.peak_ways,
                        req->prompt_ids.size(),
                        sl.prefix_hit_tokens,
                        sl.generated_tokens,
                        ttft,
                        dec_tps,
                        sl.max_tpot_ms,
                        total_ms,
                        logged_fin.c_str(),
                        tc_count,
                        acc_pct,
                        sl.mtp_accepted,
                        sl.mtp_drafts,
                        kv_pool_.used_page_count(),
                        kv_pool_.num_pages);
        } else {
            std::printf("[qwen4-req] id=%llu ok=%d ways=%d prompt=%zu hit=%d gen=%d ttft=%.1fms dec=%.2f tok/s max_tpot=%.1fms total=%.1fms fin=%s tcs=%zu kv=%d/%d\n",
                        static_cast<unsigned long long>(req->req_id),
                        ok ? 1 : 0,
                        sl.peak_ways,
                        req->prompt_ids.size(),
                        sl.prefix_hit_tokens,
                        sl.generated_tokens,
                        ttft,
                        dec_tps,
                        sl.max_tpot_ms,
                        total_ms,
                        logged_fin.c_str(),
                        tc_count,
                        kv_pool_.used_page_count(),
                        kv_pool_.num_pages);
        }

        sl.state.reset(weights_.cfg);
        sl.req.reset();
        sl.busy = false;
        sl.phase = SlotPhase::kIdle;
        sl.sse_started = false;
        sl.prefill_cursor = 0;
        sl.ckpt_targets.clear();
        sl.ckpt_idx = 0;
        sl.full_text.clear();
        sl.utf8_buf.clear();
        sl.stop_hold_buf.clear();
        sl.matched_stop_seq.clear();
        sl.sse_tag_buf.clear();
        sl.tool_accum.clear();
        sl.in_thinking = false;
        sl.in_tool_call = false;
        sl.thinking_budget_open = false;
        sl.thinking_tokens = 0;
        sl.force_think_end = false;
        sl.mtp_ready = false;
        sl.mtp_steps = 0;
        sl.mtp_drafts = 0;
        sl.mtp_accepted = 0;
        sl.max_stop_len = 0;
        sl.generated_tokens = 0;
        sl.client_alive = true;
        sl.last_tok_ms = 0.0;
        sl.max_tpot_ms = 0.0;
    }

    int find_free_slot() const {
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            if (!slots_[i].busy) return i;
        }
        return -1;
    }

    int count_busy_slots() const {
        int n = 0;
        for (const auto& sl : slots_) if (sl.busy) ++n;
        return n;
    }

    int find_prefilling_slot() const {
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            if (slots_[i].busy && slots_[i].phase == SlotPhase::kPrefilling) return i;
        }
        return -1;
    }

    // Build sorted page-aligned Hybrid Prefix Trie checkpoint offsets for a prefilling request:
    // combines semantic message boundaries (<|im_end|>), periodic 4K-token strides, shared LCP, and final page.
    std::vector<int> build_ckpt_targets(const PendingRequest& req, int matched, int shared_lcp) const {
        const int plen = static_cast<int>(req.prompt_ids.size());
        const int max_ckpt = ((plen - 1) / Qwen4KvPool::kPageTokens) * Qwen4KvPool::kPageTokens;
        if (max_ckpt <= matched || max_ckpt < 64) return {};

        std::vector<int> raw;
        auto add_aligned = [&](int pos) {
            int aligned = (pos / Qwen4KvPool::kPageTokens) * Qwen4KvPool::kPageTokens;
            if (aligned > matched && aligned <= max_ckpt && aligned >= 64) {
                raw.push_back(aligned);
            }
        };

        // 1. Shared system/tools boundary only (first <|im_end|>). Avoid inserting a checkpoint for every
        //    historical turn boundary, which otherwise floods the checkpoint budget in 40+ turn agent loops.
        if (!req.turn_boundaries.empty()) {
            add_aligned(req.turn_boundaries[0]);
        }
        // 2. Periodic fixed-stride checkpoints for long single-turn documents (e.g., every 8192 tokens).
        if (scfg_.prefix_ckpt_stride >= 256) {
            const int stride = scfg_.prefix_ckpt_stride;
            for (int pos = ((matched / stride) + 1) * stride; pos <= max_ckpt; pos += stride) {
                add_aligned(pos);
            }
        }
        // 3. Exact shared LCP with next queued request (Singleflight fast path).
        if (shared_lcp >= 32) {
            add_aligned(shared_lcp - 1);
        }
        // 4. Final page-aligned end of prompt for immediate next-turn multi-turn hit.
        add_aligned(plen - 1);

        std::sort(raw.begin(), raw.end());
        raw.erase(std::unique(raw.begin(), raw.end()), raw.end());
        return raw;
    }

    // Non-blocking admission: admits at most ONE kPrefilling slot at a time so:
    //   - Chunked Prefill interleaves cleanly with all kDecoding slots (zero 100s stalls!),
    //   - KV pool accounting has zero race between concurrent prefilling reservations,
    //   - Singleflight CoW prefix sharing automatically propagates to subsequent queued requests.
    void admit_one_prefill_slot() {
        while (find_prefilling_slot() < 0) {
            const int slot_idx = find_free_slot();
            if (slot_idx < 0) return;
            const int busy_now = count_busy_slots();

            std::shared_ptr<PendingRequest> req;
            int shared_lcp = 0;
            HybridPrefixEntry hit;
            int matched = 0;
            std::string ssd_path;
            std::vector<int32_t> ssd_tokens;
            int reject_status = 0;
            std::string reject_err;
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                if (queue_.empty()) return;
                const auto& front = queue_.front();
                const int plen = static_cast<int>(front->prompt_ids.size());

                // Immediately pop & reject invalid/impossible requests BEFORE touching prefix cache
                // or waiting on busy_now > 0 (prevents HoL blocking & spurious cache wipes!).
                if (plen == 0 || plen + 1 >= scfg_.max_seq_len) {
                    req = front;
                    queue_.pop_front();
                    reject_status = 400;
                    reject_err = "prompt empty or exceeds max_seq_len";
                } else if (plen + 16 > kv_pool_.capacity_tokens()) {
                    req = front;
                    queue_.pop_front();
                    reject_status = 507;
                    reject_err = "prompt exceeds total KV pool capacity";
                } else {
                    const int ram_len = prefix_cache_.lookup_longest_len(front->prompt_ids.data(), plen);
                    int ssd_len = 0;
                    if (ssd_cache_.enabled()) {
                        ssd_len = ssd_cache_.begin_longest_read(front->prompt_ids.data(), plen, ram_len,
                                                                ssd_path, ssd_tokens);
                    }
                    if (ssd_len > ram_len) {
                        // SSD hit requires fresh KV pages for the entire prefix + remainder.
                        const int need_ssd_toks = plen + 256;
                        if (kv_pool_.free_token_capacity() < need_ssd_toks) {
                            if (busy_now > 0 &&
                                kv_pool_.free_token_capacity() + prefix_cache_.evictable_token_capacity() < need_ssd_toks) {
                                // Release active_read_path_ and fall back to RAM check (never deletes valid SSD file!)
                                ssd_cache_.finish_read(ssd_path, false, false, 0);
                                ssd_path.clear();
                                ssd_tokens.clear();
                                ssd_len = 0;
                            } else {
                                prefix_cache_.evict_until_free_tokens(need_ssd_toks);
                            }
                        }
                        if (ssd_len > 0 && kv_pool_.free_token_capacity() < need_ssd_toks && busy_now > 0) {
                            ssd_cache_.finish_read(ssd_path, false, false, 0);
                            ssd_path.clear();
                            ssd_tokens.clear();
                            ssd_len = 0;
                        }
                    }

                    if (ssd_len == 0) {
                        matched = prefix_cache_.lookup_longest(front->prompt_ids.data(), plen, hit);
                        const int need_new_toks = std::max(0, plen - matched) + 256;
                        if (kv_pool_.free_token_capacity() < need_new_toks) {
                            if (busy_now > 0 &&
                                kv_pool_.free_token_capacity() + prefix_cache_.evictable_token_capacity() < need_new_toks) {
                                if (matched > 0) kv_pool_.release_pages(hit.pages);
                                return;  // wait cleanly without wiping valid cached prefixes!
                            }
                            prefix_cache_.evict_until_free_tokens(need_new_toks);
                        }
                        if (kv_pool_.free_token_capacity() < need_new_toks && busy_now > 0) {
                            if (matched > 0) kv_pool_.release_pages(hit.pages);
                            return;  // wait until an active kDecoding stream finishes and frees KV pages
                        }
                    }

                    req = front;
                    queue_.pop_front();
                    if (!queue_.empty()) {
                        const auto& next_ids = queue_.front()->prompt_ids;
                        const size_t lim = std::min(req->prompt_ids.size(), next_ids.size());
                        size_t lcp = 0;
                        while (lcp < lim && req->prompt_ids[lcp] == next_ids[lcp]) ++lcp;
                        if (lcp >= 32) shared_lcp = static_cast<int>(lcp);
                    }
                }
            }

            // Perform NVMe SSD checkpoint load with q_mu_ and ssd_cache_ mutexes UNLOCKED!
            if (reject_status == 0 && !ssd_path.empty()) {
                bool file_invalid = false;
                std::string serr;
                const bool ok_ssd = load_ssd_checkpoint_entry(ssd_path, model_fp_, weights_.cfg,
                                                              kv_pool_, hit, &serr, &file_invalid);
                ssd_cache_.finish_read(ssd_path, ok_ssd, file_invalid, ok_ssd ? hit.tokens.size() : 0);
                if (ok_ssd) {
                    matched = static_cast<int>(hit.tokens.size());
                    // Promote SSD hit into RAM+CoW prefix trie (trie retains its own CoW ref; hit.pages owns slot's ref)
                    prefix_cache_.insert(hit);
                } else {
                    // Graceful fallback to RAM prefix cache (or cold prefill)
                    const int plen_fb = static_cast<int>(req->prompt_ids.size());
                    matched = prefix_cache_.lookup_longest(req->prompt_ids.data(), plen_fb, hit);
                }
            }

            ActiveSlot& sl = slots_[slot_idx];
            sl.busy = true;
            sl.phase = SlotPhase::kPrefilling;
            sl.sse_started = false;
            sl.req = req;
            sl.prefill_cursor = 0;
            sl.ckpt_targets.clear();
            sl.ckpt_idx = 0;
            sl.generated_tokens = 0;
            sl.utf8_buf.clear();
            sl.stop_hold_buf.clear();
            sl.full_text.clear();
            sl.finish_reason = "stop";
            sl.matched_stop_seq.clear();
            sl.sse_tag_buf.clear();
            sl.tool_accum.clear();
            sl.in_thinking = req->enable_thinking;
            sl.in_tool_call = false;
            sl.thinking_budget_open = req->enable_thinking;
            sl.thinking_tokens = 0;
            sl.force_think_end = false;
            sl.mtp_ready = false;
            sl.mtp_steps = 0;
            sl.mtp_drafts = 0;
            sl.mtp_accepted = 0;
            sl.max_stop_len = 0;
            for (const auto& stp : req->stop_seqs) {
                sl.max_stop_len = std::max(sl.max_stop_len, stp.size());
            }
            sl.client_alive = true;
            sl.prefix_hit_tokens = matched;
            sl.peak_ways = std::max(1, busy_now + 1);
            sl.start_ms = now_ms();
            sl.first_tok_ms = 0.0;
            sl.last_tok_ms = 0.0;
            sl.max_tpot_ms = 0.0;

            if (reject_status != 0) {
                finish_slot(sl, false, reject_err, reject_status);
                continue;
            }

            const int plen = static_cast<int>(req->prompt_ids.size());
            req->max_tokens = std::min(req->max_tokens, std::max(1, scfg_.max_seq_len - plen - 1));

            const int need_new_toks = std::max(0, plen - matched) + 16;
            if (kv_pool_.free_token_capacity() < need_new_toks) {
                if (matched > 0) kv_pool_.release_pages(hit.pages);
                finish_slot(sl, false, "prompt exceeds total KV pool capacity", 507);
                continue;
            }

            total_prompt_tokens_.fetch_add(static_cast<uint64_t>(plen));

            if (matched > 0) {
                std::string err;
                if (!sl.state.restore_prefix(weights_.cfg, hit, &err)) {
                    kv_pool_.release_pages(hit.pages);
                    finish_slot(sl, false, err, 500);
                    continue;
                }
            }
            sl.prefill_cursor = matched;
            sl.ckpt_targets = build_ckpt_targets(*req, matched, shared_lcp);
            sl.ckpt_idx = 0;
            return;
        }
    }

    // Advance one prefilling slot by up to `budget` tokens (crossing checkpoints cleanly within budget).
    // Returns number of prompt tokens actually prefilled in this call.
    int step_prefill_chunk(int pf_idx, int budget) {
        ActiveSlot& sl = slots_[pf_idx];
        auto& req = *sl.req;
        const int plen = static_cast<int>(req.prompt_ids.size());
        int consumed = 0;

        while (sl.busy && sl.phase == SlotPhase::kPrefilling && consumed < budget) {
            const int rem_budget = budget - consumed;
            int target_end = std::min(plen, sl.prefill_cursor + rem_budget);
            bool hit_ckpt = false;
            if (sl.ckpt_idx < sl.ckpt_targets.size() && sl.ckpt_targets[sl.ckpt_idx] <= target_end) {
                target_end = sl.ckpt_targets[sl.ckpt_idx];
                hit_ckpt = true;
            }
            const bool is_final = (target_end == plen);
            const int piece = target_end - sl.prefill_cursor;
            if (piece <= 0) break;

            std::string err;
            if (!sl.state.ensure_pages_for(sl.state.seq_len + piece, &err)) {
                prefix_cache_.evict_until_free_tokens(piece + 64);
                if (!sl.state.ensure_pages_for(sl.state.seq_len + piece, &err)) {
                    finish_slot(sl, false, err, 507);
                    return consumed;
                }
            }

            int32_t first_tok = 0;
            const int32_t* la_toks = nullptr;
            int la_T = 0;
            if (!is_final) {
                const int next_budget = (budget < scfg_.chunk) ? budget : scfg_.chunk;
                int next_end = std::min(plen, target_end + next_budget);
                const size_t next_ckpt = hit_ckpt ? (sl.ckpt_idx + 1) : sl.ckpt_idx;
                if (next_ckpt < sl.ckpt_targets.size() && sl.ckpt_targets[next_ckpt] <= next_end) {
                    next_end = sl.ckpt_targets[next_ckpt];
                }
                if (next_end > target_end) {
                    la_toks = req.prompt_ids.data() + target_end;
                    la_T = next_end - target_end;
                }
            }
            const bool want_warm_mtp = is_final || (hit_ckpt && HloConfig::get().use_spec_warm_mtp_ckpt);
            const bool ok = runner_.prefill(sl.state,
                                            req.prompt_ids.data() + sl.prefill_cursor,
                                            piece,
                                            is_final,
                                            is_final ? &first_tok : nullptr,
                                            nullptr,
                                            &err,
                                            is_final ? &req.sp : nullptr,
                                            la_toks,
                                            la_T,
                                            want_warm_mtp);
            if (!ok) {
                finish_slot(sl, false, err, 500);
                return consumed;
            }
            sl.prefill_cursor = target_end;
            consumed += piece;

            if (!is_final && hit_ckpt) {
                HybridPrefixEntry snap;
                std::string serr;
                if (sl.state.snapshot_prefix(weights_.cfg, req.prompt_ids.data(), target_end, snap, &serr)) {
                    prefix_cache_.insert(snap);
                    if (ssd_cache_.enabled()) {
                        SsdCheckpointPayload ssd_snap;
                        if (export_ssd_checkpoint_payload(weights_.cfg, kv_pool_, snap, model_fp_, ssd_snap)) {
                            ssd_cache_.enqueue_write(std::move(ssd_snap));
                        }
                    }
                }
                ++sl.ckpt_idx;
            }

            if (is_final) {
                // Send HTTP 200 + SSE headers ONLY AFTER prefill succeeds (via async StreamOutbox)!
                if (req.stream) {
                    if (!enqueue_outbox(sl.req, format_sse_headers(), false) || !send_sse_start(sl.req)) {
                        sl.client_alive = false;
                        finish_slot(sl, false, "client disconnected", 500);
                        return consumed;
                    }
                    sl.sse_started = true;
                }
                if (!emit_token_to_slot(sl, first_tok)) {
                    finish_slot(sl, true, {});
                } else {
                    sl.phase = SlotPhase::kDecoding;
                    if (!HloConfig::get().use_spec_mtp_prefill) {
                        sl.state.mtp_seq_len = 0;
                        sl.state.mtp_pooled_blocks = 0;
                        sl.state.mtp_pending_fill = false;
                        sl.state.mtp_warm_seq_pos = -1;
                    }
                    sl.mtp_ready = (runner_.mtp_enabled() && scfg_.mtp_draft > 0 && sl.state.mtp_k_cache != nullptr);
                }
                return consumed;
            }
        }
        return consumed;
    }

    void collect_decoding_slots(std::vector<int>& dec_idx) {
        dec_idx.clear();
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            if (!slots_[i].busy || slots_[i].phase != SlotPhase::kDecoding) continue;
            ActiveSlot& sl = slots_[i];
            if (sl.state.seq_len + 1 >= sl.state.max_seq_len) {
                sl.finish_reason = "length";
                finish_slot(sl, true, {});
                continue;
            }
            std::string perr;
            if (!sl.state.ensure_pages_for(sl.state.seq_len + 1, &perr)) {
                prefix_cache_.evict_until_free_tokens(64);
                if (!sl.state.ensure_pages_for(sl.state.seq_len + 1, &perr)) {
                    finish_slot(sl, false, perr, 507);
                    continue;
                }
            }
            dec_idx.push_back(i);
        }
    }

    void scheduler_loop() {
        std::vector<int> dec_idx;
        std::vector<PlainDecodeItem> items;
        std::vector<int32_t> next_toks;
        dec_idx.reserve(scfg_.max_active);
        items.reserve(scfg_.max_active);
        next_toks.reserve(scfg_.max_active);

        while (true) {
            collect_decoding_slots(dec_idx);
            const bool had_decoders = !dec_idx.empty();
            const int tick_budget = had_decoders
                ? std::min(scfg_.chunk, scfg_.prefill_interleave_chunk)
                : scfg_.chunk;

            // 1. Token-budgeted Chunked Prefill:
            //    - Warm prefix-hit bursts (tiny remainders) admit multiple streams within one tick budget
            //      so they batch immediately into full W-way decode.
            //    - Long cold prompts strictly stop after `tick_budget` tokens so active decoders never stall!
            int pf_consumed = 0;
            bool did_prefill = false;
            while (pf_consumed < tick_budget) {
                admit_one_prefill_slot();
                const int pf_idx = find_prefilling_slot();
                if (pf_idx < 0) break;
                did_prefill = true;
                const int c = step_prefill_chunk(pf_idx, tick_budget - pf_consumed);
                if (c <= 0) break;
                pf_consumed += c;
            }

            const int pf_now = find_prefilling_slot();
            collect_decoding_slots(dec_idx);
            const int n_pf = (pf_now >= 0) ? 1 : 0;
            const int n_dec = static_cast<int>(dec_idx.size());
            prefilling_streams_.store(n_pf);
            decoding_streams_.store(n_dec);
            active_streams_.store(n_pf + n_dec);

            if (pf_now < 0 && dec_idx.empty()) {
                std::unique_lock<std::mutex> lk(q_mu_);
                if (stop_worker_ && queue_.empty()) break;
                if (queue_.empty()) {
                    q_cv_.wait_for(lk, std::chrono::milliseconds(5));
                }
                continue;
            }

            // 2. Immediately run decode step(s) on all active kDecoding streams so live SSE never stalls!
            const int dec_burst = (did_prefill && pf_now >= 0) ? scfg_.decode_steps_per_chunk : 1;
            for (int step = 0; step < dec_burst; ++step) {
                collect_decoding_slots(dec_idx);
                if (dec_idx.empty()) break;

                const int W = static_cast<int>(dec_idx.size());
                for (int k = 0; k < W; ++k) {
                    ActiveSlot& sl = slots_[dec_idx[k]];
                    if (W > sl.peak_ways) sl.peak_ways = W;
                }
                std::string err;
                if (W == 1) {
                    ActiveSlot& sl = slots_[dec_idx[0]];
                    int draft_k = 0;
                    int max_spec_budget = 0;
                    if (runner_.mtp_enabled() && scfg_.mtp_draft > 0 && sl.mtp_ready &&
                        !sl.force_think_end && sl.state.mtp_k_cache != nullptr) {
                        const int rem_tok = sl.req->max_tokens - sl.generated_tokens - 1;
                        int rem_cap = rem_tok;
                        if (sl.thinking_budget_open && sl.req->max_thinking_tokens > 0) {
                            rem_cap = std::min(rem_cap, std::max(0, sl.req->max_thinking_tokens - sl.thinking_tokens - 1));
                        }
                        draft_k = std::min(scfg_.mtp_draft, rem_cap);
                        max_spec_budget = std::min(Qwen4Runner::kMaxMtpDraft, std::max(draft_k, rem_cap));
                        if (sl.state.seq_len + draft_k + 1 >= sl.state.max_seq_len ||
                            sl.state.mtp_seq_len + draft_k + 2 >= sl.state.mtp_max_seq_len) {
                            draft_k = 0;
                        }
                        if (draft_k >= 1) {
                            const auto& hlo = HloConfig::get();
                            const int max_need = std::min(max_spec_budget, sl.state.max_seq_len - sl.state.seq_len - 1);
                            const int tree_mode = hlo.spec_tree_mode;
                            const int tree_T = (tree_mode == 1) ? 4 : ((tree_mode == 3) ? 5 : 6);
                            const int tree_need_depth = (tree_mode == 2) ? 3 : 2;
                            const bool may_tree = hlo.use_spec_tree_mtp && hlo.use_spec_zero_backup &&
                                                  !sl.req->sp.needs_host_sampling() && sl.state.is_paged() &&
                                                  draft_k >= 2 && max_spec_budget >= tree_need_depth &&
                                                  (sl.state.seq_len + tree_T <= sl.state.max_seq_len);
                            const bool may_adapt_tree = hlo.use_spec_adapt_depth && hlo.use_spec_adapt_free_tree &&
                                                        hlo.use_spec_zero_backup && !sl.req->sp.needs_host_sampling() &&
                                                        sl.state.is_paged() && draft_k >= 3 && max_spec_budget >= 3 &&
                                                        (sl.state.seq_len + 5 <= sl.state.max_seq_len);
                            const int phys_need = std::max({max_need + 1, may_tree ? tree_T : 0, may_adapt_tree ? 5 : 0});
                            std::string perr;
                            if (!sl.state.ensure_pages_for(sl.state.seq_len + phys_need, &perr)) {
                                prefix_cache_.evict_until_free_tokens(64);
                                if (!sl.state.ensure_pages_for(sl.state.seq_len + phys_need, &perr)) {
                                    if (!sl.state.ensure_pages_for(sl.state.seq_len + draft_k + 1, &perr)) {
                                        draft_k = 0;
                                    } else {
                                        max_spec_budget = draft_k;
                                    }
                                }
                            }
                        }
                    }

                    if (draft_k >= 1) {
                        std::vector<int32_t> emitted;
                        if (!runner_.mtp_decode_step(sl.state, sl.pending_tok, draft_k, sl.req->sp,
                                                     emitted, &err, nullptr, max_spec_budget)) {
                            finish_slot(sl, false, err, 500);
                        } else {
                            sl.mtp_steps += 1;
                            sl.mtp_drafts += std::max(draft_k, static_cast<int>(emitted.size()) - 1);
                            sl.mtp_accepted += std::max(0, static_cast<int>(emitted.size()) - 1);
                            for (int32_t tok : emitted) {
                                if (!emit_token_to_slot(sl, tok)) {
                                    finish_slot(sl, true, {});
                                    break;
                                }
                            }
                        }
                    } else {
                        int32_t out_tok = 0;
                        if (!runner_.decode_step(sl.state, sl.pending_tok, sl.req->sp, &out_tok, nullptr, &err)) {
                            finish_slot(sl, false, err, 500);
                        } else {
                            if (sl.force_think_end && think_end_id_ >= 0) {
                                out_tok = think_end_id_;
                                sl.force_think_end = false;
                            }
                            if (!emit_token_to_slot(sl, out_tok)) {
                                finish_slot(sl, true, {});
                            } else if (!sl.mtp_ready && runner_.mtp_enabled() && scfg_.mtp_draft > 0 &&
                                       sl.state.mtp_k_cache != nullptr) {
                                // Re-arm MTP cleanly after transitioning back from W>=2 -> W=1:
                                // decode_step just captured fresh last_backbone_hidden.
                                sl.state.mtp_seq_len = 0;
                                sl.state.mtp_pooled_blocks = 0;
                                sl.state.mtp_pending_fill = false;
                                sl.state.mtp_warm_seq_pos = -1;
                                sl.mtp_ready = true;
                            }
                        }
                    }
                } else {
                    // Multi-way (W = 2..multi_mtp_max_ways): dynamic multi-step 1207 MTP + Suffix (W*(K+1) <= 16)
                    // for W=2..4, and zero-backup K=1 batched MTP for W=5..6!
                    bool can_multi_mtp = HloConfig::get().use_multi_mtp &&
                                         runner_.mtp_enabled() && scfg_.mtp_draft > 0 &&
                                         W <= HloConfig::get().multi_mtp_max_ways &&
                                         W <= Qwen4Runner::kMaxMultiWays;
                    if (can_multi_mtp && W >= 4 && multi_mtp_accept_ema_ < 0.55) {
                        if (++multi_mtp_plain_cooldown_ < 32) {
                            can_multi_mtp = false;
                        } else {
                            multi_mtp_plain_cooldown_ = 0;  // re-probe once every 32 plain steps
                        }
                    }
                    std::vector<int> slot_max_k(W, 1);
                    if (can_multi_mtp) {
                        const auto& hlo = HloConfig::get();
                        int global_multi_k = 1;
                        if (W >= 2 && W <= 4) {
                            const int cap_by_m = Qwen4Runner::kMaxMultiVerifyRows / W - 1;
                            if (hlo.use_spec_multi_mtp_k) {
                                const int want_by_w = (W == 2) ? hlo.spec_multi_mtp_w2_k
                                                    : (W == 3) ? hlo.spec_multi_mtp_w3_k
                                                               : hlo.spec_multi_mtp_w4_k;
                                global_multi_k = std::min(want_by_w, cap_by_m);
                            } else if (hlo.use_spec_suffix && hlo.use_spec_multi_suffix_k) {
                                global_multi_k = std::min(hlo.spec_multi_suffix_max_k, cap_by_m);
                            }
                        }
                        for (int k = 0; k < W; ++k) {
                            ActiveSlot& sl = slots_[dec_idx[k]];
                            const int rem_tok = sl.req->max_tokens - sl.generated_tokens - 1;
                            int rem_cap = rem_tok;
                            if (sl.thinking_budget_open && sl.req->max_thinking_tokens > 0) {
                                rem_cap = std::min(rem_cap, sl.req->max_thinking_tokens - sl.thinking_tokens - 1);
                            }
                            const int seq_room = sl.state.max_seq_len - sl.state.seq_len - 1;
                            const int mtp_room = sl.state.mtp_max_seq_len - sl.state.mtp_seq_len - 2;
                            if (!sl.mtp_ready || sl.force_think_end ||
                                sl.state.mtp_k_cache == nullptr || !sl.state.is_paged() ||
                                rem_cap < 1 || seq_room < 1 || mtp_room < 1) {
                                can_multi_mtp = false;
                                break;
                            }
                            int want_k = std::min({std::max(1, global_multi_k), rem_cap, seq_room, mtp_room});
                            std::string perr;
                            if (!sl.state.ensure_pages_for(sl.state.seq_len + want_k + 1, &perr)) {
                                prefix_cache_.evict_until_free_tokens(64);
                                if (!sl.state.ensure_pages_for(sl.state.seq_len + want_k + 1, &perr)) {
                                    want_k = 1;
                                    if (!sl.state.ensure_pages_for(sl.state.seq_len + 2, &perr)) {
                                        can_multi_mtp = false;
                                        break;
                                    }
                                }
                            }
                            slot_max_k[k] = want_k;
                        }
                    }

                    if (can_multi_mtp) {
                        std::vector<MultiMtpDecodeItem> mitems(W);
                        std::vector<std::vector<int32_t>> emitted_batch(W);
                        for (int k = 0; k < W; ++k) {
                            ActiveSlot& sl = slots_[dec_idx[k]];
                            mitems[k] = MultiMtpDecodeItem{&sl.state, sl.pending_tok, sl.req->sp,
                                                           &emitted_batch[k], nullptr, slot_max_k[k]};
                        }
                        if (!runner_.mtp_decode_step_multi(mitems.data(), W, &err)) {
                            for (int k = 0; k < W; ++k) {
                                finish_slot(slots_[dec_idx[k]], false, err, 500);
                            }
                        } else {
                            int batch_acc = 0;
                            for (int k = 0; k < W; ++k) {
                                ActiveSlot& sl = slots_[dec_idx[k]];
                                sl.mtp_steps += 1;
                                const int acc_k = std::max(0, static_cast<int>(emitted_batch[k].size()) - 1);
                                sl.mtp_drafts += std::max(1, acc_k);
                                sl.mtp_accepted += acc_k;
                                batch_acc += acc_k;
                                for (int32_t tok : emitted_batch[k]) {
                                    if (!emit_token_to_slot(sl, tok)) {
                                        finish_slot(sl, true, {});
                                        break;
                                    }
                                }
                            }
                            if (W >= 4) {
                                const double step_rate = static_cast<double>(batch_acc) / static_cast<double>(W);
                                multi_mtp_accept_ema_ = 0.75 * multi_mtp_accept_ema_ + 0.25 * step_rate;
                            }
                        }
                    } else {
                        items.resize(W);
                        next_toks.assign(W, 0);
                        for (int k = 0; k < W; ++k) {
                            ActiveSlot& sl = slots_[dec_idx[k]];
                            sl.mtp_ready = false;
                            items[k] = PlainDecodeItem{&sl.state, sl.pending_tok, sl.req->sp, &next_toks[k]};
                        }
                        if (!runner_.decode_step_multi(items.data(), W, &err)) {
                            for (int k = 0; k < W; ++k) {
                                finish_slot(slots_[dec_idx[k]], false, err, 500);
                            }
                        } else {
                            for (int k = 0; k < W; ++k) {
                                ActiveSlot& sl = slots_[dec_idx[k]];
                                int32_t out_tok = next_toks[k];
                                if (sl.force_think_end && think_end_id_ >= 0) {
                                    out_tok = think_end_id_;
                                    sl.force_think_end = false;
                                }
                                if (!emit_token_to_slot(sl, out_tok)) {
                                    finish_slot(sl, true, {});
                                } else if (runner_.mtp_enabled() && scfg_.mtp_draft > 0 &&
                                           sl.state.mtp_k_cache != nullptr) {
                                    // Re-arm MTP cleanly: decode_step_multi captured fresh last_backbone_hidden.
                                    sl.state.mtp_seq_len = 0;
                                    sl.state.mtp_pooled_blocks = 0;
                                    sl.state.mtp_pending_fill = false;
                                    sl.state.mtp_warm_seq_pos = -1;
                                    sl.mtp_ready = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    ServerConfig scfg_;
    Qwen4Tokenizer tok_;
    Qwen4Weights weights_;
    Qwen4Runner runner_;
    Qwen4KvPool kv_pool_;
    Qwen4HybridPrefixCache prefix_cache_;
    Qwen4SsdPrefixStore ssd_cache_;
    uint64_t model_fp_ = 0;
    std::vector<ActiveSlot> slots_;
    int32_t think_end_id_ = -1;

    mutable std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<std::shared_ptr<PendingRequest>> queue_;
    bool stop_worker_ = false;
    std::thread worker_;

    std::mutex outbox_mu_;
    std::condition_variable outbox_cv_;
    std::deque<OutboxItem> outbox_;
    bool stop_outbox_ = false;
    std::thread outbox_thread_;
    double multi_mtp_accept_ema_ = 0.70;
    int multi_mtp_plain_cooldown_ = 0;

    std::atomic<uint64_t> req_seq_{0};
    std::atomic<int> active_streams_{0};
    std::atomic<int> prefilling_streams_{0};
    std::atomic<int> decoding_streams_{0};
    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_generated_tokens_{0};
};

void handle_client(int fd, Qwen4ServerEngine* engine) {
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval tv;
    tv.tv_sec = 60;
    tv.tv_usec = 0;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    HttpRequest hreq;
    if (!read_http_request(fd, hreq)) {
        ::close(fd);
        return;
    }

    if (hreq.method == "GET" && hreq.path == "/health") {
        send_http_json(fd, 200, "OK", engine->health_json());
        ::close(fd);
        return;
    }

    if (hreq.method == "GET" && hreq.path == "/v1/models") {
        const int64_t ts = unix_sec();
        const std::string& base = engine->config().model_name;
        const std::string ids[] = {base, base + ":off", base + ":low", base + ":high", base + ":xhigh"};
        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[";
        for (size_t i = 0; i < 5; ++i) {
            if (i > 0) oss << ",";
            oss << "{\"id\":\"" << json_escape(ids[i])
                << "\",\"object\":\"model\",\"created\":" << ts << ",\"owned_by\":\"qwen4-metal\"}";
        }
        oss << "]}";
        send_http_json(fd, 200, "OK", oss.str());
        ::close(fd);
        return;
    }

    const bool is_openai = (hreq.method == "POST" && hreq.path == "/v1/chat/completions");
    const bool is_anthropic = (hreq.method == "POST" && hreq.path == "/v1/messages");
    if (!is_openai && !is_anthropic) {
        send_http_json(fd, 404, "Not Found", "{\"error\":{\"message\":\"route not found\"}}");
        ::close(fd);
        return;
    }

    JsonValue jbody;
    std::string jerr;
    if (!parse_json(hreq.body, jbody, &jerr) || !jbody.is_object()) {
        send_http_json(fd, 400, "Bad Request",
                       "{\"error\":{\"message\":\"invalid JSON: " + json_escape(jerr) + "\"}}");
        ::close(fd);
        return;
    }

    auto preq = std::make_shared<PendingRequest>();
    preq->req_id = engine->next_request_id();
    preq->format = is_openai ? ApiFormat::kOpenAI : ApiFormat::kAnthropic;
    preq->model_name = engine->config().model_name;
    if (const auto* mv = jbody.get("model"); mv && mv->is_string() && !mv->as_string().empty()) {
        preq->model_name = mv->as_string();
    }
    if (const auto* sv = jbody.get("stream"); sv && sv->is_bool()) {
        preq->stream = sv->as_bool();
    }
    if (const auto* mt = jbody.get("max_tokens"); mt && mt->is_number()) {
        preq->max_tokens = std::max(1, static_cast<int>(mt->as_int(256)));
    } else if (const auto* mct = jbody.get("max_completion_tokens"); mct && mct->is_number()) {
        preq->max_tokens = std::max(1, static_cast<int>(mct->as_int(256)));
    }
    if (const auto* tv_j = jbody.get("temperature"); tv_j && tv_j->is_number()) {
        preq->sp.temperature = static_cast<float>(tv_j->as_double(0.0));
    }
    if (const auto* tp = jbody.get("top_p"); tp && tp->is_number()) {
        preq->sp.top_p = static_cast<float>(tp->as_double(0.95));
    }
    if (const auto* tk = jbody.get("top_k"); tk && tk->is_number()) {
        preq->sp.top_k = static_cast<int>(tk->as_int(0));
    }
    if (const auto* stp = jbody.get("stop"); stp) {
        if (stp->is_string() && !stp->as_string().empty()) preq->stop_seqs.push_back(stp->as_string());
        else if (stp->is_array()) {
            for (const auto& s : stp->arr) {
                if (s.is_string() && !s.as_string().empty()) preq->stop_seqs.push_back(s.as_string());
            }
        }
    }
    if (const auto* stp2 = jbody.get("stop_sequences"); stp2 && stp2->is_array()) {
        for (const auto& s : stp2->arr) {
            if (s.is_string() && !s.as_string().empty()) preq->stop_seqs.push_back(s.as_string());
        }
    }

    bool enable_thinking = false;
    std::string reasoning_effort = "off";
    auto apply_effort = [&](const std::string& raw_v) {
        std::string v = raw_v;
        for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (v.empty() || v == "none" || v == "off") {
            enable_thinking = false;
            reasoning_effort = "off";
        } else if (v == "minimal" || v == "low") {
            enable_thinking = true;
            reasoning_effort = "low";
        } else if (v == "xhigh" || v == "max") {
            enable_thinking = true;
            reasoning_effort = "xhigh";
        } else {
            enable_thinking = true;
            reasoning_effort = "high";
        }
    };
    // 1. Server-wide default reasoning effort (--default-reasoning-effort).
    apply_effort(engine->config().default_reasoning_effort);
    // 2. Optional model suffix alias override (e.g., "Qwen4-35B-A3B:low" or ":high").
    if (size_t colon = preq->model_name.rfind(':'); colon != std::string::npos && colon + 1 < preq->model_name.size()) {
        std::string suf = preq->model_name.substr(colon + 1);
        for (char& c : suf) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (suf == "off" || suf == "none" || suf == "low" || suf == "minimal" ||
            suf == "medium" || suf == "high" || suf == "xhigh" || suf == "max") {
            apply_effort(suf);
        }
    }
    // 3. Explicit per-request fields always take highest precedence.
    if (const auto* et = jbody.get("enable_thinking"); et && et->is_bool()) {
        enable_thinking = et->as_bool();
        reasoning_effort = enable_thinking ? "high" : "off";
    }
    if (const auto* ctk = jbody.get("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const auto* et = ctk->get("enable_thinking"); et && et->is_bool()) {
            enable_thinking = et->as_bool();
            reasoning_effort = enable_thinking ? "high" : "off";
        }
        if (const auto* re = ctk->get("reasoning_effort"); re && re->is_string()) {
            apply_effort(re->as_string());
        }
    }
    if (const auto* re = jbody.get("reasoning_effort"); re && re->is_string()) {
        apply_effort(re->as_string());
    }
    if (const auto* rj = jbody.get("reasoning"); rj && rj->is_object()) {
        if (const auto* ef = rj->get("effort"); ef && ef->is_string()) {
            apply_effort(ef->as_string());
        }
    }
    preq->enable_thinking = enable_thinking;
    preq->max_thinking_tokens = engine->config().max_thinking_tokens;
    if (const auto* mtt = jbody.get("max_thinking_tokens"); mtt && mtt->is_number()) {
        preq->max_thinking_tokens = std::max(0, static_cast<int>(mtt->as_int(0)));
    }

    std::vector<std::string> tool_defs_json;
    if (const auto* tools_v = jbody.get("tools"); tools_v && tools_v->is_array()) {
        for (const auto& item : tools_v->arr) {
            if (!item.is_object()) continue;
            const JsonValue* fn_obj = item.get("function");
            if (fn_obj && fn_obj->is_object()) {
                tool_defs_json.push_back(json_serialize(item));
            } else {
                tool_defs_json.push_back("{\"type\":\"function\",\"function\":" + json_serialize(item) + "}");
                fn_obj = &item;
            }
            if (const auto* fn_name = fn_obj->get("name"); fn_name && fn_name->is_string()) {
                auto& pmap = preq->tool_param_types[fn_name->as_string()];
                if (const auto* params = fn_obj->get("parameters"); params && params->is_object()) {
                    if (const auto* props = params->get("properties"); props && props->is_object()) {
                        for (const auto& [pk, pv] : props->obj) {
                            if (pv.is_object()) {
                                if (const auto* pt = pv.get("type"); pt && pt->is_string()) {
                                    pmap[pk] = pt->as_string();
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    preq->has_tools = !tool_defs_json.empty();

    std::vector<ChatMessage> msgs;
    if (is_anthropic) {
        if (const auto* sys = jbody.get("system"); sys) {
            std::string st = extract_text_content(sys);
            if (!st.empty()) msgs.push_back(ChatMessage{"system", st, {}, {}, {}});
        }
    }
    if (const auto* marr = jbody.get("messages"); marr && marr->is_array()) {
        for (const auto& item : marr->arr) {
            if (!item.is_object()) continue;
            ChatMessage cm;
            if (const auto* r = item.get("role"); r && r->is_string()) cm.role = r->as_string();
            cm.content = extract_text_content(item.get("content"));
            if (const auto* rc = item.get("reasoning_content")) {
                cm.reasoning_content = extract_text_content(rc);
            } else if (const auto* rn = item.get("reasoning")) {
                cm.reasoning_content = extract_text_content(rn);
            }
            if (const auto* tcid = item.get("tool_call_id"); tcid && tcid->is_string()) {
                cm.tool_call_id = tcid->as_string();
            } else if (const auto* id2 = item.get("id"); cm.role == "tool" && id2 && id2->is_string()) {
                cm.tool_call_id = id2->as_string();
            }
            if (const auto* tcs = item.get("tool_calls"); tcs && tcs->is_array()) {
                for (const auto& tc_item : tcs->arr) {
                    if (!tc_item.is_object()) continue;
                    ParsedToolCall ptc;
                    if (const auto* tid = tc_item.get("id"); tid && tid->is_string()) ptc.id = tid->as_string();
                    if (const auto* fn = tc_item.get("function"); fn && fn->is_object()) {
                        if (const auto* fnm = fn->get("name"); fnm && fnm->is_string()) ptc.name = fnm->as_string();
                        if (const auto* fag = fn->get("arguments")) {
                            ptc.arguments_json = fag->is_string() ? fag->as_string() : json_serialize(*fag);
                        }
                    }
                    if (!ptc.name.empty()) cm.tool_calls.push_back(std::move(ptc));
                }
            }
            msgs.push_back(std::move(cm));
        }
    }
    if (msgs.empty()) {
        send_http_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"messages array required\"}}");
        ::close(fd);
        return;
    }

    preq->prompt_ids = encode_messages_qwen4(engine->tokenizer(), msgs, tool_defs_json,
                                             enable_thinking, reasoning_effort, &preq->turn_boundaries);
    preq->enqueue_ms = now_ms();

    if (preq->stream) {
        preq->client_fd = fd;
        engine->enqueue(preq);
        return;
    }

    engine->enqueue(preq);
    {
        std::unique_lock<std::mutex> lk(preq->done_mu);
        preq->done_cv.wait(lk, [&]() { return preq->done || g_stop.load(); });
    }
    if (!preq->done || !preq->ok) {
        const int st = preq->done ? preq->http_status : 503;
        const char* reason = (st == 400) ? "Bad Request" :
                             (st == 507) ? "Insufficient Storage" :
                             (st == 503) ? "Service Unavailable" : "Internal Server Error";
        send_http_json(fd, st, reason,
                       "{\"error\":{\"message\":\"" + json_escape(preq->err_msg) + "\"}}");
        ::close(fd);
        return;
    }

    std::ostringstream oss;
    if (is_openai) {
        auto parsed = parse_assistant_output(preq->full_text, preq->enable_thinking, preq->req_id,
                                             preq->tool_param_types);
        std::string fin_r = (!parsed.tool_calls.empty()) ? "tool_calls" : preq->finish_reason;
        oss << "{\"id\":\"chatcmpl-" << preq->req_id << "\","
            << "\"object\":\"chat.completion\","
            << "\"created\":" << unix_sec() << ","
            << "\"model\":\"" << json_escape(preq->model_name) << "\","
            << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
        if (parsed.content.empty() && !parsed.tool_calls.empty()) oss << "null";
        else oss << "\"" << json_escape(parsed.content) << "\"";
        if (!parsed.reasoning.empty()) {
            oss << ",\"reasoning_content\":\"" << json_escape(parsed.reasoning) << "\"";
        }
        if (!parsed.tool_calls.empty()) {
            oss << ",\"tool_calls\":[";
            for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                if (i > 0) oss << ",";
                oss << "{\"id\":\"" << json_escape(parsed.tool_calls[i].id)
                    << "\",\"type\":\"function\",\"function\":{\"name\":\""
                    << json_escape(parsed.tool_calls[i].name) << "\",\"arguments\":\""
                    << json_escape(parsed.tool_calls[i].arguments_json) << "\"}}";
            }
            oss << "]";
        }
        oss << "},\"finish_reason\":\"" << fin_r << "\"}],"
            << "\"usage\":{\"prompt_tokens\":" << preq->prompt_tokens
            << ",\"completion_tokens\":" << preq->completion_tokens
            << ",\"total_tokens\":" << (preq->prompt_tokens + preq->completion_tokens)
            << ",\"prompt_tokens_details\":{\"cached_tokens\":" << preq->cached_tokens << "}}}";
    } else {
        const char* stop_r = !preq->matched_stop_seq.empty() ? "stop_sequence" :
                             (preq->finish_reason == "length" ? "max_tokens" : "end_turn");
        oss << "{\"id\":\"msg_" << preq->req_id << "\","
            << "\"type\":\"message\",\"role\":\"assistant\","
            << "\"model\":\"" << json_escape(preq->model_name) << "\","
            << "\"content\":[{\"type\":\"text\",\"text\":\"" << json_escape(preq->full_text) << "\"}],"
            << "\"stop_reason\":\"" << stop_r << "\",\"stop_sequence\":";
        if (!preq->matched_stop_seq.empty()) oss << "\"" << json_escape(preq->matched_stop_seq) << "\"";
        else oss << "null";
        oss << ",\"usage\":{\"input_tokens\":" << preq->prompt_tokens
            << ",\"cache_read_input_tokens\":" << preq->cached_tokens
            << ",\"output_tokens\":" << preq->completion_tokens << "}}";
    }
    send_http_json(fd, 200, "OK", oss.str());
    ::close(fd);
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model <dir> [options]\n"
        "  --host <ip>                  Bind address (default: 127.0.0.1; use 0.0.0.0 for Docker)\n"
        "  --port <port>                Listen port (default: 18090)\n"
        "  --kv-tokens <N>              Paged KV pool capacity (default: 500000; 9.84 GiB bf16 / 5.36 GiB q8)\n"
        "  --kv-quant <bf16|q8>         Paged KV cache format: bf16 (lossless) or q8 (group-32 int8, default: bf16)\n"
        "  --max-seq-len <N>            Max sequence length per stream (default: 131072)\n"
        "  --max-active <W>             Max concurrent batched decode streams 1..8 (default: 8)\n"
        "  --chunk <N>                      Prefill chunk size when idle (default: 512)\n"
        "  --prefill-interleave-chunk <N>   Prefill chunk size when interleaving with active decode (default: 256)\n"
        "  --decode-steps-per-chunk <N>     Decode steps run between interleaved prefill chunks (default: 4)\n"
        "  --prefix-cache-entries <N>       Max recurrent checkpoints in Hybrid Prefix Trie (default: 64)\n"
        "  --prefix-ckpt-stride <N>         Periodic checkpoint stride for long prompts, 0=off (default: 8192)\n"
        "  --ssd-cache-dir <dir|off>        NVMe SSD 3-tier persistent prefix cache dir (default: ~/.cache/qwen4-metal/kv_cache, 'off' to disable)\n"
        "  --ssd-cache-gb <G>               Shared NVMe SSD prefix cache budget in GiB, 0=off (default: 10)\n"
        "  --mtp-draft <0..4>               Adaptive 1-way MTP speculative draft tokens, 0=off (default: 3)\n"
        "  --max-thinking-tokens <N>        Default soft thinking token budget before </think>, 0=off (default: 0)\n"
        "  --default-reasoning-effort <L>   Default reasoning effort: off|low|high|xhigh (default: off)\n"
        "  --ple-mode <mmap|resident>       PLE embedding table mode (default: mmap)\n"
        "  --model-name <id>                Model ID advertised on /v1/models (default: Qwen4-35B-A3B)\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);

    ServerConfig scfg;
    bool chunk_explicit = false;
    bool ssd_dir_explicit = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", opt);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--model") scfg.model_dir = need("--model");
        else if (a == "--host") scfg.host = need("--host");
        else if (a == "--port") scfg.port = std::atoi(need("--port"));
        else if (a == "--kv-tokens") scfg.kv_tokens = std::atoi(need("--kv-tokens"));
        else if (a == "--kv-quant") {
            std::string qm = need("--kv-quant");
            if (qm == "q8" || qm == "Q8") scfg.kv_quant = KvQuantMode::kQ8;
            else if (qm == "bf16" || qm == "BF16") scfg.kv_quant = KvQuantMode::kBf16;
            else {
                std::fprintf(stderr, "Invalid --kv-quant value: %s (expected bf16 or q8)\n", qm.c_str());
                return 1;
            }
        }
        else if (a == "--max-seq-len") scfg.max_seq_len = std::atoi(need("--max-seq-len"));
        else if (a == "--max-active") scfg.max_active = std::atoi(need("--max-active"));
        else if (a == "--chunk") { scfg.chunk = std::atoi(need("--chunk")); chunk_explicit = true; }
        else if (a == "--prefill-interleave-chunk") scfg.prefill_interleave_chunk = std::atoi(need("--prefill-interleave-chunk"));
        else if (a == "--decode-steps-per-chunk") scfg.decode_steps_per_chunk = std::atoi(need("--decode-steps-per-chunk"));
        else if (a == "--prefix-cache-entries") scfg.prefix_cache_entries = std::atoi(need("--prefix-cache-entries"));
        else if (a == "--prefix-ckpt-stride") scfg.prefix_ckpt_stride = std::atoi(need("--prefix-ckpt-stride"));
        else if (a == "--ssd-cache-dir") {
            scfg.ssd_cache_dir = need("--ssd-cache-dir");
            ssd_dir_explicit = true;
            if (scfg.ssd_cache_dir == "off" || scfg.ssd_cache_dir == "OFF" ||
                scfg.ssd_cache_dir == "none" || scfg.ssd_cache_dir == "NONE") {
                scfg.ssd_cache_dir.clear();
            }
        }
        else if (a == "--ssd-cache-gb") scfg.ssd_cache_gb = std::atof(need("--ssd-cache-gb"));
        else if (a == "--mtp-draft") scfg.mtp_draft = std::atoi(need("--mtp-draft"));
        else if (a == "--max-thinking-tokens") scfg.max_thinking_tokens = std::atoi(need("--max-thinking-tokens"));
        else if (a == "--default-reasoning-effort") scfg.default_reasoning_effort = need("--default-reasoning-effort");
        else if (a == "--model-name") scfg.model_name = need("--model-name");
        else if (a == "--ple-mode") {
            std::string m = need("--ple-mode");
            scfg.ple_mode = (m == "resident") ? PleMode::kResident : PleMode::kMmap;
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }
    if (scfg.model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }
    if (!ssd_dir_explicit && scfg.ssd_cache_gb > 0.0) {
        if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
            scfg.ssd_cache_dir = std::string(home) + "/.cache/qwen4-metal/kv_cache";
        }
    }

    std::printf("[qwen4-server] Device: %s\n", metal_device_name().c_str());
    size_t free_b = 0, tot_b = 0;
    if (metal_query_memory(free_b, tot_b) && !chunk_explicit &&
        HloConfig::get().use_p5_chunk_1024 && tot_b >= (32ULL << 30)) {
        scfg.chunk = 1024;
    }
    Qwen4ServerEngine engine;
    std::string err;
    if (!engine.init(scfg, &err)) {
        std::fprintf(stderr, "[qwen4-server] Init failed: %s\n", err.c_str());
        return 1;
    }

    int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::perror("socket");
        engine.shutdown();
        return 1;
    }
    int reuse = 1;
    (void)setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(scfg.port));
    if (::inet_pton(AF_INET, scfg.host.c_str(), &addr.sin_addr) <= 0) {
        std::fprintf(stderr, "[qwen4-server] Invalid host IP: %s\n", scfg.host.c_str());
        ::close(listen_fd);
        engine.shutdown();
        return 1;
    }
    if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(listen_fd);
        engine.shutdown();
        return 1;
    }
    if (::listen(listen_fd, 64) < 0) {
        std::perror("listen");
        ::close(listen_fd);
        engine.shutdown();
        return 1;
    }

    std::printf("[qwen4-server] Listening on http://%s:%d (OpenAI /v1/chat/completions + tools/thinking, Anthropic /v1/messages, /health)\n",
                scfg.host.c_str(), scfg.port);

    while (!g_stop.load()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(listen_fd, &rfds);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 200000;
        int rv = ::select(listen_fd + 1, &rfds, nullptr, nullptr, &tv);
        if (rv <= 0) continue;

        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&caddr), &clen);
        if (cfd < 0) continue;
        std::thread(handle_client, cfd, &engine).detach();
    }

    std::printf("\n[qwen4-server] Shutting down cleanly...\n");
    ::close(listen_fd);
    engine.shutdown();
    return 0;
}
