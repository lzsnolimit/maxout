// Win32/POSIX OpenAI-Compatible 4-Way Fused Concurrent HTTP SSE Server for Qwen4-35B-A3B (RTX 4060 Ti 16 GB).
// Supports:
//   - GET  /health, /api/status, /v1/models
//   - POST /v1/chat/completions (streaming SSE & non-streaming JSON, Qwen4 <think> & XML <tool_call>)
//   - POST /v1/completions      (streaming SSE & non-streaming JSON)
//   - Continuous 4-way batching (Wave S2):
//       * C=1 greedy (0..268K ctx): 100% lossless CUDA-Graphed ADAPT-TREE (~192.6 tok/s)
//       * C=2..4 greedy (0..268K ctx): Fused CUDA-Graphed dynamic W*(K+1)<=16 1207 MTP
//       * C=1..4 sampled (temp > 0 / penalties, 0..268K ctx): Exact lossless GPU rejection-sampling 1207 MTP
//       * C=2..4 greedy:            100% lossless fused dynamic W*(K+1)<=16 1207 MTP + Suffix CUDA Graphs
//       * Non-greedy (temp > 0):    fused W-way Plain CUDA Graphs + host sampling
//   - Bounded 3-Tier CoW Hybrid Prefix Cache (VRAM CoW QSA + Host RAM + Shared 200 GiB NVMe SSD,
//     namespace-isolated `q4_<fp>/*.bin` compatible with Inkling-2-Mini's shared `kv_cache` pool)
//   - Dedicated async StreamOutbox & SSD Writer threads (zero socket or disk stalls on GPU loop)

#include "engine/qwen4_cuda_runner.hpp"
#include "maxout/json_lite.hpp"
#include "maxout/sampling.hpp"
#include "tokenizer/qwen4_tokenizer.hpp"
#include "serving_policy.hpp"

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <psapi.h>
using SocketFd = SOCKET;
static constexpr SocketFd kInvalidSocket = INVALID_SOCKET;
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using SocketFd = int;
static constexpr SocketFd kInvalidSocket = -1;
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using maxout::JsonValue;
using maxout::SamplingParams;
using maxout::parse_json;
using qwen4::Qwen4CudaRunner;
using qwen4::Qwen4Tokenizer;
using SlotCheckpoint = qwen4::Qwen4CudaRunner::SlotCheckpoint;
using qwen4::serving::CkptKind;
using qwen4::serving::common_prefix_len;

std::atomic<bool> g_stop{false};
std::atomic<SocketFd> g_listen_fd{kInvalidSocket};

void close_socket(SocketFd fd) {
    if (fd == kInvalidSocket) return;
#ifdef _WIN32
    ::closesocket(fd);
#else
    ::close(fd);
#endif
}

void shutdown_socket_rw(SocketFd fd) {
    if (fd == kInvalidSocket) return;
#ifdef _WIN32
    ::shutdown(fd, SD_BOTH);
#else
    ::shutdown(fd, SHUT_RDWR);
#endif
}

#ifdef _WIN32
BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        g_stop.store(true);
        SocketFd lfd = g_listen_fd.exchange(kInvalidSocket);
        close_socket(lfd);
        return TRUE;
    }
    return FALSE;
}
#else
void handle_signal(int) {
    g_stop.store(true);
    SocketFd lfd = g_listen_fd.exchange(kInvalidSocket);
    close_socket(lfd);
}
#endif

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

int64_t unix_sec() {
    using clock = std::chrono::system_clock;
    return std::chrono::duration_cast<std::chrono::seconds>(clock::now().time_since_epoch()).count();
}

double get_process_rss_mib() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, pmc.cb)) {
        return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x03ffu;
    uint32_t f = 0;
    if (exp == 0) {
        if (frac == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((frac & 0x0400u) == 0) { frac <<= 1; --exp; }
            frac &= 0x03ffu;
            f = sign | ((exp + 112) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (frac << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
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

size_t clamp_utf8_boundary(const std::string& s, size_t max_bytes) {
    if (max_bytes >= s.size()) return s.size();
    size_t n = max_bytes;
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) {
        --n;
    }
    return n;
}

bool send_all(SocketFd fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        int flags = 0;
#ifndef _WIN32
#ifdef MSG_NOSIGNAL
        flags = MSG_NOSIGNAL;
#endif
#endif
        int chunk = static_cast<int>(std::min<size_t>(len - off, 1U << 20));
        int n = static_cast<int>(::send(fd, data + off, chunk, flags));
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(SocketFd fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

std::string format_http_json(int status, const char* reason, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    return oss.str();
}

void send_http_json(SocketFd fd, int status, const char* reason, const std::string& body) {
    (void)send_str(fd, format_http_json(status, reason, body));
}

void send_http_no_content(SocketFd fd) {
    const std::string resp =
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n";
    (void)send_str(fd, resp);
}

std::string format_sse_headers() {
    return "HTTP/1.1 200 OK\r\n"
           "Content-Type: text/event-stream\r\n"
           "Cache-Control: no-cache\r\n"
           "Access-Control-Allow-Origin: *\r\n"
           "Connection: close\r\n"
           "X-Accel-Buffering: no\r\n\r\n";
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(SocketFd fd, HttpRequest& out) {
    std::string buf;
    buf.reserve(4096);
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    constexpr size_t kMaxHeader = 64 * 1024;
    constexpr size_t kMaxBody = 64 * 1024 * 1024;

    while (hdr_end == std::string::npos) {
        int n = static_cast<int>(::recv(fd, tmp, sizeof(tmp), 0));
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
                int n = static_cast<int>(::recv(fd, tmp, sizeof(tmp), 0));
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
                int n = static_cast<int>(::recv(fd, tmp, sizeof(tmp), 0));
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
        int n = static_cast<int>(::recv(fd, tmp, sizeof(tmp), 0));
        if (n <= 0) return false;
        out.body.append(tmp, static_cast<size_t>(n));
    }
    if (out.body.size() > content_length) out.body.resize(content_length);
    return true;
}

// -----------------------------------------------------------------------------
// Qwen4 Chat Template + <think> + XML <tool_call> Parser
// -----------------------------------------------------------------------------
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
                if (!cid.empty() && id_pos.find(cid) == id_pos.end()) id_pos[cid] = pos;
            }
            out.push_back(msgs[i++]);
            continue;
        }
        if (msgs[i].role != "tool") {
            out.push_back(msgs[i++]);
            continue;
        }
        struct ToolEntry { size_t order; size_t orig; const ChatMessage* msg; };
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

std::vector<int32_t> encode_messages_qwen4(
    const Qwen4Tokenizer& tok,
    const std::vector<ChatMessage>& raw_msgs,
    const std::vector<std::string>& tool_defs_json,
    bool enable_thinking,
    const std::string& reasoning_effort,
    std::vector<int>* out_turn_boundaries = nullptr,
    int* out_root_boundary = nullptr
) {
    std::vector<int32_t> ids;
    auto push_seg = [&](const std::string& s, bool allow_sp) {
        if (s.empty()) return;
        auto v = tok.encode(s, allow_sp);
        ids.insert(ids.end(), v.begin(), v.end());
    };

    std::vector<ChatMessage> msgs = normalize_qwen4_messages(raw_msgs);
    const std::string eff = reasoning_effort.empty() ? (enable_thinking ? "high" : "off") : reasoning_effort;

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

    bool in_leading_system = true;
    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        // Root of the prompt: the end of the leading system messages (effort line, tools, system prompt).
        if (in_leading_system && m.role != "system") {
            in_leading_system = false;
            if (out_root_boundary) *out_root_boundary = static_cast<int>(ids.size());
        }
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
        if (out_turn_boundaries && ids.size() >= 16) {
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

struct ParsedAssistantOutput {
    std::string reasoning;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
};

bool parse_qwen4_xml_tool_call(
    const std::string& inner,
    const ToolParamTypeMap& param_types,
    std::string& out_name,
    std::string& out_args_json
) {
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
    if (auto it = param_types.find(out_name); it != param_types.end()) fn_schema = &it->second;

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
        if (!key.empty()) params.emplace_back(std::move(key), std::move(val));
        cur = p_close + 12;
    }

    std::string j = "{";
    for (size_t i = 0; i < params.size(); ++i) {
        if (i > 0) j += ",";
        const std::string& k = params[i].first;
        const std::string& v = params[i].second;
        j += "\"" + json_escape(k) + "\":";
        bool force_string = false;
        if (fn_schema) {
            auto pit = fn_schema->find(k);
            if (pit != fn_schema->end() && pit->second == "string") force_string = true;
        }
        if (force_string) {
            j += "\"" + json_escape(v) + "\"";
        } else {
            JsonValue jv;
            if (!v.empty() && parse_json(v, jv, nullptr)) j += json_serialize(jv);
            else j += "\"" + json_escape(v) + "\"";
        }
    }
    j += "}";
    out_args_json = std::move(j);
    return true;
}

ParsedAssistantOutput parse_assistant_output(
    const std::string& raw,
    bool thinking_opened,
    uint64_t req_id,
    const ToolParamTypeMap& param_types
) {
    ParsedAssistantOutput out;
    std::string rest = raw;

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

    while (!out.content.empty() && (out.content.back() == '\n' || out.content.back() == ' ')) {
        if (!out.tool_calls.empty()) out.content.pop_back();
        else break;
    }
    return out;
}

// -----------------------------------------------------------------------------
// 3-Tier CoW Hybrid Prefix Cache (VRAM CoW <-> Host RAM <-> Shared NVMe SSD)
// Compatible with Inkling-2-Mini's shared 200 GiB `kv_cache/<ns>/*.bin` pool:
//   - Qwen4 stores files in `<ssd_dir>/q4_<hex16(model_fp)>/q4_<hex16(tok_hash)>_<len>.bin`
//   - Accounts sibling `<other_ns>/*.bin` as foreign bytes in the shared LRU budget!
// -----------------------------------------------------------------------------
struct HybridPrefixEntry {
    std::vector<int32_t> tokens;
    SlotCheckpoint ckpt;
    uint64_t lru_tick = 0;
    CkptKind kind = CkptKind::kRoot;
};

// Identity of one RAM checkpoint (length + token hash); len 0 = none.
struct CkptRef {
    size_t len = 0;
    uint64_t hash = 0;
    CkptKind kind = CkptKind::kRoot;
};


struct SsdPrefixEntry {
    std::vector<int32_t> tokens;
    uint64_t token_hash = 0;
    std::string path;
    uint64_t file_bytes = 0;
    uint64_t lru_tick = 0;
};

struct ForeignSsdEntry {
    std::string path;
    uint64_t file_bytes = 0;
    uint64_t lru_tick = 0;
};

struct SsdWriteJob {
    std::string key;
    std::string path;
    Qwen4CudaRunner::SsdCheckpointPayload payload;
};

struct SsdCacheTelemetry {
    bool enabled = false;
    std::string dir;
    std::string ns_name;
    size_t entries = 0;
    size_t foreign_files = 0;
    double own_disk_mib = 0.0;
    double foreign_disk_mib = 0.0;
    double total_disk_mib = 0.0;
    double budget_mib = 0.0;
    uint64_t hits = 0;
    uint64_t writes = 0;
    uint64_t evictions = 0;
    uint64_t reused_tokens = 0;
    size_t pending_writes = 0;
};

static uint64_t file_mtime_u64(const std::filesystem::path& p) {
    std::error_code ec;
    auto ft = std::filesystem::last_write_time(p, ec);
    if (ec) return 0;
    return static_cast<uint64_t>(ft.time_since_epoch().count());
}

static std::string hex16_u64(uint64_t v) {
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

static bool str_ends_with(const std::string& s, const char* suf) {
    const size_t slen = std::strlen(suf);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suf) == 0;
}

class HybridPrefixCache {
public:
    static constexpr size_t kMaxPendingSsdWrites = 2;
    static constexpr uint64_t kDriveFreeReserveBytes = 4ULL << 30;  // Keep >= 4 GiB free on drive

    explicit HybridPrefixCache(size_t ram_budget_bytes) : ram_budget_bytes_(ram_budget_bytes) {}

    ~HybridPrefixCache() {
        stop_ssd_writer();
    }

    bool init_ssd(const std::string& root_dir, uint64_t budget_bytes, uint64_t model_fp) {
        stop_ssd_writer();
        if (root_dir.empty() || root_dir == "off" || root_dir == "none" || budget_bytes == 0 || model_fp == 0) {
            return false;
        }
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path root_p(root_dir);
        const std::string ns_name = "q4_" + hex16_u64(model_fp);
        const fs::path ns_p = root_p / ns_name;
        fs::create_directories(ns_p, ec);
        if (ec) {
            std::fprintf(stderr, "[SSD-CACHE] Failed to create '%s': %s\n", ns_p.string().c_str(), ec.message().c_str());
            return false;
        }

        std::lock_guard<std::mutex> lk(ssd_index_mu_);
        ssd_root_dir_ = root_p.string();
        ssd_ns_name_ = ns_name;
        ssd_ns_dir_ = ns_p.string();
        ssd_model_fp_ = model_fp;
        ssd_entries_.clear();
        foreign_entries_.clear();
        ssd_own_bytes_ = 0;
        ssd_foreign_bytes_ = 0;
        ssd_tick_ = 0;

        // Scan shared root: index our namespace `q4_<fp>/*.bin` + account sibling `<other>/*.bin` as foreign!
        // Use separate error_code instances per iterator and per-file op so a transient file error never aborts scanning.
        struct ScannedOwn { uint64_t mt; SsdPrefixEntry e; };
        struct ScannedFor { uint64_t mt; ForeignSsdEntry e; };
        std::vector<ScannedOwn> own_list;
        std::vector<ScannedFor> for_list;

        std::error_code outer_ec;
        for (fs::directory_iterator dit(root_p, outer_ec), dend; !outer_ec && dit != dend; dit.increment(outer_ec)) {
            const auto& de = *dit;
            std::error_code de_ec;
            const std::string dname = de.path().filename().string();
            if (de.is_regular_file(de_ec) && !de_ec) {
                if (str_ends_with(dname, ".tmp")) {
                    std::error_code rm_ec;
                    fs::remove(de.path(), rm_ec);
                }
                continue;
            }
            de_ec.clear();
            if (!de.is_directory(de_ec) || de_ec) continue;
            const bool is_ours = (dname == ns_name);
            std::error_code inner_ec;
            for (fs::directory_iterator fit(de.path(), inner_ec), fend; !inner_ec && fit != fend; fit.increment(inner_ec)) {
                const auto& fe = *fit;
                std::error_code fe_ec;
                if (!fe.is_regular_file(fe_ec) || fe_ec) continue;
                const std::string fname = fe.path().filename().string();
                const std::string fpath = fe.path().string();
                if (is_ours && str_ends_with(fname, ".tmp")) {
                    std::error_code rm_ec;
                    fs::remove(fe.path(), rm_ec);
                    continue;
                }
                if (!str_ends_with(fname, ".bin")) continue;
                fe_ec.clear();
                const uint64_t fsz = fe.file_size(fe_ec);
                if (fe_ec) continue;
                const uint64_t mt = file_mtime_u64(fe.path());
                if (!is_ours) {
                    for_list.push_back(ScannedFor{mt, ForeignSsdEntry{fpath, fsz, 0}});
                    continue;
                }
                std::vector<int32_t> toks;
                uint64_t checked_sz = 0;
                if (!Qwen4CudaRunner::peek_ssd_checkpoint_file(fpath, model_fp, toks, checked_sz, nullptr)) {
                    std::error_code rm_ec;
                    fs::remove(fe.path(), rm_ec);
                    continue;
                }
                const uint64_t th = Qwen4CudaRunner::hash_tokens_fnv1a(toks.data(), toks.size());
                own_list.push_back(ScannedOwn{mt, SsdPrefixEntry{std::move(toks), th, fpath, checked_sz, 0}});
            }
        }

        // Order by mtime ascending so oldest entries get lowest LRU ticks!
        std::sort(own_list.begin(), own_list.end(), [](const ScannedOwn& a, const ScannedOwn& b) { return a.mt < b.mt; });
        std::sort(for_list.begin(), for_list.end(), [](const ScannedFor& a, const ScannedFor& b) { return a.mt < b.mt; });
        size_t oi = 0, fi = 0;
        while (oi < own_list.size() || fi < for_list.size()) {
            bool pick_own = (fi >= for_list.size()) || (oi < own_list.size() && own_list[oi].mt <= for_list[fi].mt);
            if (pick_own) {
                auto& item = own_list[oi++];
                item.e.lru_tick = ++ssd_tick_;
                ssd_own_bytes_ += item.e.file_bytes;
                ssd_entries_.push_back(std::move(item.e));
            } else {
                auto& item = for_list[fi++];
                item.e.lru_tick = ++ssd_tick_;
                ssd_foreign_bytes_ += item.e.file_bytes;
                foreign_entries_.push_back(std::move(item.e));
            }
        }

        // Compute effective budget respecting drive free-space reserve (existing cache bytes already occupy disk!)
        const uint64_t existing_total = ssd_own_bytes_ + ssd_foreign_bytes_;
        uint64_t eff_budget = budget_bytes;
        fs::space_info sp = fs::space(root_p, ec);
        if (!ec) {
            const uint64_t max_safe = (sp.available + existing_total > kDriveFreeReserveBytes)
                                          ? (sp.available + existing_total - kDriveFreeReserveBytes)
                                          : 0ULL;
            if (max_safe < eff_budget) eff_budget = max_safe;
        }
        ssd_budget_bytes_ = eff_budget;
        evict_ssd_lru_locked(0);

        ssd_enabled_ = (ssd_budget_bytes_ > 0);
        if (ssd_enabled_) {
            ssd_stop_ = false;
            ssd_writer_thread_ = std::thread(&HybridPrefixCache::ssd_writer_loop, this);
        }
        std::printf("[SSD-CACHE] Ready dir=%s ns=%s | own=%zu (%.1f MiB) foreign=%zu (%.1f MiB) budget=%.1f GiB\n",
                    ssd_root_dir_.c_str(), ssd_ns_name_.c_str(),
                    ssd_entries_.size(), ssd_own_bytes_ / (1024.0 * 1024.0),
                    foreign_entries_.size(), ssd_foreign_bytes_ / (1024.0 * 1024.0),
                    ssd_budget_bytes_ / (1024.0 * 1024.0 * 1024.0));
        return ssd_enabled_;
    }

    void shutdown(Qwen4CudaRunner& runner) {
        stop_ssd_writer();
        for (auto& e : entries_) runner.release_checkpoint(e.ckpt);
        entries_.clear();
        ram_used_bytes_ = 0;
    }

    // Length of the longest RAM / SSD prefix that restore_longest_match() can use for this prompt (no side effect).
    size_t longest_match_len(const std::vector<int32_t>& prompt_ids) const {
        size_t best = 0;
        for (const auto& e : entries_) {
            const size_t n = e.tokens.size();
            if (n == 0 || n >= prompt_ids.size() || n <= best) continue;
            if (std::memcmp(e.tokens.data(), prompt_ids.data(), n * sizeof(int32_t)) == 0) best = n;
        }
        if (ssd_enabled_) {
            std::lock_guard<std::mutex> lk(ssd_index_mu_);
            for (const auto& se : ssd_entries_) {
                const size_t n = se.tokens.size();
                if (n == 0 || n >= prompt_ids.size() || n <= best) continue;
                if (std::memcmp(se.tokens.data(), prompt_ids.data(), n * sizeof(int32_t)) == 0) best = n;
            }
        }
        return best;
    }

    // Restore longest exact prefix strictly shorter than prompt across Tier-1/2 RAM and Tier-3 SSD!
    // Returns cached token count (>0 on hit, 0 on miss). out_ref gets the identity of the RAM entry that was used.
    int restore_longest_match(Qwen4CudaRunner& runner, int slot_id, const std::vector<int32_t>& prompt_ids,
                              CkptRef* out_ref = nullptr) {
        if (out_ref) *out_ref = CkptRef{};
        auto find_best_ram = [&]() -> HybridPrefixEntry* {
            HybridPrefixEntry* best = nullptr;
            size_t best_len = 0;
            for (auto& e : entries_) {
                const size_t n = e.tokens.size();
                if (n == 0 || n >= prompt_ids.size() || n <= best_len) continue;
                if (std::memcmp(e.tokens.data(), prompt_ids.data(), n * sizeof(int32_t)) == 0) {
                    best = &e;
                    best_len = n;
                }
            }
            return best;
        };

        // 1. Measure best RAM length (do NOT hold raw pointer across ensure_free_kv_pages!)
        HybridPrefixEntry* init_ram = find_best_ram();
        const size_t best_ram_len = init_ram ? init_ram->tokens.size() : 0;

        // 2. Check SSD tier (only if SSD could strictly beat RAM!)
        std::string best_ssd_path;
        std::vector<int32_t> best_ssd_tokens;
        size_t best_ssd_len = 0;
        if (ssd_enabled_) {
            std::lock_guard<std::mutex> lk(ssd_index_mu_);
            SsdPrefixEntry* best_ssd = nullptr;
            for (auto& se : ssd_entries_) {
                const size_t n = se.tokens.size();
                if (n == 0 || n >= prompt_ids.size() || n <= best_ram_len || n <= best_ssd_len) continue;
                if (std::memcmp(se.tokens.data(), prompt_ids.data(), n * sizeof(int32_t)) == 0) {
                    best_ssd = &se;
                    best_ssd_len = n;
                }
            }
            if (best_ssd) {
                best_ssd->lru_tick = ++ssd_tick_;
                best_ssd_path = best_ssd->path;
                best_ssd_tokens = best_ssd->tokens;
                active_read_path_ = best_ssd_path;
            }
        }

        // 3. Try strictly longer SSD match first (promotes hit back into RAM+VRAM CoW tier!)
        if (!best_ssd_path.empty()) {
            const int need_pages = static_cast<int>((best_ssd_len + 15) / 16);
            ensure_free_kv_pages(runner, need_pages + 32);

            bool loaded = false;
            bool file_invalid = false;
            SlotCheckpoint promoted;
            if (runner.kv_pool().free_page_count() >= need_pages) {
                std::string serr;
                loaded = runner.load_ssd_checkpoint_to_slot(slot_id, best_ssd_path, &promoted, &serr, &file_invalid);
            }
            {
                std::lock_guard<std::mutex> lk(ssd_index_mu_);
                active_read_path_.clear();
                if (!loaded && file_invalid) {
                    // Only unlink/drop when the on-disk file itself failed validation (never on transient VRAM pressure!)
                    for (size_t i = 0; i < ssd_entries_.size(); ++i) {
                        if (ssd_entries_[i].path == best_ssd_path) {
                            if (ssd_own_bytes_ >= ssd_entries_[i].file_bytes) ssd_own_bytes_ -= ssd_entries_[i].file_bytes;
                            else ssd_own_bytes_ = 0;
                            ssd_entries_.erase(ssd_entries_.begin() + static_cast<ptrdiff_t>(i));
                            break;
                        }
                    }
                    std::error_code rm_ec;
                    std::filesystem::remove(std::filesystem::path(best_ssd_path), rm_ec);
                }
            }
            if (loaded) {
                runner.seed_slot_suffix(slot_id, best_ssd_tokens.data(), static_cast<int>(best_ssd_tokens.size()));
                promote_ram_checkpoint(runner, best_ssd_tokens, std::move(promoted));
                {
                    std::lock_guard<std::mutex> lk(ssd_index_mu_);
                    ++ssd_hits_;
                    ssd_reused_tokens_ += best_ssd_len;
                }
                ++hits_;
                reused_tokens_ += best_ssd_len;
                return static_cast<int>(best_ssd_len);
            }
        }

        // 4. Re-resolve RAM CoW tier (entries_ may have been mutated by ensure_free_kv_pages above!)
        if (HybridPrefixEntry* best_ram = find_best_ram()) {
            const size_t ram_len = best_ram->tokens.size();
            std::string rerr;
            if (runner.restore_slot_checkpoint(slot_id, best_ram->ckpt, &rerr)) {
                best_ram->lru_tick = ++tick_;
                if (out_ref) {
                    out_ref->len = ram_len;
                    out_ref->hash = Qwen4CudaRunner::hash_tokens_fnv1a(best_ram->tokens.data(), ram_len);
                    out_ref->kind = best_ram->kind;
                }
                runner.seed_slot_suffix(slot_id, best_ram->tokens.data(), static_cast<int>(ram_len));
                ++hits_;
                reused_tokens_ += ram_len;
                return static_cast<int>(ram_len);
            }
        }

        ++misses_;
        return 0;
    }

    bool insert(Qwen4CudaRunner& runner, int slot_id, const std::vector<int32_t>& prefix_tokens,
                CkptKind kind = CkptKind::kRoot) {
        if ((ram_budget_bytes_ == 0 && !ssd_enabled_) || prefix_tokens.size() < 16) return false;

        SlotCheckpoint* existing_ram = nullptr;
        for (auto& e : entries_) {
            if (e.tokens == prefix_tokens) {
                e.lru_tick = ++tick_;
                if (static_cast<uint8_t>(kind) < static_cast<uint8_t>(e.kind)) e.kind = kind;
                existing_ram = &e.ckpt;
                break;
            }
        }
        if (existing_ram) {
            maybe_enqueue_ssd(runner, *existing_ram, prefix_tokens);
            return true;
        }

        SlotCheckpoint ckpt;
        if (!runner.export_slot_checkpoint(slot_id, ckpt, nullptr)) return false;

        // Enqueue async SSD snapshot BEFORE releasing/evicting ckpt!
        maybe_enqueue_ssd(runner, ckpt, prefix_tokens);

        const size_t bytes = ckpt.host_bytes();
        if (ram_budget_bytes_ == 0 || bytes > ram_budget_bytes_) {
            runner.release_checkpoint(ckpt);
            return ssd_enabled_;
        }
        while (!entries_.empty() && (ram_used_bytes_ + bytes > ram_budget_bytes_)) {
            evict_oldest(runner);
        }
        ram_used_bytes_ += bytes;
        entries_.push_back(HybridPrefixEntry{prefix_tokens, std::move(ckpt), ++tick_, kind});
        return true;
    }

    // Drops the RAM entry with this identity if it is a tail checkpoint (a newer tail of the same conversation
    // replaces it). Returns true if an entry was dropped.
    bool erase_tail(Qwen4CudaRunner& runner, const CkptRef& ref) {
        if (ref.len == 0) return false;
        for (size_t i = 0; i < entries_.size(); ++i) {
            auto& e = entries_[i];
            if (e.kind != CkptKind::kTail || e.tokens.size() != ref.len) continue;
            if (Qwen4CudaRunner::hash_tokens_fnv1a(e.tokens.data(), e.tokens.size()) != ref.hash) continue;
            const size_t bytes = e.ckpt.host_bytes();
            runner.release_checkpoint(e.ckpt);
            ram_used_bytes_ = (ram_used_bytes_ >= bytes) ? (ram_used_bytes_ - bytes) : 0;
            entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(i));
            ++tail_replacements_;
            return true;
        }
        return false;
    }

    // Frees KV pages: evicts RAM checkpoints and parked slots, the least recently used first.
    void ensure_free_kv_pages(Qwen4CudaRunner& runner, int min_free_pages) {
        while (runner.kv_pool().free_page_count() < min_free_pages) {
            uint64_t entry_tick = UINT64_MAX;
            for (const auto& e : entries_) entry_tick = std::min(entry_tick, e.lru_tick);
            const uint64_t parked_tick = parked_oldest_tick ? parked_oldest_tick() : UINT64_MAX;
            if (entry_tick == UINT64_MAX && parked_tick == UINT64_MAX) break;
            if (parked_tick < entry_tick) {
                if (!parked_evict_oldest || !parked_evict_oldest()) {
                    if (entries_.empty()) break;
                    evict_oldest(runner);
                }
            } else {
                evict_oldest(runner);
            }
        }
    }

    // Parked slots share the LRU clock of the RAM checkpoints (set by the scheduler).
    std::function<uint64_t()> parked_oldest_tick;
    std::function<bool()> parked_evict_oldest;
    uint64_t bump_tick() { return ++tick_; }
    uint64_t ram_evictions() const { return ram_evictions_; }
    uint64_t tail_replacements() const { return tail_replacements_; }

    size_t entry_count() const { return entries_.size(); }
    size_t ram_used_bytes() const { return ram_used_bytes_; }
    size_t ram_budget_bytes() const { return ram_budget_bytes_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t reused_tokens() const { return reused_tokens_; }

    SsdCacheTelemetry ssd_telemetry() const {
        SsdCacheTelemetry t{};
        std::lock_guard<std::mutex> lk(ssd_index_mu_);
        t.enabled = ssd_enabled_;
        t.dir = ssd_root_dir_;
        t.ns_name = ssd_ns_name_;
        t.entries = ssd_entries_.size();
        t.foreign_files = foreign_entries_.size();
        t.own_disk_mib = ssd_own_bytes_ / (1024.0 * 1024.0);
        t.foreign_disk_mib = ssd_foreign_bytes_ / (1024.0 * 1024.0);
        t.total_disk_mib = (ssd_own_bytes_ + ssd_foreign_bytes_) / (1024.0 * 1024.0);
        t.budget_mib = ssd_budget_bytes_ / (1024.0 * 1024.0);
        t.hits = ssd_hits_;
        t.writes = ssd_writes_;
        t.evictions = ssd_evictions_;
        t.reused_tokens = ssd_reused_tokens_;
        {
            std::lock_guard<std::mutex> qlk(ssd_queue_mu_);
            t.pending_writes = ssd_queue_.size();
        }
        return t;
    }

private:
    void promote_ram_checkpoint(Qwen4CudaRunner& runner, const std::vector<int32_t>& tokens, SlotCheckpoint ckpt) {
        const size_t bytes = ckpt.host_bytes();
        if (ram_budget_bytes_ == 0 || bytes > ram_budget_bytes_) {
            runner.release_checkpoint(ckpt);
            return;
        }
        for (auto& e : entries_) {
            if (e.tokens == tokens) {
                e.lru_tick = ++tick_;
                runner.release_checkpoint(ckpt);
                return;
            }
        }
        while (!entries_.empty() && (ram_used_bytes_ + bytes > ram_budget_bytes_)) {
            evict_oldest(runner);
        }
        ram_used_bytes_ += bytes;
        entries_.push_back(HybridPrefixEntry{tokens, std::move(ckpt), ++tick_});
    }

    void maybe_enqueue_ssd(Qwen4CudaRunner& runner, const SlotCheckpoint& ckpt, const std::vector<int32_t>& tokens) {
        if (!ssd_enabled_) return;
        const uint64_t th = Qwen4CudaRunner::hash_tokens_fnv1a(tokens.data(), tokens.size());
        const std::string key = hex16_u64(th) + "_" + std::to_string(tokens.size());
        {
            std::lock_guard<std::mutex> lk(ssd_index_mu_);
            for (auto& se : ssd_entries_) {
                if (se.token_hash == th && se.tokens == tokens) {
                    se.lru_tick = ++ssd_tick_;
                    return;
                }
            }
        }
        {
            std::lock_guard<std::mutex> qlk(ssd_queue_mu_);
            if (ssd_queue_.size() >= kMaxPendingSsdWrites || pending_ssd_keys_.count(key)) return;
        }
        Qwen4CudaRunner::SsdCheckpointPayload snap;
        if (!runner.snapshot_checkpoint_for_ssd(ckpt, tokens, snap, nullptr)) return;

        const std::string fpath = (std::filesystem::path(ssd_ns_dir_) / ("q4_" + key + ".bin")).string();
        {
            std::lock_guard<std::mutex> qlk(ssd_queue_mu_);
            if (ssd_queue_.size() >= kMaxPendingSsdWrites || pending_ssd_keys_.count(key)) return;
            pending_ssd_keys_.insert(key);
            ssd_queue_.push_back(SsdWriteJob{key, fpath, std::move(snap)});
        }
        ssd_queue_cv_.notify_one();
    }

    bool evict_ssd_lru_locked(uint64_t extra_bytes_needed) {
        if (extra_bytes_needed > ssd_budget_bytes_) return false;
        while (ssd_own_bytes_ + ssd_foreign_bytes_ + extra_bytes_needed > ssd_budget_bytes_) {
            size_t best_own = ssd_entries_.size();
            uint64_t best_own_tick = UINT64_MAX;
            for (size_t i = 0; i < ssd_entries_.size(); ++i) {
                if (ssd_entries_[i].path == active_read_path_) continue;
                if (ssd_entries_[i].lru_tick < best_own_tick) {
                    best_own_tick = ssd_entries_[i].lru_tick;
                    best_own = i;
                }
            }
            size_t best_for = foreign_entries_.size();
            uint64_t best_for_tick = UINT64_MAX;
            for (size_t i = 0; i < foreign_entries_.size(); ++i) {
                if (foreign_entries_[i].lru_tick < best_for_tick) {
                    best_for_tick = foreign_entries_[i].lru_tick;
                    best_for = i;
                }
            }
            if (best_own == ssd_entries_.size() && best_for == foreign_entries_.size()) break;

            std::error_code rm_ec;
            if (best_for < foreign_entries_.size() &&
                (best_own == ssd_entries_.size() || best_for_tick <= best_own_tick)) {
                auto& fe = foreign_entries_[best_for];
                std::filesystem::remove(std::filesystem::path(fe.path), rm_ec);
                if (ssd_foreign_bytes_ >= fe.file_bytes) ssd_foreign_bytes_ -= fe.file_bytes;
                else ssd_foreign_bytes_ = 0;
                foreign_entries_.erase(foreign_entries_.begin() + static_cast<ptrdiff_t>(best_for));
                ++ssd_evictions_;
            } else {
                auto& oe = ssd_entries_[best_own];
                std::filesystem::remove(std::filesystem::path(oe.path), rm_ec);
                if (ssd_own_bytes_ >= oe.file_bytes) ssd_own_bytes_ -= oe.file_bytes;
                else ssd_own_bytes_ = 0;
                ssd_entries_.erase(ssd_entries_.begin() + static_cast<ptrdiff_t>(best_own));
                ++ssd_evictions_;
            }
        }
        return (ssd_own_bytes_ + ssd_foreign_bytes_ + extra_bytes_needed <= ssd_budget_bytes_);
    }

    void ssd_writer_loop() {
        while (true) {
            SsdWriteJob job;
            {
                std::unique_lock<std::mutex> qlk(ssd_queue_mu_);
                ssd_queue_cv_.wait(qlk, [&]() { return !ssd_queue_.empty() || ssd_stop_; });
                if (ssd_queue_.empty() && ssd_stop_) break;
                job = std::move(ssd_queue_.front());
                ssd_queue_.pop_front();
            }

            // Pre-check budget & evict BEFORE writing so an oversized checkpoint NEVER wipes the shared pool
            // and disk usage never spikes above ssd_budget_bytes_ or eats into the 4 GiB drive reserve!
            const uint64_t est_bytes = Qwen4CudaRunner::estimate_ssd_checkpoint_bytes(job.payload);
            bool can_write = false;
            {
                std::lock_guard<std::mutex> lk(ssd_index_mu_);
                uint64_t prev_same_bytes = 0;
                for (const auto& se : ssd_entries_) {
                    if (se.path == job.path) { prev_same_bytes = se.file_bytes; break; }
                }
                const uint64_t delta = (est_bytes > prev_same_bytes) ? (est_bytes - prev_same_bytes) : 0ULL;
                if (est_bytes <= ssd_budget_bytes_ && evict_ssd_lru_locked(delta)) {
                    can_write = true;
                }
            }

            if (can_write) {
                size_t written_bytes = 0;
                std::string werr;
                const bool ok = Qwen4CudaRunner::write_ssd_checkpoint_file(job.payload, job.path, &written_bytes, &werr);
                if (ok) {
                    const uint64_t th = Qwen4CudaRunner::hash_tokens_fnv1a(job.payload.tokens.data(), job.payload.tokens.size());
                    std::lock_guard<std::mutex> lk(ssd_index_mu_);
                    bool replaced = false;
                    for (auto& se : ssd_entries_) {
                        if (se.path == job.path) {
                            if (ssd_own_bytes_ >= se.file_bytes) ssd_own_bytes_ -= se.file_bytes;
                            else ssd_own_bytes_ = 0;
                            se.tokens = std::move(job.payload.tokens);
                            se.token_hash = th;
                            se.file_bytes = written_bytes;
                            se.lru_tick = ++ssd_tick_;
                            ssd_own_bytes_ += written_bytes;
                            replaced = true;
                            break;
                        }
                    }
                    if (!replaced) {
                        if (written_bytes <= ssd_budget_bytes_ && evict_ssd_lru_locked(written_bytes)) {
                            ssd_own_bytes_ += written_bytes;
                            ssd_entries_.push_back(SsdPrefixEntry{
                                std::move(job.payload.tokens), th, job.path, written_bytes, ++ssd_tick_
                            });
                            ++ssd_writes_;
                        } else {
                            std::error_code rm_ec;
                            std::filesystem::remove(std::filesystem::path(job.path), rm_ec);
                        }
                    } else {
                        evict_ssd_lru_locked(0);
                        ++ssd_writes_;
                    }
                }
            }

            {
                std::lock_guard<std::mutex> qlk(ssd_queue_mu_);
                pending_ssd_keys_.erase(job.key);
            }
        }
    }

    void stop_ssd_writer() {
        {
            std::lock_guard<std::mutex> qlk(ssd_queue_mu_);
            ssd_stop_ = true;
        }
        ssd_queue_cv_.notify_all();
        if (ssd_writer_thread_.joinable()) ssd_writer_thread_.join();
        ssd_enabled_ = false;
    }

    void evict_oldest(Qwen4CudaRunner& runner) {
        if (entries_.empty()) return;
        size_t victim = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].lru_tick < entries_[victim].lru_tick) victim = i;
        }
        const size_t bytes = entries_[victim].ckpt.host_bytes();
        runner.release_checkpoint(entries_[victim].ckpt);
        if (ram_used_bytes_ >= bytes) ram_used_bytes_ -= bytes;
        else ram_used_bytes_ = 0;
        entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(victim));
        ++ram_evictions_;
    }

    size_t ram_budget_bytes_ = 0;
    size_t ram_used_bytes_ = 0;
    uint64_t tick_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t reused_tokens_ = 0;
    uint64_t ram_evictions_ = 0;
    uint64_t tail_replacements_ = 0;
    std::vector<HybridPrefixEntry> entries_;

    // Tier-3 SSD state
    bool ssd_enabled_ = false;
    std::string ssd_root_dir_;
    std::string ssd_ns_name_;
    std::string ssd_ns_dir_;
    uint64_t ssd_model_fp_ = 0;
    uint64_t ssd_budget_bytes_ = 0;
    mutable std::mutex ssd_index_mu_;
    uint64_t ssd_own_bytes_ = 0;
    uint64_t ssd_foreign_bytes_ = 0;
    uint64_t ssd_tick_ = 0;
    uint64_t ssd_hits_ = 0;
    uint64_t ssd_writes_ = 0;
    uint64_t ssd_evictions_ = 0;
    uint64_t ssd_reused_tokens_ = 0;
    std::string active_read_path_;
    std::vector<SsdPrefixEntry> ssd_entries_;
    std::vector<ForeignSsdEntry> foreign_entries_;

    mutable std::mutex ssd_queue_mu_;
    std::condition_variable ssd_queue_cv_;
    std::deque<SsdWriteJob> ssd_queue_;
    std::unordered_set<std::string> pending_ssd_keys_;
    bool ssd_stop_ = false;
    std::thread ssd_writer_thread_;
};

// -----------------------------------------------------------------------------
// Request / Slot / Scheduler State
// -----------------------------------------------------------------------------
struct PendingRequest {
    uint64_t req_id = 0;
    SocketFd client_fd = kInvalidSocket;
    bool is_chat = true;
    bool stream = false;
    bool include_usage = false;
    bool enable_thinking = false;
    int max_thinking_tokens = 0;  // 0 = unlimited; >0 injects </think> once thinking budget is reached
    bool has_tools = false;
    ToolParamTypeMap tool_param_types;
    std::string model_name;
    std::vector<int32_t> prompt_ids;
    std::vector<int> turn_boundaries;
    int root_boundary = -1;   // end of the leading system messages of a chat prompt
    int max_tokens = 256;
    SamplingParams sp{};
    std::vector<std::string> stop_seqs;
    double enqueue_ms = 0.0;

    std::atomic<bool> cancelled{false};
    std::mutex done_mu;
    std::condition_variable done_cv;
    bool done = false;
    bool ok = false;
    int http_status = 200;
    std::string err_msg;
    std::string full_text;
    std::string finish_reason = "stop";
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;

    // Per-request timeline (written by the handler thread before the enqueue, then by the scheduler thread).
    struct Trace {
        size_t body_bytes = 0;
        double recv_ms = 0.0;        // accept -> body complete
        double parse_ms = 0.0;       // JSON parse
        double tokenize_ms = 0.0;    // chat template + tokenizer
        double admit_at_ms = 0.0;    // enqueue -> slot assigned
        double admit_ms = 0.0;       // page eviction + restore / reset at admission
        int reuse_kind = 0;          // 0 none, 1 RAM/SSD checkpoint, 2 parked slot, 3 checkpoint found at the first chunk
        int chunks = 0;
        double prefill_ms = 0.0;     // sum of forward_tokens of this request
        int prefill_tokens = 0;
        int ckpts = 0;
        double ckpt_ms = 0.0;        // sum of checkpoint inserts
        double prefill_done_at_ms = 0.0;  // enqueue -> last prefill chunk done
        uint64_t rounds = 0;
        double decode_call_ms = 0.0; // sum of the decode calls this request was part of
        int park_cand_lcp = 0;       // best parked slot: common prefix with this prompt
        int park_cand_hist = 0;      //   its token history length
        int park_cand_prompt = 0;    //   the prompt length of the request that it served
    } tr;
};

enum class SlotPhase { kIdle, kPrefilling, kDecoding };

struct ActiveSlot {
    int slot_id = 0;
    bool busy = false;
    SlotPhase phase = SlotPhase::kIdle;
    bool sse_started = false;
    std::shared_ptr<PendingRequest> req;
    int prefill_cursor = 0;
    std::vector<int> ckpt_targets;
    std::vector<CkptKind> ckpt_kinds;
    size_t ckpt_idx = 0;
    int32_t current_tok = 0;
    int generated_tokens = 0;
    uint64_t decode_rounds = 0;
    std::unordered_map<int32_t, int> token_counts;
    std::string utf8_buf;
    std::string stop_hold_buf;
    size_t max_stop_len = 0;
    std::string full_text;
    std::string finish_reason = "stop";
    bool in_thinking = false;
    bool thinking_budget_open = false;
    int thinking_tokens = 0;
    bool force_think_end = false;
    bool in_tool_call = false;
    std::string tag_buf;
    double start_ms = 0.0;
    double first_tok_ms = 0.0;
    bool got_first_tok = false;

    // Tokens that the model state of this slot has consumed after the prompt (decode rounds).
    std::vector<int32_t> gen_fed;
    bool prefill_started = false;
    double last_prefill_ms = 0.0;
    CkptRef prev_tail;            // tail checkpoint that this conversation continues from
    // Parked slot: the request ended, the model state is kept for the next turn of the same conversation.
    bool parked = false;
    std::vector<int32_t> hist;    // all tokens in the kept state
    int hist_prompt_len = 0;
    uint64_t park_tick = 0;
};

// Scheduler counters (scheduler thread; a copy goes to ServerStats).
struct SchedCounters {
    uint64_t ticks = 0;
    uint64_t prefill_chunks = 0;
    uint64_t prefill_tokens = 0;
    double prefill_ms = 0.0;
    uint64_t dec_rounds[5] = {};      // by number of streams in the call (index 1..4)
    uint64_t dec_tokens[5] = {};
    double dec_ms[5] = {};
    uint64_t c1_rounds_after_prefill = 0;  // 1-stream rounds in a tick that also ran a prefill chunk
    double c1_ms_after_prefill = 0.0;
    double admit_ms = 0.0;
    double ckpt_ms = 0.0;
    uint64_t ckpts = 0;
    double finish_ms = 0.0;
    uint64_t park_hits = 0;
    uint64_t park_reused_tokens = 0;
    uint64_t park_stores = 0;
    uint64_t park_evictions = 0;
    uint64_t park_state_mismatch = 0;
    uint64_t late_probe_hits = 0;
    uint64_t srpt_picks = 0;          // prefill chunks given to a slot that is not the first prefilling slot
    uint64_t aged_picks = 0;
};

struct ServerStats {
    std::mutex mu;
    uint64_t total_requests = 0;
    uint64_t completed_requests = 0;
    uint64_t failed_requests = 0;
    size_t active_requests = 0;
    size_t queued_requests = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_reused_tokens = 0;
    uint64_t total_generated_tokens = 0;
    double last_prefill_tps = 0.0;
    uint64_t mtp_fill_skipped_tokens = 0;
    uint64_t ple_lookahead_hits = 0;
    uint64_t ple_lookahead_misses = 0;
    double last_decode_agg_tps = 0.0;
    double last_decode_stream_tps = 0.0;
    int last_decode_ways = 1;
    size_t prefix_entries = 0;
    double prefix_ram_used_mib = 0.0;
    double prefix_ram_budget_mib = 0.0;
    uint64_t prefix_hits = 0;
    uint64_t prefix_misses = 0;
    uint64_t prefix_reused_tokens = 0;
    int kv_capacity_tokens = 0;
    int kv_mtp_capacity_tokens = 0;
    int kv_free_pages = 0;
    int kv_num_pages = 0;
    double ple_cache_ram_mib = 0.0;
    uint64_t ple_cache_hits = 0;
    uint64_t ple_nvme_reads = 0;
    SsdCacheTelemetry ssd;
    SchedCounters sched;
    uint64_t prefix_ram_evictions = 0;
    uint64_t prefix_tail_replacements = 0;
    uint64_t suffix_sync_copies = 0;
    uint64_t single_graph_invalidations = 0;
    int parked_slots = 0;
};

struct OutboxItem {
    std::shared_ptr<PendingRequest> req;
    std::string payload;
    bool mark_done = false;
};

struct ServerContext {
    Qwen4CudaRunner runner;
    Qwen4Tokenizer tok;
    std::string model_id = "qwen4-35b-a3b";
    int max_slots = 4;
    int prefill_chunk = 1024;
    // --prefill-wide: 0 = off (default), 1 = 2,048-token prefill chunks while no slot decodes, 2 = always.
    int prefill_wide = 0;
    size_t prefix_ram_bytes = 1536ULL << 20;
    std::string ssd_cache_dir;
    uint64_t ssd_cache_budget_bytes = 200ULL << 30;
    bool enable_adapt_tree_c1 = true;
    std::string default_reasoning_effort = "off";
    int default_max_thinking_tokens = 0;
    int32_t think_end_id = -1;

    // Serving policy switches (each has a reference value that gives the old behaviour).
    bool park_slots = false;      // keep the model state of an ended request for the next turn (off: reset the slot)
    bool prefill_srpt = true;     // prefill the slot with the fewest remaining tokens first (off: lowest slot id)
    double prefill_age_ms = 5000.0;  // shortest-first: a slot that got no chunk for this time goes first
    int ckpt_policy = 1;          // 1: root + 16K milestones + tail, tail replaces the older tail; 0: old rule
    bool late_probe = true;       // look in the prefix cache again before the first prefill chunk of a request
    HybridPrefixCache* prefix_cache = nullptr;  // owned by the scheduler thread
    SchedCounters sched;                        // scheduler thread only
    std::mutex trace_mu;
    std::FILE* trace_file = nullptr;

    std::atomic<uint64_t> next_req_id{1};
    std::mutex queue_mu;
    std::condition_variable queue_cv;
    std::deque<std::shared_ptr<PendingRequest>> queue;
    bool accepting_requests = true;  // guarded by queue_mu
    std::mutex outbox_mu;
    std::condition_variable outbox_cv;
    std::deque<OutboxItem> outbox;
    bool outbox_stop = false;        // guarded by outbox_mu
    std::mutex clients_mu;
    std::condition_variable clients_cv;
    size_t active_client_threads = 0;
    std::unordered_set<SocketFd> active_client_fds;
    ServerStats stats;

    void enqueue_outbox(const std::shared_ptr<PendingRequest>& req, std::string payload, bool mark_done = false) {
        {
            std::lock_guard<std::mutex> lk(outbox_mu);
            outbox.push_back(OutboxItem{req, std::move(payload), mark_done});
        }
        outbox_cv.notify_one();
    }
};

void outbox_loop(ServerContext* ctx) {
    while (true) {
        OutboxItem item;
        {
            std::unique_lock<std::mutex> lk(ctx->outbox_mu);
            ctx->outbox_cv.wait(lk, [&]() { return !ctx->outbox.empty() || ctx->outbox_stop; });
            if (ctx->outbox.empty() && ctx->outbox_stop) break;
            item = std::move(ctx->outbox.front());
            ctx->outbox.pop_front();
        }
        if (!item.req) continue;
        if (!item.payload.empty() && !item.req->cancelled.load() && item.req->client_fd != kInvalidSocket) {
            if (!send_str(item.req->client_fd, item.payload)) {
                item.req->cancelled.store(true);
            }
        }
        if (item.mark_done) {
            {
                std::lock_guard<std::mutex> dlk(item.req->done_mu);
                item.req->ok = item.req->ok && !item.req->cancelled.load();
                item.req->done = true;
            }
            item.req->done_cv.notify_all();
        }
    }
}

// Enqueue one OpenAI chat/completion SSE chunk onto async StreamOutbox; returns false if disconnected.
bool emit_sse_delta(
    ServerContext& ctx,
    const ActiveSlot& sl,
    const std::string& content_delta,
    const std::string& reasoning_delta,
    const char* finish_reason_opt
) {
    const auto& req = *sl.req;
    if (req.client_fd == kInvalidSocket || req.cancelled.load()) return false;
    std::ostringstream oss;
    if (req.is_chat) {
        oss << "data: {\"id\":\"chatcmpl-" << req.req_id
            << "\",\"object\":\"chat.completion.chunk\",\"created\":" << unix_sec()
            << ",\"model\":\"" << json_escape(req.model_name)
            << "\",\"choices\":[{\"index\":0,\"delta\":{";
        bool first = true;
        if (!content_delta.empty()) {
            oss << "\"content\":\"" << json_escape(content_delta) << "\"";
            first = false;
        }
        if (!reasoning_delta.empty()) {
            if (!first) oss << ",";
            oss << "\"reasoning_content\":\"" << json_escape(reasoning_delta) << "\"";
            first = false;
        }
        oss << "},\"finish_reason\":";
        if (finish_reason_opt) oss << "\"" << finish_reason_opt << "\"";
        else oss << "null";
        oss << "}]}\n\n";
    } else {
        oss << "data: {\"id\":\"cmpl-" << req.req_id
            << "\",\"object\":\"text_completion\",\"created\":" << unix_sec()
            << ",\"model\":\"" << json_escape(req.model_name)
            << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(content_delta)
            << "\",\"finish_reason\":";
        if (finish_reason_opt) oss << "\"" << finish_reason_opt << "\"";
        else oss << "null";
        oss << "}]}\n\n";
    }
    ctx.enqueue_outbox(sl.req, oss.str(), false);
    return true;
}

bool emit_sse_tool_calls(ServerContext& ctx, const ActiveSlot& sl, const std::vector<ParsedToolCall>& tcs) {
    const auto& req = *sl.req;
    if (req.client_fd == kInvalidSocket || req.cancelled.load() || tcs.empty()) return !req.cancelled.load();
    std::ostringstream oss;
    oss << "data: {\"id\":\"chatcmpl-" << req.req_id
        << "\",\"object\":\"chat.completion.chunk\",\"created\":" << unix_sec()
        << ",\"model\":\"" << json_escape(req.model_name)
        << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[";
    for (size_t i = 0; i < tcs.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"index\":" << i
            << ",\"id\":\"" << json_escape(tcs[i].id)
            << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(tcs[i].name)
            << "\",\"arguments\":\"" << json_escape(tcs[i].arguments_json) << "\"}}";
    }
    oss << "]},\"finish_reason\":null}]}\n\n";
    ctx.enqueue_outbox(sl.req, oss.str(), false);
    return true;
}

bool emit_sse_usage_and_done(ServerContext& ctx, const ActiveSlot& sl) {
    const auto& req = *sl.req;
    if (req.client_fd == kInvalidSocket || req.cancelled.load()) return false;
    std::string tail;
    if (req.include_usage) {
        std::ostringstream oss;
        oss << "data: {\"id\":\"" << (req.is_chat ? "chatcmpl-" : "cmpl-") << req.req_id
            << "\",\"object\":\"" << (req.is_chat ? "chat.completion.chunk" : "text_completion")
            << "\",\"created\":" << unix_sec()
            << ",\"model\":\"" << json_escape(req.model_name)
            << "\",\"choices\":[],\"usage\":{\"prompt_tokens\":" << req.prompt_tokens
            << ",\"completion_tokens\":" << sl.generated_tokens
            << ",\"total_tokens\":" << (req.prompt_tokens + sl.generated_tokens)
            << ",\"prompt_tokens_details\":{\"cached_tokens\":" << req.cached_tokens << "}}}\n\n";
        tail = oss.str();
    }
    tail += "data: [DONE]\n\n";
    ctx.enqueue_outbox(sl.req, std::move(tail), false);
    return true;
}

// Feed decoded text piece through streaming <think> / <tool_call> splitter and enqueue SSE.
bool stream_piece(ServerContext& ctx, ActiveSlot& sl, const std::string& piece, bool flush_all) {
    if (!sl.req->stream) return true;
    if (sl.req->cancelled.load()) return false;
    if (!sl.sse_started) {
        ctx.enqueue_outbox(sl.req, format_sse_headers(), false);
        sl.sse_started = true;
    }
    if (!sl.req->is_chat) {
        if (piece.empty()) return true;
        if (!emit_sse_delta(ctx, sl, piece, "", nullptr)) {
            sl.req->cancelled.store(true);
            return false;
        }
        return true;
    }

    sl.tag_buf += piece;
    constexpr size_t kHoldTag = 12;  // len("</tool_call>")
    while (!sl.tag_buf.empty()) {
        if (sl.in_thinking) {
            size_t p = sl.tag_buf.find("</think>");
            if (p != std::string::npos) {
                std::string r = sl.tag_buf.substr(0, p);
                sl.tag_buf.erase(0, p + 8);
                sl.in_thinking = false;
                if (!r.empty() && !emit_sse_delta(ctx, sl, "", r, nullptr)) {
                    sl.req->cancelled.store(true);
                    return false;
                }
                while (!sl.tag_buf.empty() && (sl.tag_buf[0] == '\n' || sl.tag_buf[0] == '\r')) {
                    sl.tag_buf.erase(0, 1);
                }
                continue;
            }
            if (!flush_all) {
                if (sl.tag_buf.size() <= kHoldTag) break;
                size_t emit_n = clamp_utf8_boundary(sl.tag_buf, sl.tag_buf.size() - kHoldTag);
                if (emit_n == 0) break;
                std::string r = sl.tag_buf.substr(0, emit_n);
                sl.tag_buf.erase(0, emit_n);
                if (!emit_sse_delta(ctx, sl, "", r, nullptr)) {
                    sl.req->cancelled.store(true);
                    return false;
                }
                break;
            } else {
                std::string r = std::move(sl.tag_buf);
                sl.tag_buf.clear();
                if (!r.empty() && !emit_sse_delta(ctx, sl, "", r, nullptr)) {
                    sl.req->cancelled.store(true);
                    return false;
                }
                break;
            }
        } else if (sl.in_tool_call) {
            // Buffer tool_call XML until complete; emit structured tool_calls at end of turn!
            size_t p = sl.tag_buf.find("</tool_call>");
            if (p != std::string::npos) {
                sl.tag_buf.erase(0, p + 12);
                sl.in_tool_call = false;
                continue;
            }
            if (flush_all) sl.tag_buf.clear();
            break;
        } else {
            size_t ptc = sl.req->has_tools ? sl.tag_buf.find("<tool_call>") : std::string::npos;
            if (ptc != std::string::npos) {
                std::string c = sl.tag_buf.substr(0, ptc);
                sl.tag_buf.erase(0, ptc + 11);
                sl.in_tool_call = true;
                if (!c.empty() && !emit_sse_delta(ctx, sl, c, "", nullptr)) {
                    sl.req->cancelled.store(true);
                    return false;
                }
                continue;
            }
            if (!flush_all) {
                const size_t hold = sl.req->has_tools ? kHoldTag : 0;
                if (sl.tag_buf.size() <= hold) break;
                size_t emit_n = clamp_utf8_boundary(sl.tag_buf, sl.tag_buf.size() - hold);
                if (emit_n == 0) break;
                std::string c = sl.tag_buf.substr(0, emit_n);
                sl.tag_buf.erase(0, emit_n);
                if (!emit_sse_delta(ctx, sl, c, "", nullptr)) {
                    sl.req->cancelled.store(true);
                    return false;
                }
                break;
            } else {
                std::string c = std::move(sl.tag_buf);
                sl.tag_buf.clear();
                if (!c.empty() && !emit_sse_delta(ctx, sl, c, "", nullptr)) {
                    sl.req->cancelled.store(true);
                    return false;
                }
                break;
            }
        }
    }
    return true;
}

// Accept one newly generated token into ActiveSlot; returns true if the request is now finished.
bool ingest_generated_token(ServerContext& ctx, ActiveSlot& sl, int32_t tok_id) {
    auto& req = *sl.req;
    if (!sl.got_first_tok) {
        sl.got_first_tok = true;
        sl.first_tok_ms = now_ms();
    }
    if (tok_id == ctx.tok.eos_id() || tok_id == ctx.tok.im_end_id()) {
        sl.finish_reason = "stop";
        return true;
    }

    sl.generated_tokens += 1;
    sl.token_counts[tok_id] += 1;

    std::string raw_piece = ctx.tok.decode_token(tok_id);
    if (sl.thinking_budget_open) {
        if ((ctx.think_end_id >= 0 && tok_id == ctx.think_end_id) ||
            raw_piece.find("</think>") != std::string::npos) {
            sl.thinking_budget_open = false;
            sl.force_think_end = false;
        } else {
            sl.thinking_tokens += 1;
            if (req.max_thinking_tokens > 0 &&
                sl.thinking_tokens >= req.max_thinking_tokens &&
                ctx.think_end_id >= 0) {
                sl.force_think_end = true;
            }
        }
    }
    sl.utf8_buf += raw_piece;
    const size_t vlen = valid_utf8_prefix_len(sl.utf8_buf);
    if (vlen > 0) {
        std::string valid = sl.utf8_buf.substr(0, vlen);
        sl.utf8_buf.erase(0, vlen);
        sl.stop_hold_buf += valid;

        // Check custom stop sequences
        if (!req.stop_seqs.empty()) {
            size_t earliest = std::string::npos;
            for (const auto& st : req.stop_seqs) {
                if (st.empty()) continue;
                size_t pos = sl.stop_hold_buf.find(st);
                if (pos != std::string::npos && pos < earliest) earliest = pos;
            }
            if (earliest != std::string::npos) {
                std::string emit_before = sl.stop_hold_buf.substr(0, earliest);
                sl.stop_hold_buf.clear();
                sl.full_text += emit_before;
                (void)stream_piece(ctx, sl, emit_before, false);
                sl.finish_reason = "stop";
                return true;
            }
            if (sl.stop_hold_buf.size() > sl.max_stop_len) {
                size_t safe = clamp_utf8_boundary(sl.stop_hold_buf, sl.stop_hold_buf.size() - sl.max_stop_len);
                if (safe > 0) {
                    std::string out_s = sl.stop_hold_buf.substr(0, safe);
                    sl.stop_hold_buf.erase(0, safe);
                    sl.full_text += out_s;
                    if (!stream_piece(ctx, sl, out_s, false)) return true;
                }
            }
        } else {
            std::string out_s = std::move(sl.stop_hold_buf);
            sl.stop_hold_buf.clear();
            sl.full_text += out_s;
            if (!stream_piece(ctx, sl, out_s, false)) return true;
        }
    }

    if (sl.generated_tokens >= req.max_tokens) {
        sl.finish_reason = "length";
        return true;
    }
    return false;
}

void write_trace_line(ServerContext& ctx, const ActiveSlot& sl, const PendingRequest& req, bool ok, bool parked) {
    if (!ctx.trace_file) return;
    const auto& t = req.tr;
    std::lock_guard<std::mutex> lk(ctx.trace_mu);
    std::fprintf(ctx.trace_file,
        "{\"id\":%llu,\"slot\":%d,\"ok\":%d,\"finish\":\"%s\",\"prompt\":%d,\"cached\":%d,\"reuse\":%d,"
        "\"gen\":%d,\"body_bytes\":%zu,\"recv_ms\":%.2f,\"parse_ms\":%.2f,\"tok_ms\":%.2f,"
        "\"admit_at_ms\":%.2f,\"admit_ms\":%.2f,\"chunks\":%d,\"prefill_tokens\":%d,\"prefill_ms\":%.2f,"
        "\"ckpts\":%d,\"ckpt_ms\":%.2f,\"prefill_done_at_ms\":%.2f,\"ttft_ms\":%.2f,\"total_ms\":%.2f,"
        "\"rounds\":%llu,\"decode_call_ms\":%.2f,\"parked\":%d,"
        "\"park_cand_lcp\":%d,\"park_cand_hist\":%d,\"park_cand_prompt\":%d}\n",
        static_cast<unsigned long long>(req.req_id), sl.slot_id, ok ? 1 : 0, req.finish_reason.c_str(),
        req.prompt_tokens, req.cached_tokens, t.reuse_kind, req.completion_tokens, t.body_bytes,
        t.recv_ms, t.parse_ms, t.tokenize_ms, t.admit_at_ms, t.admit_ms, t.chunks, t.prefill_tokens, t.prefill_ms,
        t.ckpts, t.ckpt_ms, t.prefill_done_at_ms, req.ttft_ms, req.total_ms,
        static_cast<unsigned long long>(t.rounds), t.decode_call_ms, parked ? 1 : 0,
        t.park_cand_lcp, t.park_cand_hist, t.park_cand_prompt);
    std::fflush(ctx.trace_file);
}

void note_fed_tokens(ActiveSlot& sl, int32_t fed_first, const int32_t* emitted, size_t n_emitted) {
    qwen4::serving::append_fed_tokens(sl.gen_fed, fed_first, emitted, n_emitted);
}

void finish_slot(ServerContext& ctx, ActiveSlot& sl, bool ok, const std::string& err_msg = "") {
    auto req = sl.req;
    if (!req) {
        sl.busy = false;
        sl.phase = SlotPhase::kIdle;
        return;
    }
    const double fin0_ms = now_ms();

    // Flush any remaining buffered text on normal finish
    if (ok && !req->cancelled.load()) {
        std::string tail = sl.stop_hold_buf + sl.utf8_buf;
        sl.stop_hold_buf.clear();
        sl.utf8_buf.clear();
        if (!tail.empty()) {
            sl.full_text += tail;
            (void)stream_piece(ctx, sl, tail, false);
        }
        (void)stream_piece(ctx, sl, "", true);
    }

    std::string final_reason = sl.finish_reason;
    if (ok && req->is_chat && req->has_tools && req->stream && !req->cancelled.load()) {
        ParsedAssistantOutput parsed = parse_assistant_output(
            sl.full_text, req->enable_thinking, req->req_id, req->tool_param_types);
        if (!parsed.tool_calls.empty()) {
            (void)emit_sse_tool_calls(ctx, sl, parsed.tool_calls);
            final_reason = "tool_calls";
        }
    }

    if (req->stream && !req->cancelled.load()) {
        if (ok) {
            if (!sl.sse_started) {
                ctx.enqueue_outbox(req, format_sse_headers(), false);
                sl.sse_started = true;
            }
            (void)emit_sse_delta(ctx, sl, "", "", final_reason.c_str());
            (void)emit_sse_usage_and_done(ctx, sl);
        } else if (!sl.sse_started) {
            ctx.enqueue_outbox(
                req,
                format_http_json(500, "Internal Server Error",
                                 "{\"error\":{\"message\":\"" + json_escape(err_msg) + "\",\"type\":\"server_error\"}}"),
                false);
        }
    }

    const double end_ms = now_ms();
    {
        std::lock_guard<std::mutex> lk(req->done_mu);
        req->ok = ok && !req->cancelled.load();
        req->err_msg = err_msg;
        req->full_text = sl.full_text;
        req->finish_reason = final_reason;
        req->completion_tokens = sl.generated_tokens;
        req->ttft_ms = sl.got_first_tok ? (sl.first_tok_ms - req->enqueue_ms) : (end_ms - req->enqueue_ms);
        req->total_ms = end_ms - req->enqueue_ms;
        if (!req->stream) req->done = true;
    }
    if (req->stream) {
        // Hand completion sentinel to outbox_loop so socket closes ONLY after final [DONE] bytes finish sending!
        ctx.enqueue_outbox(req, "", true);
    } else {
        req->done_cv.notify_all();
    }

    {
        std::lock_guard<std::mutex> lk(ctx.stats.mu);
        if (ok) ctx.stats.completed_requests += 1;
        else ctx.stats.failed_requests += 1;
        ctx.stats.total_prompt_tokens += static_cast<uint64_t>(req->prompt_tokens);
        ctx.stats.total_reused_tokens += static_cast<uint64_t>(req->cached_tokens);
        ctx.stats.total_generated_tokens += static_cast<uint64_t>(sl.generated_tokens);
    }

    // Park the slot: keep the model state for the next turn of this conversation. The state is used again only
    // if its token history is an exact prefix of a later prompt. A request that failed in the engine is not kept.
    // A request that ended in its prefill is not kept: its MTP KV ring was filled for the checkpoint targets of
    // that request only (MTP tail fill), so a later request could find ring positions that were never written.
    bool parked = false;
    if (ctx.park_slots && (ok || req->cancelled.load()) && sl.phase == SlotPhase::kDecoding) {
        const size_t n_prompt = req->prompt_ids.size();
        const size_t n_hist = n_prompt + sl.gen_fed.size();
        if (n_hist >= 16 && static_cast<size_t>(ctx.runner.slot_seq_pos(sl.slot_id)) == n_hist) {
            sl.hist.assign(req->prompt_ids.begin(), req->prompt_ids.begin() + static_cast<ptrdiff_t>(n_prompt));
            sl.hist.insert(sl.hist.end(), sl.gen_fed.begin(), sl.gen_fed.end());
            sl.hist_prompt_len = static_cast<int>(n_prompt);
            sl.park_tick = ctx.prefix_cache ? ctx.prefix_cache->bump_tick() : 0;
            sl.parked = true;
            parked = true;
            ctx.sched.park_stores += 1;
        } else if (n_hist >= 16) {
            ctx.sched.park_state_mismatch += 1;
        }
    }
    if (!parked) {
        ctx.runner.reset_slot(sl.slot_id);
        sl.parked = false;
        sl.hist.clear();
        sl.prev_tail = CkptRef{};
    }
    write_trace_line(ctx, sl, *req, ok, parked);
    sl.gen_fed.clear();
    sl.prefill_started = false;
    ctx.sched.finish_ms += now_ms() - fin0_ms;
    sl.req.reset();
    sl.busy = false;
    sl.phase = SlotPhase::kIdle;
    sl.sse_started = false;
    sl.prefill_cursor = 0;
    sl.ckpt_targets.clear();
    sl.ckpt_idx = 0;
    sl.generated_tokens = 0;
    sl.decode_rounds = 0;
    sl.token_counts.clear();
    sl.utf8_buf.clear();
    sl.stop_hold_buf.clear();
    sl.full_text.clear();
    sl.tag_buf.clear();
    sl.in_thinking = false;
    sl.in_tool_call = false;
    sl.got_first_tok = false;
}

// -----------------------------------------------------------------------------
// Dedicated GPU Scheduler Loop (Continuous 4-Way Batching + CoW Prefix Cache)
// -----------------------------------------------------------------------------
void scheduler_loop(ServerContext* ctx) {
    HybridPrefixCache prefix_cache(ctx->prefix_ram_bytes);
    if (!ctx->ssd_cache_dir.empty() && ctx->ssd_cache_budget_bytes > 0) {
        prefix_cache.init_ssd(ctx->ssd_cache_dir, ctx->ssd_cache_budget_bytes, ctx->runner.model_fingerprint());
    }
    std::vector<ActiveSlot> slots(static_cast<size_t>(ctx->max_slots));
    for (int i = 0; i < ctx->max_slots; ++i) slots[static_cast<size_t>(i)].slot_id = i;
    ctx->prefix_cache = &prefix_cache;
    SchedCounters& sc = ctx->sched;

    // Parked slots are part of the LRU order of the prefix cache: a parked slot holds KV pages.
    auto evict_parked = [&](ActiveSlot& sl) {
        ctx->runner.reset_slot(sl.slot_id);
        sl.parked = false;
        sl.hist.clear();
        sl.hist_prompt_len = 0;
        sl.prev_tail = CkptRef{};
        sc.park_evictions += 1;
    };
    prefix_cache.parked_oldest_tick = [&]() -> uint64_t {
        uint64_t best = UINT64_MAX;
        for (const auto& sl : slots) if (sl.parked && !sl.busy) best = std::min(best, sl.park_tick);
        return best;
    };
    prefix_cache.parked_evict_oldest = [&]() -> bool {
        ActiveSlot* victim = nullptr;
        for (auto& sl : slots) {
            if (sl.parked && !sl.busy && (!victim || sl.park_tick < victim->park_tick)) victim = &sl;
        }
        if (!victim) return false;
        evict_parked(*victim);
        return true;
    };

    // Checkpoint targets of one request from its prefill cursor (rule: serving_policy.hpp).
    auto build_ckpt_targets = [&](ActiveSlot& sl) {
        const auto& req = sl.req;
        const auto targets = qwen4::serving::build_ckpt_targets(
            req->turn_boundaries, static_cast<int>(req->prompt_ids.size()), sl.prefill_cursor,
            ctx->ckpt_policy, req->root_boundary);
        sl.ckpt_targets.clear();
        sl.ckpt_kinds.clear();
        for (const auto& t : targets) {
            sl.ckpt_targets.push_back(t.pos);
            sl.ckpt_kinds.push_back(t.kind);
        }
        sl.ckpt_idx = 0;
    };

    std::vector<float> logits_f32(static_cast<size_t>(ctx->runner.config().vocab_size));

    auto refresh_stats = [&](size_t active_cnt, size_t queued_cnt) {
        SsdCacheTelemetry ssd_t = prefix_cache.ssd_telemetry();
        std::lock_guard<std::mutex> lk(ctx->stats.mu);
        ctx->stats.active_requests = active_cnt;
        ctx->stats.queued_requests = queued_cnt;
        ctx->stats.prefix_entries = prefix_cache.entry_count();
        ctx->stats.prefix_ram_used_mib = prefix_cache.ram_used_bytes() / (1024.0 * 1024.0);
        ctx->stats.prefix_ram_budget_mib = prefix_cache.ram_budget_bytes() / (1024.0 * 1024.0);
        ctx->stats.prefix_hits = prefix_cache.hits();
        ctx->stats.prefix_misses = prefix_cache.misses();
        ctx->stats.prefix_reused_tokens = prefix_cache.reused_tokens();
        ctx->stats.kv_capacity_tokens = ctx->runner.kv_pool().capacity_tokens();
        ctx->stats.kv_mtp_capacity_tokens = ctx->runner.kv_pool().mtp_capacity_tokens();
        ctx->stats.kv_free_pages = ctx->runner.kv_pool().free_page_count();
        ctx->stats.kv_num_pages = ctx->runner.kv_pool().num_pages();
        ctx->stats.ple_cache_ram_mib = ctx->runner.ple_reader().ram_cache_bytes() / (1024.0 * 1024.0);
        ctx->stats.ple_cache_hits = ctx->runner.ple_reader().stats().total_cache_hits;
        ctx->stats.ple_nvme_reads = ctx->runner.ple_reader().stats().total_nvme_reads;
        ctx->stats.ssd = std::move(ssd_t);
        ctx->stats.sched = sc;
        ctx->stats.prefix_ram_evictions = prefix_cache.ram_evictions();
        ctx->stats.prefix_tail_replacements = prefix_cache.tail_replacements();
        ctx->stats.suffix_sync_copies = ctx->runner.serving_counters().suffix_sync_copies;
        ctx->stats.single_graph_invalidations = ctx->runner.serving_counters().single_graph_invalidations;
        int n_parked = 0;
        for (const auto& s : slots) if (s.parked && !s.busy) ++n_parked;
        ctx->stats.parked_slots = n_parked;
    };

    while (!g_stop.load()) {
        // 1. Pop queued requests into idle slots WITHOUT holding queue_mu during SSD restore!
        size_t active_cnt = 0;
        for (const auto& s : slots) if (s.busy) ++active_cnt;

        std::vector<std::pair<int, std::shared_ptr<PendingRequest>>> newly_admitted;
        std::vector<std::shared_ptr<PendingRequest>> popped;
        size_t queued_after = 0;
        sc.ticks += 1;
        {
            std::unique_lock<std::mutex> lk(ctx->queue_mu);
            if (active_cnt == 0 && ctx->queue.empty()) {
                refresh_stats(0, 0);
                ctx->queue_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return g_stop.load() || !ctx->queue.empty();
                });
                if (g_stop.load()) break;
            }

            const size_t idle_cnt = slots.size() - active_cnt;
            while (popped.size() < idle_cnt && !ctx->queue.empty()) {
                auto req = ctx->queue.front();
                ctx->queue.pop_front();
                if (req->cancelled.load()) {
                    std::lock_guard<std::mutex> dlk(req->done_mu);
                    req->done = true;
                    req->ok = false;
                    req->done_cv.notify_all();
                    continue;
                }
                popped.push_back(std::move(req));
            }
            queued_after = ctx->queue.size();
        }

        // Slot choice. A request goes to the parked slot whose token history is a prefix of its prompt, when that
        // history is not shorter than the best checkpoint. The other requests take the idle slots in id order
        // (slots that are not parked first), then the least recently used parked slot.
        if (!popped.empty()) {
            const double adm0_ms = now_ms();
            std::vector<qwen4::serving::SlotView> views;
            for (const auto& sl : slots) {
                views.push_back({sl.slot_id, sl.busy, sl.parked, sl.park_tick, &sl.hist});
            }
            std::vector<qwen4::serving::ReqView> rviews;
            for (const auto& req : popped) {
                rviews.push_back({&req->prompt_ids, prefix_cache.longest_match_len(req->prompt_ids)});
            }
            const auto choices = qwen4::serving::choose_slots(views, rviews);
            std::vector<int> chosen(popped.size(), -1);
            std::vector<char> park_hit(popped.size(), 0);
            for (size_t r = 0; r < popped.size(); ++r) {
                chosen[r] = choices[r].slot_id;
                park_hit[r] = choices[r].park_hit ? 1 : 0;
                if (choices[r].cand_slot >= 0) {
                    const auto& cs = slots[static_cast<size_t>(choices[r].cand_slot)];
                    popped[r]->tr.park_cand_lcp = static_cast<int>(choices[r].cand_lcp);
                    popped[r]->tr.park_cand_hist = static_cast<int>(cs.hist.size());
                    popped[r]->tr.park_cand_prompt = cs.hist_prompt_len;
                }
            }

            for (size_t r = 0; r < popped.size(); ++r) {
                auto& req = popped[r];
                if (chosen[r] < 0) {
                    // Cannot happen (popped.size() <= idle slots); keep the request rather than lose it.
                    std::lock_guard<std::mutex> lk(ctx->queue_mu);
                    ctx->queue.push_front(req);
                    continue;
                }
                auto& sl = slots[static_cast<size_t>(chosen[r])];
                const double a0_ms = now_ms();
                sl.busy = true;
                ++active_cnt;
                // The KV page request of an earlier request of this tick can evict the parked slot that was chosen
                // for this one: then the slot holds no state and the request takes the checkpoint path.
                const bool hit_parked = (park_hit[r] != 0) && sl.parked;
                if (sl.parked && !hit_parked) evict_parked(sl);
                sl.parked = false;

                const int need_pages = (static_cast<int>(req->prompt_ids.size()) + req->max_tokens + 63) / 16 + 16;
                prefix_cache.ensure_free_kv_pages(ctx->runner, std::min(need_pages, 512));

                sl.phase = SlotPhase::kPrefilling;
                sl.sse_started = false;
                sl.req = req;
                sl.start_ms = now_ms();
                sl.generated_tokens = 0;
                sl.decode_rounds = 0;
                sl.token_counts.clear();
                sl.utf8_buf.clear();
                sl.stop_hold_buf.clear();
                sl.full_text.clear();
                sl.tag_buf.clear();
                sl.finish_reason = "stop";
                sl.in_thinking = (req->is_chat && req->enable_thinking);
                sl.thinking_budget_open = (req->is_chat && req->enable_thinking);
                sl.thinking_tokens = 0;
                sl.force_think_end = false;
                sl.in_tool_call = false;
                sl.got_first_tok = false;
                sl.gen_fed.clear();
                sl.prefill_started = false;
                sl.last_prefill_ms = sl.start_ms;
                sl.max_stop_len = 0;
                for (const auto& st : req->stop_seqs) {
                    sl.max_stop_len = std::max(sl.max_stop_len, st.size());
                }

                if (hit_parked) {
                    // The slot already holds the state of hist: no restore, no copy.
                    sl.prefill_cursor = static_cast<int>(sl.hist.size());
                    req->cached_tokens = sl.prefill_cursor;
                    req->tr.reuse_kind = 2;
                    sc.park_hits += 1;
                    sc.park_reused_tokens += static_cast<uint64_t>(sl.prefill_cursor);
                } else {
                    // 3-Tier CoW Hybrid Prefix Cache lookup (RAM CoW -> Shared NVMe SSD -> Cold)
                    CkptRef used{};
                    const int cached = prefix_cache.restore_longest_match(ctx->runner, sl.slot_id, req->prompt_ids, &used);
                    if (cached > 0) {
                        sl.prefill_cursor = cached;
                        req->cached_tokens = cached;
                        req->tr.reuse_kind = 1;
                        sl.prev_tail = (used.kind == CkptKind::kTail) ? used : CkptRef{};
                    } else {
                        ctx->runner.reset_slot(sl.slot_id);
                        sl.prefill_cursor = 0;
                        req->cached_tokens = 0;
                        sl.prev_tail = CkptRef{};
                    }
                }
                sl.hist.clear();
                sl.hist_prompt_len = 0;

                build_ckpt_targets(sl);
                const double a1_ms = now_ms();
                req->tr.admit_at_ms = a0_ms - req->enqueue_ms;
                req->tr.admit_ms = a1_ms - a0_ms;
                newly_admitted.emplace_back(sl.slot_id, req);
            }
            sc.admit_ms += now_ms() - adm0_ms;
        }
        if (!newly_admitted.empty()) {
            refresh_stats(active_cnt, queued_after);
        }

        // Drop any cancelled active slots immediately
        for (auto& sl : slots) {
            if (sl.busy && sl.req && sl.req->cancelled.load()) {
                finish_slot(*ctx, sl, false, "client disconnected");
            }
        }

        // 2. Step ONE chunk on any prefilling slot (interleaved cleanly with decode!)
        bool did_prefill = false;
        // Which prefilling slot gets the chunk of this tick. Old rule: the lowest slot id. New rule: the slot with
        // the fewest remaining prompt tokens (a short warm turn does not wait behind a long cold prompt); a slot
        // that got no chunk for 5 s goes first, so a long prompt cannot starve.
        int pf_pick = -1;
        {
            std::vector<qwen4::serving::PrefillCand> cands;
            for (const auto& sl : slots) {
                if (!sl.busy || sl.phase != SlotPhase::kPrefilling) continue;
                cands.push_back({sl.slot_id, static_cast<int>(sl.req->prompt_ids.size()) - sl.prefill_cursor,
                                 sl.start_ms, sl.last_prefill_ms});
            }
            const auto pick = qwen4::serving::pick_prefill_slot(cands, ctx->prefill_srpt, now_ms(), ctx->prefill_age_ms);
            pf_pick = pick.slot_id;
            if (pick.reordered) sc.srpt_picks += 1;
            if (pick.aged) sc.aged_picks += 1;
        }
        for (auto& sl : slots) {
            if (sl.slot_id != pf_pick) continue;
            auto& req = *sl.req;
            const int total_p = static_cast<int>(req.prompt_ids.size());
            // A request that was admitted beside others can find a longer prefix now: the leader of a group of
            // requests with the same system + tools prefix has made its root checkpoint in the meantime.
            if (ctx->late_probe && !sl.prefill_started && req.tr.reuse_kind != 2) {
                const size_t avail = prefix_cache.longest_match_len(req.prompt_ids);
                if (avail > static_cast<size_t>(sl.prefill_cursor)) {
                    const double lp0_ms = now_ms();
                    CkptRef used{};
                    const int cached = prefix_cache.restore_longest_match(ctx->runner, sl.slot_id, req.prompt_ids, &used);
                    if (cached > 0) {
                        // The slot now holds the state of the restored prefix, whatever its length.
                        sl.prefill_cursor = cached;
                        req.cached_tokens = cached;
                        req.tr.reuse_kind = 3;
                        sl.prev_tail = (used.kind == CkptKind::kTail) ? used : CkptRef{};
                        build_ckpt_targets(sl);
                        sc.late_probe_hits += 1;
                    } else {
                        // The restore did not work (for example no free KV pages): start again from a clean slot.
                        ctx->runner.reset_slot(sl.slot_id);
                        sl.prefill_cursor = 0;
                        req.cached_tokens = 0;
                        req.tr.reuse_kind = 0;
                        sl.prev_tail = CkptRef{};
                        build_ckpt_targets(sl);
                    }
                    req.tr.admit_ms += now_ms() - lp0_ms;
                }
            }
            sl.prefill_started = true;
            bool any_decoding = false;
            for (const auto& o : slots) {
                if (o.busy && o.phase == SlotPhase::kDecoding) any_decoding = true;
            }
            // Wide prefill: a 2,048-token chunk doubles the time between two decode rounds, so mode 1 uses it only
            // while no slot decodes.
            const int pf_chunk = (ctx->prefill_wide == 2 || (ctx->prefill_wide == 1 && !any_decoding))
                                     ? ctx->runner.prefill_chunk_cap() : ctx->prefill_chunk;
            int end_pos = std::min(total_p, sl.prefill_cursor + pf_chunk);
            bool do_ckpt = false;
            while (sl.ckpt_idx < sl.ckpt_targets.size() && sl.ckpt_targets[sl.ckpt_idx] <= sl.prefill_cursor) {
                ++sl.ckpt_idx;
            }
            if (sl.ckpt_idx < sl.ckpt_targets.size() && sl.ckpt_targets[sl.ckpt_idx] <= end_pos) {
                end_pos = sl.ckpt_targets[sl.ckpt_idx];
                do_ckpt = true;
            }

            const int chunk_len = end_pos - sl.prefill_cursor;
            const bool is_final_chunk = (end_pos == total_p);

            prefix_cache.ensure_free_kv_pages(ctx->runner, (chunk_len + 31) / 16 + 64);
            ctx->runner.bind_slot(sl.slot_id);

            // MTP tail fill: the MTP KV ring keeps only the last ring of prompt pairs, so a prompt token gets its
            // MTP KV write only when it is inside the last ring before the decode start or before a checkpoint
            // that is still to come. QWEN4_MTP_FILL_ALL=1 gives the old behaviour (every prompt token).
            {
                static const bool mtp_fill_all = (std::getenv("QWEN4_MTP_FILL_ALL") != nullptr);
                int fill_from = 0;
                if (!mtp_fill_all) {
                    const int keep = ctx->runner.mtp_ring_tokens() + 16;
                    fill_from = total_p - keep;
                    for (size_t k = sl.ckpt_idx; k < sl.ckpt_targets.size(); ++k) {
                        if (sl.ckpt_targets[k] > sl.prefill_cursor) {
                            fill_from = std::min(fill_from, sl.ckpt_targets[k] - keep);
                        }
                    }
                }
                ctx->runner.set_mtp_fill_from(fill_from);
            }

            // PLE lookahead: the next chunk of this slot starts at end_pos. Its PLE rows are read from the SSD while
            // this chunk computes. Only when no slot decodes, so that a decode round never waits for this read.
            // QWEN4_PLE_LOOKAHEAD=0 gives the old behaviour (each chunk waits for its own read).
            int lookahead = 0;
            if (!is_final_chunk) {
                static const bool la_off = []() {
                    const char* e = std::getenv("QWEN4_PLE_LOOKAHEAD");
                    return e != nullptr && e[0] == '0';
                }();
                if (!la_off && !any_decoding) {
                    int next_end = std::min(total_p, end_pos + pf_chunk);
                    for (size_t k = sl.ckpt_idx; k < sl.ckpt_targets.size(); ++k) {
                        if (sl.ckpt_targets[k] > end_pos) {
                            next_end = std::min(next_end, sl.ckpt_targets[k]);
                            break;
                        }
                    }
                    lookahead = next_end - end_pos;
                }
            }

            int32_t next_tok = 0;
            std::vector<uint16_t> logits_f16;
            std::vector<uint16_t>* logits_ptr = (is_final_chunk && req.sp.needs_host_sampling()) ? &logits_f16 : nullptr;
            std::string perr;
            auto tp0 = std::chrono::steady_clock::now();
            bool ok = ctx->runner.forward_tokens(
                req.prompt_ids.data() + sl.prefill_cursor,
                chunk_len,
                next_tok,
                logits_ptr,
                false,
                &perr,
                ctx->runner.weights().mtp().loaded,
                lookahead
            );
            auto tp1 = std::chrono::steady_clock::now();
            if (!ok) {
                finish_slot(*ctx, sl, false, perr);
                continue;
            }
            const double psec = std::chrono::duration<double>(tp1 - tp0).count();
            {
                std::lock_guard<std::mutex> lk(ctx->stats.mu);
                if (chunk_len >= 32 && psec > 1e-6) ctx->stats.last_prefill_tps = chunk_len / psec;
                ctx->stats.mtp_fill_skipped_tokens = ctx->runner.mtp_fill_skipped_tokens();
                ctx->stats.ple_lookahead_hits = ctx->runner.ple_lookahead_hits();
                ctx->stats.ple_lookahead_misses = ctx->runner.ple_lookahead_misses();
            }
            sl.prefill_cursor = end_pos;
            did_prefill = true;
            sl.last_prefill_ms = now_ms();
            req.tr.chunks += 1;
            req.tr.prefill_tokens += chunk_len;
            req.tr.prefill_ms += psec * 1000.0;
            sc.prefill_chunks += 1;
            sc.prefill_tokens += static_cast<uint64_t>(chunk_len);
            sc.prefill_ms += psec * 1000.0;

            if (do_ckpt) {
                const double ck0_ms = now_ms();
                const CkptKind kind = (sl.ckpt_idx < sl.ckpt_kinds.size()) ? sl.ckpt_kinds[sl.ckpt_idx] : CkptKind::kRoot;
                std::vector<int32_t> pfx(req.prompt_ids.begin(), req.prompt_ids.begin() + end_pos);
                const bool stored = prefix_cache.insert(ctx->runner, sl.slot_id, pfx, kind);
                if (stored && ctx->ckpt_policy != 0 && kind == CkptKind::kTail) {
                    // The new tail has all tokens of the older tail of this conversation: drop the older one.
                    CkptRef now_ref;
                    now_ref.len = pfx.size();
                    now_ref.hash = Qwen4CudaRunner::hash_tokens_fnv1a(pfx.data(), pfx.size());
                    now_ref.kind = CkptKind::kTail;
                    if (sl.prev_tail.len > 0 && sl.prev_tail.len < now_ref.len) {
                        prefix_cache.erase_tail(ctx->runner, sl.prev_tail);
                    }
                    sl.prev_tail = now_ref;
                }
                ++sl.ckpt_idx;
                const double ck_ms = now_ms() - ck0_ms;
                req.tr.ckpts += 1;
                req.tr.ckpt_ms += ck_ms;
                sc.ckpts += 1;
                sc.ckpt_ms += ck_ms;
            }
            if (is_final_chunk) req.tr.prefill_done_at_ms = now_ms() - req.enqueue_ms;

            if (is_final_chunk) {
                if (req.sp.needs_host_sampling() && logits_f16.size() == logits_f32.size()) {
                    for (size_t i = 0; i < logits_f32.size(); ++i) logits_f32[i] = fp16_bits_to_f32(logits_f16[i]);
                    next_tok = maxout::sample_logits_host(
                        logits_f32.data(), static_cast<int>(logits_f32.size()), req.sp,
                        static_cast<uint64_t>(sl.generated_tokens) + req.req_id * 1000003ULL, &sl.token_counts);
                }
                sl.current_tok = next_tok;
                if (ingest_generated_token(*ctx, sl, next_tok)) {
                    finish_slot(*ctx, sl, true);
                } else {
                    sl.phase = SlotPhase::kDecoding;
                }
            }
            break;  // One prefill chunk per tick keeps decoding slots low-latency!
        }

        // 3. Collect all currently decoding slots and dispatch FUSED decode!
        std::vector<int> greedy_slots;
        std::vector<int> sampled_slots;
        std::vector<int> plain_budget_slots;
        for (int i = 0; i < ctx->max_slots; ++i) {
            const auto& sl = slots[static_cast<size_t>(i)];
            if (!sl.busy || sl.phase != SlotPhase::kDecoding) continue;
            // When approaching or at the soft thinking-token budget, step 1 token at a time via
            // plain decode so </think> is injected with zero speculative overshoot or KV waste.
            bool near_think_cap = sl.force_think_end;
            if (!near_think_cap && sl.thinking_budget_open && sl.req->max_thinking_tokens > 0) {
                const int rem_think = sl.req->max_thinking_tokens - sl.thinking_tokens;
                if (rem_think <= 4) near_think_cap = true;
            }
            if (near_think_cap) {
                plain_budget_slots.push_back(i);
            } else if (sl.req->sp.needs_host_sampling()) {
                sampled_slots.push_back(i);
            } else {
                greedy_slots.push_back(i);
            }
        }

        // 3c. Single-step plain decode for slots closing a soft thinking-token budget.
        if (!plain_budget_slots.empty()) {
            const int W = static_cast<int>(plain_budget_slots.size());
            prefix_cache.ensure_free_kv_pages(ctx->runner, W * 4 + 32);
            int sids[Qwen4CudaRunner::kMaxSlots] = {};
            int32_t ctoks[Qwen4CudaRunner::kMaxSlots] = {};
            int32_t gtoks[Qwen4CudaRunner::kMaxSlots] = {};
            std::vector<uint16_t> logits_per_stream[Qwen4CudaRunner::kMaxSlots];
            bool any_needs_logits = false;
            for (int w = 0; w < W; ++w) {
                sids[w] = plain_budget_slots[static_cast<size_t>(w)];
                const auto& sl = slots[static_cast<size_t>(sids[w])];
                ctoks[w] = sl.current_tok;
                if (!sl.force_think_end && sl.req->sp.needs_host_sampling()) any_needs_logits = true;
            }
            std::string derr;
            const double pb0_ms = now_ms();
            if (!ctx->runner.forward_batch_plain_w(
                    sids, ctoks, W, gtoks, any_needs_logits ? logits_per_stream : nullptr, &derr)) {
                for (int w = 0; w < W; ++w) finish_slot(*ctx, slots[static_cast<size_t>(sids[w])], false, derr);
            } else {
                const double pb_ms = now_ms() - pb0_ms;
                sc.dec_rounds[W] += 1;
                sc.dec_tokens[W] += static_cast<uint64_t>(W);
                sc.dec_ms[W] += pb_ms;
                for (int w = 0; w < W; ++w) {
                    auto& sl = slots[static_cast<size_t>(sids[w])];
                    sl.decode_rounds += 1;
                    sl.req->tr.rounds += 1;
                    sl.req->tr.decode_call_ms += pb_ms;
                    note_fed_tokens(sl, ctoks[w], nullptr, 0);
                    int32_t out_tok = gtoks[w];
                    if (sl.force_think_end && ctx->think_end_id >= 0) {
                        out_tok = ctx->think_end_id;
                        sl.force_think_end = false;
                        sl.thinking_budget_open = false;
                    } else if (sl.req->sp.needs_host_sampling() && logits_per_stream[w].size() == logits_f32.size()) {
                        for (size_t i = 0; i < logits_f32.size(); ++i) {
                            logits_f32[i] = fp16_bits_to_f32(logits_per_stream[w][i]);
                        }
                        out_tok = maxout::sample_logits_host(
                            logits_f32.data(), static_cast<int>(logits_f32.size()), sl.req->sp,
                            (sl.decode_rounds * 16ULL) + sl.req->req_id * 1000003ULL,
                            &sl.token_counts);
                    }
                    sl.current_tok = out_tok;
                    if (ingest_generated_token(*ctx, sl, out_tok)) finish_slot(*ctx, sl, true);
                }
            }
        }

        // If BOTH greedy and sampled slots are active AND MTP is loaded, fuse ALL decoding slots into ONE
        // multi-way exact speculative round (greedy slots get exact temp=0 argmax inside the same trunk pass!).
        if (!greedy_slots.empty() && !sampled_slots.empty() && ctx->runner.weights().mtp().loaded) {
            for (int sid : greedy_slots) sampled_slots.push_back(sid);
            greedy_slots.clear();
        }

        // 3a. Pure greedy decoding slots: C=1 ADAPT-TREE (0..268K ctx!) OR C=2..4 Fused dynamic 1207 MTP!
        if (!greedy_slots.empty()) {
            const int W = static_cast<int>(greedy_slots.size());
            prefix_cache.ensure_free_kv_pages(ctx->runner, W * 4 + 32);

            auto td0 = std::chrono::steady_clock::now();
            int emitted_total = 0;

            if (W == 1 && ctx->enable_adapt_tree_c1 && ctx->runner.weights().mtp().loaded) {
                auto& sl = slots[static_cast<size_t>(greedy_slots[0])];
                ctx->runner.bind_slot(sl.slot_id);
                std::vector<int32_t> em;
                int acc = 0;
                std::string derr;
                const int32_t fed_first = sl.current_tok;
                if (!ctx->runner.decode_mtp_adapt_tree_round(sl.current_tok, em, acc, &derr)) {
                    finish_slot(*ctx, sl, false, derr);
                } else {
                    sl.decode_rounds += 1;
                    note_fed_tokens(sl, fed_first, em.data(), em.size());
                    emitted_total = static_cast<int>(em.size());
                    bool finished = false;
                    for (int32_t t : em) {
                        sl.current_tok = t;
                        if (ingest_generated_token(*ctx, sl, t)) { finished = true; break; }
                    }
                    if (finished) finish_slot(*ctx, sl, true);
                }
            } else if (ctx->runner.weights().mtp().loaded) {
                int sids[Qwen4CudaRunner::kMaxSlots] = {};
                int32_t ctoks[Qwen4CudaRunner::kMaxSlots] = {};
                for (int w = 0; w < W; ++w) {
                    sids[w] = greedy_slots[static_cast<size_t>(w)];
                    ctoks[w] = slots[static_cast<size_t>(sids[w])].current_tok;
                }
                std::vector<int32_t> em[Qwen4CudaRunner::kMaxSlots];
                int acc[Qwen4CudaRunner::kMaxSlots] = {};
                std::string derr;
                if (!ctx->runner.decode_mtp_batch_w_round(sids, ctoks, W, em, acc, &derr)) {
                    for (int w = 0; w < W; ++w) finish_slot(*ctx, slots[static_cast<size_t>(sids[w])], false, derr);
                } else {
                    for (int w = 0; w < W; ++w) {
                        auto& sl = slots[static_cast<size_t>(sids[w])];
                        sl.decode_rounds += 1;
                        note_fed_tokens(sl, ctoks[w], em[w].data(), em[w].size());
                        emitted_total += static_cast<int>(em[w].size());
                        bool finished = false;
                        for (int32_t t : em[w]) {
                            sl.current_tok = t;
                            if (ingest_generated_token(*ctx, sl, t)) { finished = true; break; }
                        }
                        if (finished) finish_slot(*ctx, sl, true);
                    }
                }
            } else {
                int sids[Qwen4CudaRunner::kMaxSlots] = {};
                int32_t ctoks[Qwen4CudaRunner::kMaxSlots] = {};
                int32_t ntoks[Qwen4CudaRunner::kMaxSlots] = {};
                for (int w = 0; w < W; ++w) {
                    sids[w] = greedy_slots[static_cast<size_t>(w)];
                    ctoks[w] = slots[static_cast<size_t>(sids[w])].current_tok;
                }
                std::string derr;
                if (!ctx->runner.forward_batch_plain_w(sids, ctoks, W, ntoks, nullptr, &derr)) {
                    for (int w = 0; w < W; ++w) finish_slot(*ctx, slots[static_cast<size_t>(sids[w])], false, derr);
                } else {
                    emitted_total = W;
                    for (int w = 0; w < W; ++w) {
                        auto& sl = slots[static_cast<size_t>(sids[w])];
                        sl.decode_rounds += 1;
                        note_fed_tokens(sl, ctoks[w], nullptr, 0);
                        sl.current_tok = ntoks[w];
                        if (ingest_generated_token(*ctx, sl, ntoks[w])) finish_slot(*ctx, sl, true);
                    }
                }
            }

            auto td1 = std::chrono::steady_clock::now();
            const double dsec = std::chrono::duration<double>(td1 - td0).count();
            if (emitted_total > 0) {
                sc.dec_rounds[W] += 1;
                sc.dec_tokens[W] += static_cast<uint64_t>(emitted_total);
                sc.dec_ms[W] += dsec * 1000.0;
                if (W == 1 && did_prefill) {
                    sc.c1_rounds_after_prefill += 1;
                    sc.c1_ms_after_prefill += dsec * 1000.0;
                }
                for (int sid : greedy_slots) {
                    auto& sl = slots[static_cast<size_t>(sid)];
                    if (sl.busy && sl.req) {
                        sl.req->tr.rounds += 1;
                        sl.req->tr.decode_call_ms += dsec * 1000.0;
                    }
                }
            }
            if (emitted_total > 0 && dsec > 1e-6) {
                const double agg = emitted_total / dsec;
                std::lock_guard<std::mutex> lk(ctx->stats.mu);
                ctx->stats.last_decode_agg_tps = agg;
                ctx->stats.last_decode_stream_tps = agg / W;
                ctx->stats.last_decode_ways = W;
            }
        }

        // 3b. Sampled (temperature > 0 / penalties, or mixed) decoding slots:
        //     Full 1207 MTP speculative decoding with exact lossless GPU rejection sampling (C=1..4, 0..268K ctx)!
        if (!sampled_slots.empty()) {
            const int W = static_cast<int>(sampled_slots.size());
            prefix_cache.ensure_free_kv_pages(ctx->runner, W * 4 + 32);

            auto td0 = std::chrono::steady_clock::now();
            int emitted_total = 0;

            if (ctx->runner.weights().mtp().loaded) {
                int sids[Qwen4CudaRunner::kMaxSlots] = {};
                int32_t ctoks[Qwen4CudaRunner::kMaxSlots] = {};
                maxout::SamplingParams sps[Qwen4CudaRunner::kMaxSlots] = {};
                uint64_t salts[Qwen4CudaRunner::kMaxSlots] = {};
                const std::unordered_map<int32_t, int>* tcs[Qwen4CudaRunner::kMaxSlots] = {};
                for (int w = 0; w < W; ++w) {
                    sids[w] = sampled_slots[static_cast<size_t>(w)];
                    auto& sl = slots[static_cast<size_t>(sids[w])];
                    ctoks[w] = sl.current_tok;
                    sps[w] = sl.req->sp;
                    sl.decode_rounds += 1;
                    salts[w] = (sl.decode_rounds * 16ULL) + sl.req->req_id * 1000003ULL;
                    tcs[w] = &sl.token_counts;
                }
                std::vector<int32_t> em[Qwen4CudaRunner::kMaxSlots];
                int acc[Qwen4CudaRunner::kMaxSlots] = {};
                std::string derr;
                if (!ctx->runner.decode_mtp_batch_w_sampled_round(sids, ctoks, sps, salts, tcs, W, em, acc, &derr)) {
                    for (int w = 0; w < W; ++w) finish_slot(*ctx, slots[static_cast<size_t>(sids[w])], false, derr);
                } else {
                    for (int w = 0; w < W; ++w) {
                        auto& sl = slots[static_cast<size_t>(sids[w])];
                        note_fed_tokens(sl, ctoks[w], em[w].data(), em[w].size());
                        emitted_total += static_cast<int>(em[w].size());
                        bool finished = false;
                        for (int32_t t : em[w]) {
                            sl.current_tok = t;
                            if (ingest_generated_token(*ctx, sl, t)) { finished = true; break; }
                        }
                        if (finished) finish_slot(*ctx, sl, true);
                    }
                }
            } else {
                int sids[Qwen4CudaRunner::kMaxSlots] = {};
                int32_t ctoks[Qwen4CudaRunner::kMaxSlots] = {};
                int32_t gtoks[Qwen4CudaRunner::kMaxSlots] = {};
                std::vector<uint16_t> logits_per_stream[Qwen4CudaRunner::kMaxSlots];
                for (int w = 0; w < W; ++w) {
                    sids[w] = sampled_slots[static_cast<size_t>(w)];
                    ctoks[w] = slots[static_cast<size_t>(sids[w])].current_tok;
                }
                std::string derr;
                if (!ctx->runner.forward_batch_plain_w(sids, ctoks, W, gtoks, logits_per_stream, &derr)) {
                    for (int w = 0; w < W; ++w) finish_slot(*ctx, slots[static_cast<size_t>(sids[w])], false, derr);
                } else {
                    emitted_total = W;
                    for (int w = 0; w < W; ++w) {
                        auto& sl = slots[static_cast<size_t>(sids[w])];
                        sl.decode_rounds += 1;
                        note_fed_tokens(sl, ctoks[w], nullptr, 0);
                        for (size_t i = 0; i < logits_f32.size(); ++i) {
                            logits_f32[i] = fp16_bits_to_f32(logits_per_stream[w][i]);
                        }
                        int32_t sampled = maxout::sample_logits_host(
                            logits_f32.data(), static_cast<int>(logits_f32.size()), sl.req->sp,
                            (sl.decode_rounds * 16ULL) + sl.req->req_id * 1000003ULL,
                            &sl.token_counts);
                        sl.current_tok = sampled;
                        if (ingest_generated_token(*ctx, sl, sampled)) finish_slot(*ctx, sl, true);
                    }
                }
            }

            auto td1 = std::chrono::steady_clock::now();
            const double dsec = std::chrono::duration<double>(td1 - td0).count();
            if (emitted_total > 0) {
                sc.dec_rounds[W] += 1;
                sc.dec_tokens[W] += static_cast<uint64_t>(emitted_total);
                sc.dec_ms[W] += dsec * 1000.0;
                for (int sid : sampled_slots) {
                    auto& sl = slots[static_cast<size_t>(sid)];
                    if (sl.busy && sl.req) {
                        sl.req->tr.rounds += 1;
                        sl.req->tr.decode_call_ms += dsec * 1000.0;
                    }
                }
            }
            if (emitted_total > 0 && dsec > 1e-6) {
                const double agg = emitted_total / dsec;
                std::lock_guard<std::mutex> lk(ctx->stats.mu);
                ctx->stats.last_decode_agg_tps = agg;
                ctx->stats.last_decode_stream_tps = agg / W;
                ctx->stats.last_decode_ways = W;
            }
        }

        if ((sc.ticks & 63ULL) == 0) {
            size_t busy_now = 0;
            for (const auto& s : slots) if (s.busy) ++busy_now;
            size_t q_now = 0;
            {
                std::lock_guard<std::mutex> lk(ctx->queue_mu);
                q_now = ctx->queue.size();
            }
            refresh_stats(busy_now, q_now);
        }

        if (!did_prefill && greedy_slots.empty() && sampled_slots.empty() && plain_budget_slots.empty()) {
            std::this_thread::yield();
        }
    }

    for (auto& sl : slots) {
        if (sl.busy) finish_slot(*ctx, sl, false, "server shutting down");
    }
    // Reject any future enqueues and drain all queued requests so every waiting handle_client wakes cleanly!
    std::deque<std::shared_ptr<PendingRequest>> leftover;
    {
        std::lock_guard<std::mutex> lk(ctx->queue_mu);
        ctx->accepting_requests = false;
        leftover.swap(ctx->queue);
    }
    for (auto& req : leftover) {
        {
            std::lock_guard<std::mutex> dlk(req->done_mu);
            req->ok = false;
            req->err_msg = "server shutting down";
            if (!req->stream) req->done = true;
        }
        if (req->stream) {
            std::string body = (!req->cancelled.load())
                ? format_http_json(503, "Service Unavailable",
                                   "{\"error\":{\"message\":\"server shutting down\",\"type\":\"server_error\"}}")
                : std::string{};
            ctx->enqueue_outbox(req, std::move(body), true);
        } else {
            req->done_cv.notify_all();
        }
    }
    prefix_cache.shutdown(ctx->runner);
    ctx->prefix_cache = nullptr;
}

// -----------------------------------------------------------------------------
// HTTP Request Handlers
// -----------------------------------------------------------------------------
std::string build_status_json(ServerContext& ctx) {
    size_t vram_free = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free, &vram_total);
    const double vram_used_mib = (vram_total - vram_free) / (1024.0 * 1024.0);
    const double vram_total_mib = vram_total / (1024.0 * 1024.0);
    const double rss_mib = get_process_rss_mib();

    std::lock_guard<std::mutex> lk(ctx.stats.mu);
    std::ostringstream oss;
    oss << "{"
        << "\"status\":\"ok\","
        << "\"model\":\"" << json_escape(ctx.model_id) << "\","
        << "\"max_slots\":" << ctx.max_slots << ","
        << "\"active_requests\":" << ctx.stats.active_requests << ","
        << "\"queued_requests\":" << ctx.stats.queued_requests << ","
        << "\"total_requests\":" << ctx.stats.total_requests << ","
        << "\"completed_requests\":" << ctx.stats.completed_requests << ","
        << "\"failed_requests\":" << ctx.stats.failed_requests << ","
        << "\"kv_pool\":{"
        << "\"capacity_tokens\":" << ctx.stats.kv_capacity_tokens << ","
        << "\"mtp_capacity_tokens\":" << ctx.stats.kv_mtp_capacity_tokens << ","
        << "\"num_pages\":" << ctx.stats.kv_num_pages << ","
        << "\"free_pages\":" << ctx.stats.kv_free_pages << ","
        << "\"used_pages\":" << (ctx.stats.kv_num_pages - ctx.stats.kv_free_pages)
        << "},"
        << "\"prefix_cache\":{"
        << "\"entries\":" << ctx.stats.prefix_entries << ","
        << "\"ram_used_mib\":" << ctx.stats.prefix_ram_used_mib << ","
        << "\"ram_budget_mib\":" << ctx.stats.prefix_ram_budget_mib << ","
        << "\"hits\":" << ctx.stats.prefix_hits << ","
        << "\"misses\":" << ctx.stats.prefix_misses << ","
        << "\"reused_tokens\":" << ctx.stats.prefix_reused_tokens
        << "},"
        << "\"ple_cache\":{"
        << "\"ram_mib\":" << ctx.stats.ple_cache_ram_mib << ","
        << "\"hits\":" << ctx.stats.ple_cache_hits << ","
        << "\"nvme_reads\":" << ctx.stats.ple_nvme_reads
        << "},"
        << "\"ssd_cache\":{"
        << "\"enabled\":" << (ctx.stats.ssd.enabled ? "true" : "false") << ","
        << "\"dir\":\"" << json_escape(ctx.stats.ssd.dir) << "\","
        << "\"namespace\":\"" << json_escape(ctx.stats.ssd.ns_name) << "\","
        << "\"entries\":" << ctx.stats.ssd.entries << ","
        << "\"foreign_files\":" << ctx.stats.ssd.foreign_files << ","
        << "\"own_disk_mib\":" << ctx.stats.ssd.own_disk_mib << ","
        << "\"foreign_disk_mib\":" << ctx.stats.ssd.foreign_disk_mib << ","
        << "\"total_disk_mib\":" << ctx.stats.ssd.total_disk_mib << ","
        << "\"budget_mib\":" << ctx.stats.ssd.budget_mib << ","
        << "\"hits\":" << ctx.stats.ssd.hits << ","
        << "\"writes\":" << ctx.stats.ssd.writes << ","
        << "\"evictions\":" << ctx.stats.ssd.evictions << ","
        << "\"reused_tokens\":" << ctx.stats.ssd.reused_tokens << ","
        << "\"pending_writes\":" << ctx.stats.ssd.pending_writes
        << "},"
        << "\"perf\":{"
        << "\"last_prefill_tps\":" << ctx.stats.last_prefill_tps << ","
        << "\"mtp_fill_skipped_tokens\":" << ctx.stats.mtp_fill_skipped_tokens << ","
        << "\"ple_lookahead_hits\":" << ctx.stats.ple_lookahead_hits << ","
        << "\"ple_lookahead_misses\":" << ctx.stats.ple_lookahead_misses << ","
        << "\"last_decode_agg_tps\":" << ctx.stats.last_decode_agg_tps << ","
        << "\"last_decode_stream_tps\":" << ctx.stats.last_decode_stream_tps << ","
        << "\"last_decode_ways\":" << ctx.stats.last_decode_ways << ","
        << "\"total_prompt_tokens\":" << ctx.stats.total_prompt_tokens << ","
        << "\"total_reused_tokens\":" << ctx.stats.total_reused_tokens << ","
        << "\"total_generated_tokens\":" << ctx.stats.total_generated_tokens << ","
        << "\"graph_fork\":" << ctx.runner.graph_fork() << ","
        << "\"fork_regions\":" << ctx.runner.fork_regions() << ","
        << "\"fork_faults\":" << ctx.runner.fork_faults()
        << "},"
        << "\"sched\":{"
        << "\"park_slots\":" << (ctx.park_slots ? 1 : 0) << ","
        << "\"prefill_srpt\":" << (ctx.prefill_srpt ? 1 : 0) << ","
        << "\"ckpt_policy\":" << ctx.ckpt_policy << ","
        << "\"late_probe\":" << (ctx.late_probe ? 1 : 0) << ","
        << "\"ticks\":" << ctx.stats.sched.ticks << ","
        << "\"prefill_chunks\":" << ctx.stats.sched.prefill_chunks << ","
        << "\"prefill_tokens\":" << ctx.stats.sched.prefill_tokens << ","
        << "\"prefill_ms\":" << ctx.stats.sched.prefill_ms << ","
        << "\"decode_rounds_by_ways\":[" << ctx.stats.sched.dec_rounds[1] << "," << ctx.stats.sched.dec_rounds[2] << ","
        << ctx.stats.sched.dec_rounds[3] << "," << ctx.stats.sched.dec_rounds[4] << "],"
        << "\"decode_tokens_by_ways\":[" << ctx.stats.sched.dec_tokens[1] << "," << ctx.stats.sched.dec_tokens[2] << ","
        << ctx.stats.sched.dec_tokens[3] << "," << ctx.stats.sched.dec_tokens[4] << "],"
        << "\"decode_ms_by_ways\":[" << ctx.stats.sched.dec_ms[1] << "," << ctx.stats.sched.dec_ms[2] << ","
        << ctx.stats.sched.dec_ms[3] << "," << ctx.stats.sched.dec_ms[4] << "],"
        << "\"c1_rounds_after_prefill\":" << ctx.stats.sched.c1_rounds_after_prefill << ","
        << "\"c1_ms_after_prefill\":" << ctx.stats.sched.c1_ms_after_prefill << ","
        << "\"admit_ms\":" << ctx.stats.sched.admit_ms << ","
        << "\"checkpoints\":" << ctx.stats.sched.ckpts << ","
        << "\"checkpoint_ms\":" << ctx.stats.sched.ckpt_ms << ","
        << "\"finish_ms\":" << ctx.stats.sched.finish_ms << ","
        << "\"parked_slots\":" << ctx.stats.parked_slots << ","
        << "\"park_stores\":" << ctx.stats.sched.park_stores << ","
        << "\"park_hits\":" << ctx.stats.sched.park_hits << ","
        << "\"park_reused_tokens\":" << ctx.stats.sched.park_reused_tokens << ","
        << "\"park_evictions\":" << ctx.stats.sched.park_evictions << ","
        << "\"park_state_mismatch\":" << ctx.stats.sched.park_state_mismatch << ","
        << "\"late_probe_hits\":" << ctx.stats.sched.late_probe_hits << ","
        << "\"srpt_picks\":" << ctx.stats.sched.srpt_picks << ","
        << "\"aged_picks\":" << ctx.stats.sched.aged_picks << ","
        << "\"prefix_ram_evictions\":" << ctx.stats.prefix_ram_evictions << ","
        << "\"prefix_tail_replacements\":" << ctx.stats.prefix_tail_replacements << ","
        << "\"suffix_sync_copies\":" << ctx.stats.suffix_sync_copies << ","
        << "\"single_graph_invalidations\":" << ctx.stats.single_graph_invalidations
        << "},"
        << "\"memory\":{"
        << "\"vram_used_mib\":" << vram_used_mib << ","
        << "\"vram_total_mib\":" << vram_total_mib << ","
        << "\"host_rss_mib\":" << rss_mib
        << "}}";
    return oss.str();
}

void parse_common_sampling(const JsonValue& body, PendingRequest& req) {
    if (const auto* v = body.get("max_tokens"); v && v->is_number()) {
        req.max_tokens = std::max(1, static_cast<int>(v->as_int(256)));
    }
    if (const auto* v = body.get("max_completion_tokens"); v && v->is_number()) {
        req.max_tokens = std::max(1, static_cast<int>(v->as_int(req.max_tokens)));
    }
    if (const auto* v = body.get("temperature"); v && v->is_number()) {
        req.sp.temperature = static_cast<float>(std::max(0.0, v->as_double(0.0)));
    }
    if (const auto* v = body.get("top_p"); v && v->is_number()) {
        req.sp.top_p = static_cast<float>(std::clamp(v->as_double(0.95), 0.01, 1.0));
    }
    if (const auto* v = body.get("top_k"); v && v->is_number()) {
        req.sp.top_k = std::max(0, static_cast<int>(v->as_int(0)));
    }
    if (const auto* v = body.get("min_p"); v && v->is_number()) {
        req.sp.min_p = static_cast<float>(std::clamp(v->as_double(0.0), 0.0, 1.0));
    }
    if (const auto* v = body.get("repetition_penalty"); v && v->is_number()) {
        req.sp.repetition_penalty = static_cast<float>(std::max(0.1, v->as_double(1.0)));
    }
    if (const auto* v = body.get("presence_penalty"); v && v->is_number()) {
        req.sp.presence_penalty = static_cast<float>(v->as_double(0.0));
    }
    if (const auto* v = body.get("frequency_penalty"); v && v->is_number()) {
        req.sp.frequency_penalty = static_cast<float>(v->as_double(0.0));
    }
    if (const auto* v = body.get("seed"); v && v->is_number()) {
        req.sp.seed = static_cast<uint64_t>(v->as_int(42));
    }
    if (const auto* v = body.get("stream"); v && v->is_bool()) {
        req.stream = v->as_bool(false);
    }
    if (const auto* so = body.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage"); iu && iu->is_bool()) {
            req.include_usage = iu->as_bool(false);
        }
    }
    if (const auto* v = body.get("stop")) {
        if (v->is_string() && !v->as_string().empty()) {
            req.stop_seqs.push_back(v->as_string());
        } else if (v->is_array()) {
            for (const auto& item : v->arr) {
                if (item.is_string() && !item.as_string().empty()) {
                    req.stop_seqs.push_back(item.as_string());
                }
            }
        }
    }
}

void handle_client(ServerContext* ctx, SocketFd fd) {
    struct ClientGuard {
        ServerContext* ctx;
        SocketFd fd;
        ~ClientGuard() {
            {
                std::lock_guard<std::mutex> clk(ctx->clients_mu);
                ctx->active_client_fds.erase(fd);
            }
            close_socket(fd);
            bool notify = false;
            {
                std::lock_guard<std::mutex> clk(ctx->clients_mu);
                if (ctx->active_client_threads > 0) --ctx->active_client_threads;
                notify = (ctx->active_client_threads == 0);
            }
            if (notify) ctx->clients_cv.notify_all();
        }
    } guard{ctx, fd};

    // Configure TCP_NODELAY + timeouts
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#ifdef _WIN32
    DWORD rcv_ms = 30000, snd_ms = 30000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_ms), sizeof(rcv_ms));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&snd_ms), sizeof(snd_ms));
#else
    struct timeval tv{30, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

    const double t_accept_ms = now_ms();
    HttpRequest hreq;
    if (!read_http_request(fd, hreq)) return;
    const double t_body_ms = now_ms();

    if (hreq.method == "OPTIONS") {
        send_http_no_content(fd);
        return;
    }

    if (hreq.method == "GET" && (hreq.path == "/health" || hreq.path == "/")) {
        send_http_json(fd, 200, "OK", "{\"status\":\"ok\"}");
        return;
    }

    if (hreq.method == "GET" && hreq.path == "/api/status") {
        send_http_json(fd, 200, "OK", build_status_json(*ctx));
        return;
    }

    if (hreq.method == "GET" && hreq.path == "/v1/models") {
        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(ctx->model_id)
            << "\",\"object\":\"model\",\"created\":" << unix_sec()
            << ",\"owned_by\":\"maxout\"}]}";
        send_http_json(fd, 200, "OK", oss.str());
        return;
    }

    const bool is_chat = (hreq.path == "/v1/chat/completions");
    const bool is_cmpl = (hreq.path == "/v1/completions");
    if (hreq.method != "POST" || (!is_chat && !is_cmpl)) {
        send_http_json(fd, 404, "Not Found", "{\"error\":{\"message\":\"not found\",\"type\":\"invalid_request_error\"}}");
        return;
    }

    JsonValue jbody;
    std::string jerr;
    if (!parse_json(hreq.body, jbody, &jerr) || !jbody.is_object()) {
        send_http_json(fd, 400, "Bad Request",
                       "{\"error\":{\"message\":\"invalid JSON: " + json_escape(jerr) + "\",\"type\":\"invalid_request_error\"}}");
        return;
    }

    auto req = std::make_shared<PendingRequest>();
    req->req_id = ctx->next_req_id.fetch_add(1);
    req->client_fd = fd;
    req->is_chat = is_chat;
    req->enqueue_ms = now_ms();
    req->tr.body_bytes = hreq.body.size();
    req->tr.recv_ms = t_body_ms - t_accept_ms;
    req->tr.parse_ms = req->enqueue_ms - t_body_ms;
    req->model_name = ctx->model_id;
    if (const auto* mv = jbody.get("model"); mv && mv->is_string() && !mv->as_string().empty()) {
        req->model_name = mv->as_string();
    }
    parse_common_sampling(jbody, *req);

    if (is_chat) {
        const auto* jmsgs = jbody.get("messages");
        if (!jmsgs || !jmsgs->is_array() || jmsgs->arr.empty()) {
            send_http_json(fd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"messages array required\",\"type\":\"invalid_request_error\"}}");
            return;
        }
        std::vector<ChatMessage> msgs;
        for (const auto& jm : jmsgs->arr) {
            if (!jm.is_object()) continue;
            ChatMessage m;
            if (const auto* r = jm.get("role"); r && r->is_string()) m.role = r->as_string();
            m.content = extract_text_content(jm.get("content"));
            if (const auto* rc = jm.get("reasoning_content"); rc && rc->is_string()) m.reasoning_content = rc->as_string();
            if (const auto* tcid = jm.get("tool_call_id"); tcid && tcid->is_string()) m.tool_call_id = tcid->as_string();
            if (const auto* tcs = jm.get("tool_calls"); tcs && tcs->is_array()) {
                for (const auto& tc : tcs->arr) {
                    if (!tc.is_object()) continue;
                    ParsedToolCall ptc;
                    if (const auto* id = tc.get("id"); id && id->is_string()) ptc.id = id->as_string();
                    if (const auto* fn = tc.get("function"); fn && fn->is_object()) {
                        if (const auto* nm = fn->get("name"); nm && nm->is_string()) ptc.name = nm->as_string();
                        if (const auto* ag = fn->get("arguments")) {
                            ptc.arguments_json = ag->is_string() ? ag->as_string() : json_serialize(*ag);
                        }
                    }
                    if (!ptc.name.empty()) m.tool_calls.push_back(std::move(ptc));
                }
            }
            msgs.push_back(std::move(m));
        }

        std::vector<std::string> tool_defs;
        if (const auto* jt = jbody.get("tools"); jt && jt->is_array()) {
            for (const auto& t : jt->arr) {
                tool_defs.push_back(json_serialize(t));
                if (t.is_object()) {
                    const JsonValue* fn = t.get("function");
                    if (fn && fn->is_object()) {
                        std::string fn_name;
                        if (const auto* nm = fn->get("name"); nm && nm->is_string()) fn_name = nm->as_string();
                        const JsonValue* params = fn->get("parameters");
                        if (!fn_name.empty() && params && params->is_object()) {
                            const JsonValue* props = params->get("properties");
                            if (props && props->is_object()) {
                                auto& pmap = req->tool_param_types[fn_name];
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
        }
        req->has_tools = !tool_defs.empty();

        bool enable_thinking = false;
        std::string reasoning_effort = "off";
        int effort_soft_budget = 0;
        auto apply_effort = [&](const std::string& raw_v) {
            std::string v = raw_v;
            for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (v.empty() || v == "none" || v == "off") {
                enable_thinking = false;
                reasoning_effort = "off";
                effort_soft_budget = 0;
            } else if (v == "minimal") {
                enable_thinking = true;
                reasoning_effort = "low";
                effort_soft_budget = 256;
            } else if (v == "low") {
                enable_thinking = true;
                reasoning_effort = "low";
                effort_soft_budget = 512;
            } else if (v == "medium") {
                enable_thinking = true;
                reasoning_effort = "high";
                effort_soft_budget = 2048;
            } else if (v == "xhigh" || v == "max") {
                enable_thinking = true;
                reasoning_effort = "xhigh";
                effort_soft_budget = 0;
            } else {
                enable_thinking = true;
                reasoning_effort = "high";
                effort_soft_budget = 0;
            }
        };
        // 1. Server-wide default (--default-reasoning-effort).
        apply_effort(ctx->default_reasoning_effort);
        // 2. Optional model suffix alias override (e.g., "qwen4-35b-a3b:low" or ":high").
        if (size_t colon = req->model_name.rfind(':'); colon != std::string::npos && colon + 1 < req->model_name.size()) {
            std::string suf = req->model_name.substr(colon + 1);
            for (char& c : suf) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (suf == "off" || suf == "none" || suf == "minimal" || suf == "low" ||
                suf == "medium" || suf == "high" || suf == "xhigh" || suf == "max") {
                apply_effort(suf);
            }
        }
        // 3. Explicit per-request fields always take highest precedence.
        if (const auto* et = jbody.get("enable_thinking"); et && et->is_bool()) {
            apply_effort(et->as_bool(false) ? "high" : "off");
        }
        if (const auto* ctk = jbody.get("chat_template_kwargs"); ctk && ctk->is_object()) {
            if (const auto* et = ctk->get("enable_thinking"); et && et->is_bool()) {
                apply_effort(et->as_bool(enable_thinking) ? "high" : "off");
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
        req->enable_thinking = enable_thinking;
        int eff_budget = (ctx->default_max_thinking_tokens > 0) ? ctx->default_max_thinking_tokens : effort_soft_budget;
        if (const auto* mtt = jbody.get("max_thinking_tokens"); mtt && mtt->is_number()) {
            eff_budget = std::max(0, static_cast<int>(mtt->as_int(0)));
        } else if (const auto* rj = jbody.get("reasoning"); rj && rj->is_object()) {
            if (const auto* mt = rj->get("max_tokens"); mt && mt->is_number()) {
                eff_budget = std::max(0, static_cast<int>(mt->as_int(0)));
            }
        }
        req->max_thinking_tokens = enable_thinking ? eff_budget : 0;

        req->prompt_ids = encode_messages_qwen4(
            ctx->tok, msgs, tool_defs, enable_thinking, reasoning_effort, &req->turn_boundaries,
            &req->root_boundary);
    } else {
        std::string prompt;
        if (const auto* pv = jbody.get("prompt")) {
            if (pv->is_string()) prompt = pv->as_string();
            else if (pv->is_array() && !pv->arr.empty() && pv->arr[0].is_string()) prompt = pv->arr[0].as_string();
        }
        if (prompt.empty()) {
            send_http_json(fd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"prompt required\",\"type\":\"invalid_request_error\"}}");
            return;
        }
        req->prompt_ids = ctx->tok.encode(prompt, true);
    }

    if (req->prompt_ids.empty()) {
        send_http_json(fd, 400, "Bad Request",
                       "{\"error\":{\"message\":\"empty encoded prompt\",\"type\":\"invalid_request_error\"}}");
        return;
    }
    req->prompt_tokens = static_cast<int>(req->prompt_ids.size());
    req->tr.tokenize_ms = now_ms() - req->enqueue_ms;

    {
        std::lock_guard<std::mutex> lk(ctx->queue_mu);
        if (!ctx->accepting_requests || g_stop.load()) {
            send_http_json(fd, 503, "Service Unavailable",
                           "{\"error\":{\"message\":\"server shutting down\",\"type\":\"server_error\"}}");
            return;
        }
        ctx->queue.push_back(req);
    }
    {
        std::lock_guard<std::mutex> slk(ctx->stats.mu);
        ctx->stats.total_requests += 1;
    }
    ctx->queue_cv.notify_one();

    // Wait strictly until scheduler thread marks req->done (prevents socket close / req field races on shutdown!)
    {
        std::unique_lock<std::mutex> lk(req->done_mu);
        req->done_cv.wait(lk, [&]() { return req->done; });
    }

    if (!req->stream) {
        if (!req->ok) {
            send_http_json(fd, 500, "Internal Server Error",
                           "{\"error\":{\"message\":\"" + json_escape(req->err_msg) + "\",\"type\":\"server_error\"}}");
        } else if (is_chat) {
            ParsedAssistantOutput parsed = parse_assistant_output(
                req->full_text, req->enable_thinking, req->req_id, req->tool_param_types);
            std::string finish_r = parsed.tool_calls.empty() ? req->finish_reason : "tool_calls";
            std::ostringstream oss;
            oss << "{\"id\":\"chatcmpl-" << req->req_id
                << "\",\"object\":\"chat.completion\",\"created\":" << unix_sec()
                << ",\"model\":\"" << json_escape(req->model_name)
                << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                << json_escape(parsed.content) << "\"";
            if (!parsed.reasoning.empty()) {
                oss << ",\"reasoning_content\":\"" << json_escape(parsed.reasoning) << "\"";
            }
            if (!parsed.tool_calls.empty()) {
                oss << ",\"tool_calls\":[";
                for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                    if (i > 0) oss << ",";
                    oss << "{\"id\":\"" << json_escape(parsed.tool_calls[i].id)
                        << "\",\"type\":\"function\",\"function\":{\"name\":\""
                        << json_escape(parsed.tool_calls[i].name)
                        << "\",\"arguments\":\"" << json_escape(parsed.tool_calls[i].arguments_json) << "\"}}";
                }
                oss << "]";
            }
            oss << "},\"finish_reason\":\"" << finish_r << "\"}],"
                << "\"usage\":{\"prompt_tokens\":" << req->prompt_tokens
                << ",\"completion_tokens\":" << req->completion_tokens
                << ",\"total_tokens\":" << (req->prompt_tokens + req->completion_tokens)
                << ",\"prompt_tokens_details\":{\"cached_tokens\":" << req->cached_tokens << "}},"
                << "\"timings\":{\"ttft_ms\":" << req->ttft_ms << ",\"total_ms\":" << req->total_ms << "}}";
            send_http_json(fd, 200, "OK", oss.str());
        } else {
            std::ostringstream oss;
            oss << "{\"id\":\"cmpl-" << req->req_id
                << "\",\"object\":\"text_completion\",\"created\":" << unix_sec()
                << ",\"model\":\"" << json_escape(req->model_name)
                << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(req->full_text)
                << "\",\"finish_reason\":\"" << req->finish_reason << "\"}],"
                << "\"usage\":{\"prompt_tokens\":" << req->prompt_tokens
                << ",\"completion_tokens\":" << req->completion_tokens
                << ",\"total_tokens\":" << (req->prompt_tokens + req->completion_tokens)
                << ",\"prompt_tokens_details\":{\"cached_tokens\":" << req->cached_tokens << "}},"
                << "\"timings\":{\"ttft_ms\":" << req->ttft_ms << ",\"total_ms\":" << req->total_ms << "}}";
            send_http_json(fd, 200, "OK", oss.str());
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    std::string model_dir = "C:\\qwen4\\weights\\Qwen4-35B-A3B-exl3-2.65bpw";
    std::string host = "127.0.0.1";
    std::string model_id = "qwen4-35b-a3b";
    int port = 18089;
    int max_slots = 4;
    int kv_tokens = 0;  // 0 => auto-size (267,776 trunk + 4,096 MTP for 4-slot <= 15.50 GiB)
    int prefix_ram_mib = 1536;
    int prefill_wide = 0;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 200.0;
    size_t ssd_cache_mib_override = 0;
    bool has_ssd_cache_mib = false;
    bool load_mtp = true;
    std::string default_reasoning_effort = "off";
    int default_max_thinking_tokens = 0;
    auto env_int = [](const char* name, int def) -> int {
        const char* v = std::getenv(name);
        return (v && v[0] != '\0') ? std::atoi(v) : def;
    };
    // Serving policy: flag > environment > default. Value 0 of each switch gives the old behaviour.
    int park_slots = env_int("QWEN4_SRV_PARK", 0);
    int prefill_srpt = env_int("QWEN4_SRV_SRPT", 1);
    int ckpt_policy = env_int("QWEN4_SRV_CKPT_POLICY", 1);
    int late_probe = env_int("QWEN4_SRV_LATE_PROBE", 1);
    std::string trace_path;
    if (const char* tp = std::getenv("QWEN4_SRV_TRACE")) trace_path = tp;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--model-id" && i + 1 < argc) model_id = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--max-slots" && i + 1 < argc) max_slots = std::atoi(argv[++i]);
        else if (a == "--kv-tokens" && i + 1 < argc) kv_tokens = std::atoi(argv[++i]);
        else if (a == "--prefix-ram-mib" && i + 1 < argc) prefix_ram_mib = std::atoi(argv[++i]);
        else if (a == "--prefill-wide" && i + 1 < argc) prefill_wide = std::clamp(std::atoi(argv[++i]), 0, 2);
        else if ((a == "--ssd-cache-dir" || a == "--prefix-ssd-dir") && i + 1 < argc) ssd_cache_dir = argv[++i];
        else if ((a == "--ssd-cache-gb" || a == "--prefix-ssd-gib") && i + 1 < argc) {
            ssd_cache_gb = std::clamp(std::strtod(argv[++i], nullptr), 0.0, 1048576.0);
        } else if (a == "--ssd-cache-mib" && i + 1 < argc) {
            ssd_cache_mib_override = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
            has_ssd_cache_mib = true;
        } else if (a == "--default-reasoning-effort" && i + 1 < argc) {
            default_reasoning_effort = argv[++i];
        } else if (a == "--max-thinking-tokens" && i + 1 < argc) {
            default_max_thinking_tokens = std::max(0, std::atoi(argv[++i]));
        } else if (a == "--no-mtp") load_mtp = false;
        else if (a == "--park-slots" && i + 1 < argc) park_slots = std::atoi(argv[++i]);
        else if (a == "--prefill-srpt" && i + 1 < argc) prefill_srpt = std::atoi(argv[++i]);
        else if (a == "--ckpt-policy" && i + 1 < argc) ckpt_policy = std::atoi(argv[++i]);
        else if (a == "--late-probe" && i + 1 < argc) late_probe = std::atoi(argv[++i]);
        else if (a == "--trace-file" && i + 1 < argc) trace_path = argv[++i];
    }

#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cerr << "[FAIL] WSAStartup failed\n";
        return 1;
    }
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);
    signal(SIGPIPE, SIG_IGN);
#endif

    ServerContext ctx;
    ctx.model_id = model_id;
    ctx.max_slots = std::max(1, std::min(Qwen4CudaRunner::kMaxSlots, max_slots));
    ctx.prefix_ram_bytes = static_cast<size_t>(std::max(0, prefix_ram_mib)) << 20;
    ctx.ssd_cache_dir = ssd_cache_dir;
    ctx.ssd_cache_budget_bytes = has_ssd_cache_mib
                                     ? (static_cast<uint64_t>(ssd_cache_mib_override) << 20)
                                     : static_cast<uint64_t>(std::llround(ssd_cache_gb * 1024.0 * 1024.0 * 1024.0));
    ctx.default_reasoning_effort = default_reasoning_effort;
    ctx.default_max_thinking_tokens = default_max_thinking_tokens;
    ctx.park_slots = (park_slots != 0);
    ctx.prefill_srpt = (prefill_srpt != 0);
    // Age limit of shortest-first prefill in ms (default 5,000). The environment value is for tests.
    ctx.prefill_age_ms = static_cast<double>(env_int("QWEN4_SRV_PREFILL_AGE_MS", 5000));
    ctx.ckpt_policy = (ckpt_policy != 0) ? 1 : 0;
    ctx.late_probe = (late_probe != 0);
    if (!trace_path.empty()) {
        ctx.trace_file = std::fopen(trace_path.c_str(), "ab");
        if (!ctx.trace_file) std::cerr << "[WARN] cannot open trace file: " << trace_path << "\n";
    }

    std::string err;
    ctx.prefill_wide = prefill_wide;
    ctx.runner.set_prefill_wide(prefill_wide != 0);
    if (!ctx.runner.init(model_dir, kv_tokens, load_mtp, 16, &err, ctx.max_slots)) {
        std::cerr << "[FAIL] runner.init: " << err << "\n";
        return 1;
    }
    // QWEN4_PREFILL_WIDE=1 without the flag: the runner has the wide slab, so use it (mode 1).
    if (ctx.prefill_wide == 0 && ctx.runner.prefill_wide()) ctx.prefill_wide = 1;
    if (!ctx.tok.load(model_dir, &err)) {
        std::cerr << "[FAIL] tokenizer.load: " << err << "\n";
        return 1;
    }
    {
        auto te = ctx.tok.encode("</think>", true);
        if (te.size() == 1) ctx.think_end_id = te[0];
    }

    size_t vram_free = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free, &vram_total);
    std::printf("[SERVER] Serving policy: park_slots=%d prefill_srpt=%d ckpt_policy=%d late_probe=%d trace=%s\n",
                ctx.park_slots ? 1 : 0, ctx.prefill_srpt ? 1 : 0, ctx.ckpt_policy, ctx.late_probe ? 1 : 0,
                trace_path.empty() ? "off" : trace_path.c_str());
    std::printf("[SERVER] Ready on http://%s:%d | model=%s | max_slots=%d | kv=%d+%d | prefix_ram=%d MiB | effort=%s | max_think=%d (end_id=%d) | VRAM=%.1f/%.1f MiB | RSS=%.1f MiB\n",
                host.c_str(), port, ctx.model_id.c_str(), ctx.max_slots,
                ctx.runner.kv_pool().capacity_tokens(),
                ctx.runner.kv_pool().mtp_capacity_tokens(),
                prefix_ram_mib,
                ctx.default_reasoning_effort.c_str(),
                ctx.default_max_thinking_tokens,
                ctx.think_end_id,
                (vram_total - vram_free) / (1024.0 * 1024.0),
                vram_total / (1024.0 * 1024.0),
                get_process_rss_mib());

    SocketFd listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd == kInvalidSocket) {
        std::cerr << "[FAIL] socket() failed\n";
        return 1;
    }
    int opt = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        std::cerr << "[FAIL] invalid bind host: " << host << "\n";
        close_socket(listen_fd);
        return 1;
    }
    if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::cerr << "[FAIL] bind() failed on " << host << ":" << port << "\n";
        close_socket(listen_fd);
        return 1;
    }
    if (::listen(listen_fd, 64) != 0) {
        std::cerr << "[FAIL] listen() failed\n";
        close_socket(listen_fd);
        return 1;
    }
    g_listen_fd.store(listen_fd);

    std::thread outbox_thread(outbox_loop, &ctx);
    std::thread sched_thread(scheduler_loop, &ctx);

    while (!g_stop.load()) {
        sockaddr_in cli{};
        socklen_t cli_len = sizeof(cli);
        SocketFd cfd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&cli), &cli_len);
        if (cfd == kInvalidSocket) {
            if (g_stop.load()) break;
            continue;
        }
        {
            std::lock_guard<std::mutex> clk(ctx.clients_mu);
            ctx.active_client_threads += 1;
            ctx.active_client_fds.insert(cfd);
        }
        std::thread(handle_client, &ctx, cfd).detach();
    }

    g_stop.store(true);
    ctx.queue_cv.notify_all();
    if (sched_thread.joinable()) sched_thread.join();
    {
        std::lock_guard<std::mutex> clk(ctx.clients_mu);
        for (SocketFd cfd : ctx.active_client_fds) shutdown_socket_rw(cfd);
    }
    {
        std::lock_guard<std::mutex> olk(ctx.outbox_mu);
        ctx.outbox_stop = true;
    }
    ctx.outbox_cv.notify_all();
    if (outbox_thread.joinable()) outbox_thread.join();
    {
        std::unique_lock<std::mutex> clk(ctx.clients_mu);
        ctx.clients_cv.wait(clk, [&]() { return ctx.active_client_threads == 0; });
    }
    close_socket(g_listen_fd.exchange(kInvalidSocket));
    ctx.runner.shutdown();
    if (ctx.trace_file) {
        std::fclose(ctx.trace_file);
        ctx.trace_file = nullptr;
    }
#ifdef _WIN32
    WSACleanup();
#endif
    std::printf("[SERVER] Shutdown complete.\n");
    return 0;
}
