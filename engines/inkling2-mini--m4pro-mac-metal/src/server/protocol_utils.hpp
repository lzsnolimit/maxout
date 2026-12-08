#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink4060 {

struct AppSettings {
    int port = 18088;
    bool allow_lan = false;
    std::string api_key;
    int max_active_requests = 4;  // default 4 for 4-way joint speculative batching (~115 tok/s)
};

// IPv4 peer-address classification helpers (host byte order) for Management UI access control.
inline bool is_loopback_ipv4(uint32_t ip_host_order) noexcept {
    return ((ip_host_order >> 24) == 127u);
}

// Loopback (127.0.0.0/8), RFC1918 LAN (10/8, 172.16/12, 192.168/16),
// Tailscale / CGNAT (100.64.0.0/10), and link-local (169.254.0.0/16).
inline bool is_private_or_tailscale_ipv4(uint32_t ip_host_order) noexcept {
    const uint32_t o1 = (ip_host_order >> 24) & 0xFFu;
    const uint32_t o2 = (ip_host_order >> 16) & 0xFFu;
    if (o1 == 127u) return true;
    if (o1 == 10u) return true;
    if (o1 == 172u && (o2 >= 16u && o2 <= 31u)) return true;
    if (o1 == 192u && o2 == 168u) return true;
    if (o1 == 100u && (o2 >= 64u && o2 <= 127u)) return true;
    if (o1 == 169u && o2 == 254u) return true;
    return false;
}

inline bool is_mgmt_peer_allowed(uint32_t ip_host_order, bool allow_lan) noexcept {
    if (is_loopback_ipv4(ip_host_order)) return true;
    return allow_lan && is_private_or_tailscale_ipv4(ip_host_order);
}

bool load_app_settings_file(const std::string& path, AppSettings& out, std::string* err = nullptr);
bool save_app_settings_file(const std::string& path, const AppSettings& cfg, std::string* err = nullptr);

// Pure C++20 JSON / UTF-8 / HTTP Chunked / Stop-Sequence / Anthropic helpers
std::string json_escape_str(const std::string& s);
std::string extract_valid_utf8_prefix(std::string& pending_buf);
bool decode_chunked_body_consumed(const std::string& raw_chunks,
                                  std::string& out_body,
                                  size_t max_bytes = 64ULL * 1024ULL * 1024ULL,
                                  size_t* out_consumed = nullptr);

// Earliest stop-sequence match in `text` starting at `start_pos`.
bool find_stop_sequence_match(const std::string& text,
                              size_t start_pos,
                              const std::vector<std::string>& stop_strings,
                              size_t& out_pos,
                              std::string& out_matched);

// Exact Anthropic error message format required by Claude Code /compact auto-trigger.
std::string format_anthropic_prompt_too_long(size_t actual_tokens, size_t max_allowed_tokens);

// Minimal, strict recursive-descent JSON parser + canonical sorted-key serializer.
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != J_OBJ) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
};

struct JsonParser {
    const std::string& s;
    size_t pos = 0;

    void skip_ws();
    static void append_utf8(std::string& out, uint32_t cp);
    bool parse_hex4(uint32_t& out);
    bool parse_string(std::string& out);
    bool parse_val(JsonVal& v);
};

std::string to_canonical_json(const JsonVal& v);
std::string canonicalize_args_object(const JsonVal* args_val);

// Build canonical tool_declare JSON matching the Inkling-2 chat template specification.
std::string build_tools_declare_json(const JsonVal* tools_val,
                                     bool anthropic_schema,
                                     const std::string& filter_tool_name,
                                     bool disable_tools);

// Lightweight Anthropic compaction compatibility: returns index of the last message
// containing a {"type":"compaction"} content block (0 if none), dropping prior history.
size_t find_anthropic_compaction_start(const JsonVal& messages_arr);

// Streaming parser for Inkling-2 control tags: splits <|content_thinking|>, <|content_text|>,
// <|content_invoke_tool_json|>, <|content_invoke_tool_text|> cleanly without leaking partial tags
// or dropping unframed text starting with '<' (e.g. <div>).
struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;  // valid JSON object string "{...}"
};

class ModelOutputParser {
public:
    ModelOutputParser(uint64_t req_id, const std::string& id_prefix)
        : req_id_(req_id), id_prefix_(id_prefix) {}

    std::function<void(const std::string&)> on_thinking;
    std::function<void(const std::string&)> on_text;
    std::function<void(const ParsedToolCall&)> on_tool_call;

    void feed(const std::string& chunk);
    void finish();

    const std::string& full_thinking() const { return full_thinking_; }
    const std::string& full_text() const { return full_text_; }
    const std::vector<ParsedToolCall>& tool_calls() const { return tool_calls_; }

private:
    enum State { SEEK_HEADER, IN_THINKING, IN_TEXT, IN_TOOL_JSON, IN_TOOL_TEXT };

    void emit_thinking(const std::string& s);
    void emit_text(const std::string& s);
    void emit_tool(const std::string& raw_payload, bool is_json);
    static std::string trim_copy(const std::string& s);
    void process(bool final_flush);

    uint64_t req_id_ = 0;
    std::string id_prefix_;
    State state_ = SEEK_HEADER;
    bool saw_model_prefix_ = false;
    std::string header_name_;
    std::string buf_;
    std::string tool_buf_;
    std::string full_thinking_;
    std::string full_text_;
    std::vector<ParsedToolCall> tool_calls_;
};

}  // namespace ink4060
