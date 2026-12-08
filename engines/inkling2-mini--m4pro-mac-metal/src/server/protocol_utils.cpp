#include "server/protocol_utils.hpp"
#include "core/path_utils.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace ink4060 {

namespace fs = std::filesystem;

namespace {

void write_canonical_json(const JsonVal& v, std::ostringstream& oss) {
    switch (v.type) {
        case JsonVal::J_NULL: oss << "null"; break;
        case JsonVal::J_BOOL: oss << (v.b ? "true" : "false"); break;
        case JsonVal::J_NUM: {
            if (!std::isfinite(v.num)) {
                oss << "null";
            } else if (std::floor(v.num) == v.num && std::fabs(v.num) < 9007199254740992.0) {
                oss << static_cast<int64_t>(v.num);
            } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.15g", v.num);
                oss << buf;
            }
            break;
        }
        case JsonVal::J_STR:
            oss << "\"" << json_escape_str(v.str) << "\"";
            break;
        case JsonVal::J_ARR: {
            oss << "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) oss << ",";
                write_canonical_json(v.arr[i], oss);
            }
            oss << "]";
            break;
        }
        case JsonVal::J_OBJ: {
            std::vector<std::string> keys;
            keys.reserve(v.obj.size());
            for (const auto& kv : v.obj) keys.push_back(kv.first);
            std::sort(keys.begin(), keys.end());
            oss << "{";
            for (size_t i = 0; i < keys.size(); ++i) {
                if (i) oss << ",";
                oss << "\"" << json_escape_str(keys[i]) << "\":";
                write_canonical_json(v.obj.at(keys[i]), oss);
            }
            oss << "}";
            break;
        }
    }
}

}  // namespace

std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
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

std::string extract_valid_utf8_prefix(std::string& pending_buf) {
    std::string out;
    size_t i = 0;
    const size_t n = pending_buf.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(pending_buf[i]);
        size_t need = 0;
        if (b0 < 0x80u) need = 1;
        else if ((b0 & 0xE0u) == 0xC0u) need = 2;
        else if ((b0 & 0xF0u) == 0xE0u) need = 3;
        else if ((b0 & 0xF8u) == 0xF0u && b0 <= 0xF4u) need = 4;
        else {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        if (i + need > n) break;
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(pending_buf[i + k]) & 0xC0u) != 0x80u) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        out.append(pending_buf, i, need);
        i += need;
    }
    if (i > 0) pending_buf.erase(0, i);
    return out;
}

bool decode_chunked_body_consumed(const std::string& raw_chunks,
                                  std::string& out_body,
                                  size_t max_bytes,
                                  size_t* out_consumed) {
    out_body.clear();
    if (out_consumed) *out_consumed = 0;
    size_t pos = 0;
    const size_t n = raw_chunks.size();
    while (true) {
        const size_t crlf = raw_chunks.find("\r\n", pos);
        if (crlf == std::string::npos) return false;
        std::string size_line = raw_chunks.substr(pos, crlf - pos);
        const size_t semi = size_line.find(';');
        if (semi != std::string::npos) size_line.resize(semi);
        size_t st = 0;
        while (st < size_line.size() && (size_line[st] == ' ' || size_line[st] == '\t')) ++st;
        size_t en = size_line.size();
        while (en > st && (size_line[en - 1] == ' ' || size_line[en - 1] == '\t')) --en;
        if (st >= en) return false;

        size_t chunk_sz = 0;
        for (size_t k = st; k < en; ++k) {
            const char c = size_line[k];
            size_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<size_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<size_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') d = static_cast<size_t>(10 + c - 'A');
            else return false;
            if (chunk_sz > (max_bytes >> 4) + 1) return false;
            chunk_sz = (chunk_sz << 4) | d;
        }
        pos = crlf + 2;
        if (chunk_sz == 0) {
            if (pos + 2 <= n && raw_chunks[pos] == '\r' && raw_chunks[pos + 1] == '\n') {
                if (out_consumed) *out_consumed = pos + 2;
                return true;
            }
            const size_t tr_end = raw_chunks.find("\r\n\r\n", pos);
            if (tr_end != std::string::npos) {
                if (out_consumed) *out_consumed = tr_end + 4;
                return true;
            }
            return false;
        }
        if (out_body.size() + chunk_sz > max_bytes) return false;
        if (pos + chunk_sz + 2 > n) return false;
        out_body.append(raw_chunks, pos, chunk_sz);
        pos += chunk_sz;
        if (raw_chunks[pos] != '\r' || raw_chunks[pos + 1] != '\n') return false;
        pos += 2;
    }
}

bool find_stop_sequence_match(const std::string& text,
                              size_t start_pos,
                              const std::vector<std::string>& stop_strings,
                              size_t& out_pos,
                              std::string& out_matched) {
    out_pos = std::string::npos;
    out_matched.clear();
    if (stop_strings.empty() || start_pos >= text.size()) return false;
    for (const auto& st : stop_strings) {
        if (st.empty()) continue;
        const size_t pos = text.find(st, start_pos);
        if (pos != std::string::npos && (out_pos == std::string::npos || pos < out_pos)) {
            out_pos = pos;
            out_matched = st;
        }
    }
    return out_pos != std::string::npos;
}

std::string format_anthropic_prompt_too_long(size_t actual_tokens, size_t max_allowed_tokens) {
    return "prompt is too long: " + std::to_string(actual_tokens) +
           " tokens > " + std::to_string(max_allowed_tokens) + " maximum";
}

void JsonParser::skip_ws() {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
}

void JsonParser::append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool JsonParser::parse_hex4(uint32_t& out) {
    if (pos + 4 > s.size()) return false;
    out = 0;
    for (int i = 0; i < 4; ++i) {
        char c = s[pos++];
        out <<= 4;
        if (c >= '0' && c <= '9') out |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') out |= static_cast<uint32_t>(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') out |= static_cast<uint32_t>(10 + c - 'A');
        else return false;
    }
    return true;
}

bool JsonParser::parse_string(std::string& out) {
    skip_ws();
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char e = s[pos++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) return false;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 2 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                        const size_t saved_pos = pos;
                        pos += 2;
                        uint32_t lo = 0;
                        if (!parse_hex4(lo)) return false;
                        if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        } else {
                            pos = saved_pos;
                            cp = 0xFFFDu;
                        }
                    } else if (cp >= 0xD800u && cp <= 0xDFFFu) {
                        cp = 0xFFFDu;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool JsonParser::parse_val(JsonVal& v) {
    skip_ws();
    if (pos >= s.size()) return false;
    char c = s[pos];
    if (c == '"') {
        v.type = JsonVal::J_STR;
        return parse_string(v.str);
    }
    if (c == '{') {
        v.type = JsonVal::J_OBJ;
        ++pos;
        skip_ws();
        if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
        while (pos < s.size()) {
            std::string k;
            if (!parse_string(k)) return false;
            skip_ws();
            if (pos >= s.size() || s[pos] != ':') return false;
            ++pos;
            JsonVal child;
            if (!parse_val(child)) return false;
            v.obj[std::move(k)] = std::move(child);
            skip_ws();
            if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
            if (pos >= s.size() || s[pos] != ',') return false;
            ++pos;
        }
        return false;
    }
    if (c == '[') {
        v.type = JsonVal::J_ARR;
        ++pos;
        skip_ws();
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        while (pos < s.size()) {
            JsonVal child;
            if (!parse_val(child)) return false;
            v.arr.push_back(std::move(child));
            skip_ws();
            if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
            if (pos >= s.size() || s[pos] != ',') return false;
            ++pos;
        }
        return false;
    }
    if (s.compare(pos, 4, "true") == 0) { v.type = JsonVal::J_BOOL; v.b = true; pos += 4; return true; }
    if (s.compare(pos, 5, "false") == 0) { v.type = JsonVal::J_BOOL; v.b = false; pos += 5; return true; }
    if (s.compare(pos, 4, "null") == 0) { v.type = JsonVal::J_NULL; pos += 4; return true; }
    if (c == '-' || (c >= '0' && c <= '9')) {
        char* endp = nullptr;
        v.num = std::strtod(s.c_str() + pos, &endp);
        if (endp == s.c_str() + pos) return false;
        pos = static_cast<size_t>(endp - s.c_str());
        v.type = JsonVal::J_NUM;
        return true;
    }
    return false;
}

std::string to_canonical_json(const JsonVal& v) {
    std::ostringstream oss;
    write_canonical_json(v, oss);
    return oss.str();
}

std::string canonicalize_args_object(const JsonVal* args_val) {
    if (!args_val) return "{}";
    if (args_val->type == JsonVal::J_OBJ) {
        return to_canonical_json(*args_val);
    }
    if (args_val->type == JsonVal::J_STR && !args_val->str.empty()) {
        JsonParser p{args_val->str, 0};
        JsonVal parsed;
        if (p.parse_val(parsed) && parsed.type == JsonVal::J_OBJ) {
            return to_canonical_json(parsed);
        }
    }
    return "{}";
}

std::string build_tools_declare_json(const JsonVal* tools_val,
                                     bool anthropic_schema,
                                     const std::string& filter_tool_name,
                                     bool disable_tools) {
    if (disable_tools || !tools_val || tools_val->type != JsonVal::J_ARR || tools_val->arr.empty()) {
        return "";
    }
    JsonVal specs;
    specs.type = JsonVal::J_ARR;
    for (const auto& t : tools_val->arr) {
        if (t.type != JsonVal::J_OBJ) continue;
        const JsonVal* fn = t.get("function");
        const JsonVal* src = (fn && fn->type == JsonVal::J_OBJ) ? fn : &t;
        const JsonVal* nv = src->get("name");
        if (!nv || nv->type != JsonVal::J_STR || nv->str.empty()) continue;
        if (!filter_tool_name.empty() && nv->str != filter_tool_name) continue;

        JsonVal spec;
        spec.type = JsonVal::J_OBJ;
        JsonVal desc;
        desc.type = JsonVal::J_STR;
        if (const auto* dv = src->get("description"); dv && dv->type == JsonVal::J_STR) desc.str = dv->str;
        spec.obj["description"] = std::move(desc);

        JsonVal nm;
        nm.type = JsonVal::J_STR;
        nm.str = nv->str;
        spec.obj["name"] = std::move(nm);

        const JsonVal* pv = anthropic_schema ? src->get("input_schema") : src->get("parameters");
        if (!pv) pv = src->get("parameters");
        if (!pv) pv = src->get("input_schema");
        if (pv && pv->type == JsonVal::J_OBJ) {
            spec.obj["parameters"] = *pv;
        } else {
            JsonVal empty_obj;
            empty_obj.type = JsonVal::J_OBJ;
            spec.obj["parameters"] = std::move(empty_obj);
        }

        JsonVal tp;
        tp.type = JsonVal::J_STR;
        tp.str = "function";
        if (!anthropic_schema) {
            if (const auto* tv = t.get("type"); tv && tv->type == JsonVal::J_STR && !tv->str.empty()) tp.str = tv->str;
        }
        spec.obj["type"] = std::move(tp);
        specs.arr.push_back(std::move(spec));
    }
    if (specs.arr.empty()) return "";
    return to_canonical_json(specs);
}

size_t find_anthropic_compaction_start(const JsonVal& messages_arr) {
    if (messages_arr.type != JsonVal::J_ARR) return 0;
    size_t start_msg_idx = 0;
    for (size_t i = 0; i < messages_arr.arr.size(); ++i) {
        const auto& m = messages_arr.arr[i];
        if (m.type != JsonVal::J_OBJ) continue;
        const auto* c = m.get("content");
        if (c && c->type == JsonVal::J_ARR) {
            for (const auto& blk : c->arr) {
                if (blk.type == JsonVal::J_OBJ) {
                    if (const auto* tp = blk.get("type"); tp && tp->type == JsonVal::J_STR && tp->str == "compaction") {
                        start_msg_idx = i;
                    }
                }
            }
        }
    }
    return start_msg_idx;
}

void ModelOutputParser::feed(const std::string& chunk) {
    if (chunk.empty()) return;
    buf_ += chunk;
    process(false);
}

void ModelOutputParser::finish() {
    process(true);
}

void ModelOutputParser::emit_thinking(const std::string& s) {
    if (s.empty()) return;
    full_thinking_ += s;
    if (on_thinking) on_thinking(s);
}

void ModelOutputParser::emit_text(const std::string& s) {
    if (s.empty()) return;
    full_text_ += s;
    if (on_text) on_text(s);
}

void ModelOutputParser::emit_tool(const std::string& raw_payload, bool is_json) {
    std::string trimmed = raw_payload;
    while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.front()))) trimmed.erase(trimmed.begin());
    while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.back()))) trimmed.pop_back();
    if (trimmed.empty() && header_name_.empty()) return;

    ParsedToolCall tc{};
    tc.id = id_prefix_ + std::to_string(req_id_) + "_" + std::to_string(tool_calls_.size());
    tc.name = header_name_;
    tc.arguments_json = "{}";

    if (is_json && !trimmed.empty()) {
        auto try_parse = [&](const std::string& candidate) -> bool {
            JsonParser p{candidate, 0};
            JsonVal root;
            if (!p.parse_val(root) || root.type != JsonVal::J_OBJ) return false;
            if (const auto* nv = root.get("name"); nv && nv->type == JsonVal::J_STR && !nv->str.empty()) {
                tc.name = nv->str;
            }
            if (const auto* av = root.get("args")) {
                tc.arguments_json = canonicalize_args_object(av);
            } else if (const auto* av2 = root.get("arguments")) {
                tc.arguments_json = canonicalize_args_object(av2);
            } else {
                tc.arguments_json = to_canonical_json(root);
            }
            return true;
        };
        if (!try_parse(trimmed)) {
            const size_t lb = trimmed.find('{');
            const size_t rb = trimmed.rfind('}');
            if (lb != std::string::npos && rb != std::string::npos && rb > lb) {
                (void)try_parse(trimmed.substr(lb, rb - lb + 1));
            }
        }
    } else if (!trimmed.empty()) {
        JsonVal obj;
        obj.type = JsonVal::J_OBJ;
        JsonVal txt;
        txt.type = JsonVal::J_STR;
        txt.str = trimmed;
        obj.obj["input"] = std::move(txt);
        tc.arguments_json = to_canonical_json(obj);
    }

    if (tc.name.empty()) tc.name = "tool";
    tool_calls_.push_back(tc);
    if (on_tool_call) on_tool_call(tc);
    header_name_.clear();
}

std::string ModelOutputParser::trim_copy(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

void ModelOutputParser::process(bool final_flush) {
    while (!buf_.empty()) {
        if (state_ == SEEK_HEADER) {
            // Consume leading framing markers
            if (buf_.rfind("<|message_model|>", 0) == 0) {
                buf_.erase(0, 17);
                saw_model_prefix_ = true;
                header_name_.clear();
                continue;
            }
            if (buf_.rfind("<|end_message|>", 0) == 0) {
                buf_.erase(0, 15);
                saw_model_prefix_ = false;
                header_name_.clear();
                continue;
            }
            if (buf_.rfind("<|content_model_end_sampling|>", 0) == 0) {
                buf_.erase(0, 30);
                continue;
            }

            // Look for any content tag
            struct TagCand { const char* tag; State next_state; };
            static constexpr TagCand kTags[] = {
                {"<|content_thinking|>", IN_THINKING},
                {"<|content_text|>", IN_TEXT},
                {"<|content_invoke_tool_json|>", IN_TOOL_JSON},
                {"<|content_invoke_tool_text|>", IN_TOOL_TEXT},
            };
            size_t best_pos = std::string::npos;
            size_t best_len = 0;
            State best_next = IN_TEXT;
            for (const auto& tc : kTags) {
                const size_t p = buf_.find(tc.tag);
                if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                    best_pos = p;
                    best_len = std::strlen(tc.tag);
                    best_next = tc.next_state;
                }
            }
            if (best_pos != std::string::npos) {
                header_name_ = trim_copy(buf_.substr(0, best_pos));
                buf_.erase(0, best_pos + best_len);
                tool_buf_.clear();
                state_ = best_next;
                continue;
            }

            if (!final_flush) {
                // Could buf_ be a prefix of <|message_model|>, <|end_message|>, <|content_*|>, or <tool_name><|content_...
                const bool could_be_tag = ((buf_ == "<" || buf_.rfind("<|", 0) == 0) && buf_.size() < 40);
                const bool waiting_tool_hdr = (saw_model_prefix_ && buf_.size() < 128);
                if (could_be_tag || waiting_tool_hdr) {
                    break;
                }
                // Plain unframed text
                state_ = IN_TEXT;
                continue;
            } else {
                // Final flush in SEEK_HEADER: drop stray partial control tags (<|...), emit any real text (incl. <div>)
                if ((buf_ == "<" || buf_.rfind("<|", 0) == 0) && buf_.find("|>") == std::string::npos) {
                    buf_.clear();
                } else {
                    emit_text(buf_);
                    buf_.clear();
                }
                break;
            }
        } else if (state_ == IN_THINKING || state_ == IN_TEXT) {
            const size_t tag_pos = buf_.find("<|");
            if (tag_pos == std::string::npos) {
                size_t emit_len = buf_.size();
                if (!final_flush && !buf_.empty() && buf_.back() == '<') {
                    --emit_len;
                }
                if (emit_len > 0) {
                    std::string piece = buf_.substr(0, emit_len);
                    buf_.erase(0, emit_len);
                    if (state_ == IN_THINKING) emit_thinking(piece);
                    else emit_text(piece);
                }
                break;
            }
            if (tag_pos > 0) {
                std::string piece = buf_.substr(0, tag_pos);
                buf_.erase(0, tag_pos);
                if (state_ == IN_THINKING) emit_thinking(piece);
                else emit_text(piece);
            }
            // Now buf_ starts with "<|"
            const size_t end_pos = buf_.find("|>", 2);
            if (end_pos == std::string::npos) {
                if (!final_flush && buf_.size() < 48) {
                    break;  // Wait for closing |>
                }
                // Not a control tag (or truncated control tag prefix at EOF)
                if (final_flush) {
                    static constexpr const char* kCtrlTags[] = {
                        "<|end_message|>",
                        "<|message_model|>",
                        "<|content_text|>",
                        "<|content_thinking|>",
                        "<|content_invoke_tool_json|>",
                        "<|content_invoke_tool_text|>",
                        "<|content_model_end_sampling|>",
                    };
                    bool is_trunc_ctrl = false;
                    for (const char* ct : kCtrlTags) {
                        if (std::strncmp(ct, buf_.c_str(), buf_.size()) == 0) {
                            is_trunc_ctrl = true;
                            break;
                        }
                    }
                    if (is_trunc_ctrl) {
                        buf_.clear();
                        break;
                    }
                }
                std::string lit = buf_;
                buf_.clear();
                if (state_ == IN_THINKING) emit_thinking(lit);
                else emit_text(lit);
                break;
            }
            const std::string tag = buf_.substr(0, end_pos + 2);
            if (tag == "<|end_message|>" || tag == "<|content_model_end_sampling|>") {
                buf_.erase(0, tag.size());
                saw_model_prefix_ = false;
                header_name_.clear();
                state_ = SEEK_HEADER;
                continue;
            } else if (tag == "<|message_model|>") {
                buf_.erase(0, tag.size());
                saw_model_prefix_ = true;
                header_name_.clear();
                state_ = SEEK_HEADER;
                continue;
            } else if (tag == "<|content_thinking|>") {
                buf_.erase(0, tag.size());
                state_ = IN_THINKING;
                continue;
            } else if (tag == "<|content_text|>") {
                buf_.erase(0, tag.size());
                state_ = IN_TEXT;
                continue;
            } else if (tag == "<|content_invoke_tool_json|>") {
                buf_.erase(0, tag.size());
                tool_buf_.clear();
                state_ = IN_TOOL_JSON;
                continue;
            } else if (tag == "<|content_invoke_tool_text|>") {
                buf_.erase(0, tag.size());
                tool_buf_.clear();
                state_ = IN_TOOL_TEXT;
                continue;
            } else {
                // Literal <|...|> inside code/text: emit verbatim!
                buf_.erase(0, tag.size());
                if (state_ == IN_THINKING) emit_thinking(tag);
                else emit_text(tag);
                continue;
            }
        } else {
            // IN_TOOL_JSON or IN_TOOL_TEXT
            const bool is_json = (state_ == IN_TOOL_JSON);
            size_t p_end = buf_.find("<|end_message|>");
            size_t p_eos = buf_.find("<|content_model_end_sampling|>");
            size_t p_mdl = buf_.find("<|message_model|>");
            size_t cut = std::string::npos;
            size_t tag_len = 0;
            bool next_is_model = false;
            if (p_end != std::string::npos && (cut == std::string::npos || p_end < cut)) {
                cut = p_end; tag_len = 15; next_is_model = false;
            }
            if (p_eos != std::string::npos && (cut == std::string::npos || p_eos < cut)) {
                cut = p_eos; tag_len = 30; next_is_model = false;
            }
            if (p_mdl != std::string::npos && (cut == std::string::npos || p_mdl < cut)) {
                cut = p_mdl; tag_len = 17; next_is_model = true;
            }
            if (cut != std::string::npos) {
                tool_buf_ += buf_.substr(0, cut);
                buf_.erase(0, cut + tag_len);
                emit_tool(tool_buf_, is_json);
                tool_buf_.clear();
                saw_model_prefix_ = next_is_model;
                state_ = SEEK_HEADER;
                continue;
            }
            if (final_flush) {
                tool_buf_ += buf_;
                buf_.clear();
                emit_tool(tool_buf_, is_json);
                tool_buf_.clear();
                state_ = SEEK_HEADER;
            }
            break;
        }
    }
}

bool load_app_settings_file(const std::string& path, AppSettings& out, std::string* err) {
    if (path.empty()) return false;
    std::ifstream ifs(utf8_or_acp_to_path(path), std::ios::binary);
    if (!ifs) {
        if (err) *err = "Config file not found: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string txt = oss.str();
    JsonParser p{txt, 0};
    JsonVal root;
    if (!p.parse_val(root) || root.type != JsonVal::J_OBJ) {
        if (err) *err = "Invalid JSON in config file: " + path;
        return false;
    }
    if (const auto* pv = root.get("port"); pv && pv->type == JsonVal::J_NUM && std::isfinite(pv->num)) {
        const int pt = static_cast<int>(pv->num);
        if (pt >= 1024 && pt <= 65535) out.port = pt;
    }
    if (const auto* lv = root.get("allow_lan"); lv && lv->type == JsonVal::J_BOOL) {
        out.allow_lan = lv->b;
    }
    if (const auto* kv = root.get("api_key"); kv && kv->type == JsonVal::J_STR) {
        out.api_key = kv->str;
    }
    if (const auto* mv = root.get("max_active_requests"); mv && mv->type == JsonVal::J_NUM && std::isfinite(mv->num)) {
        const int ma = static_cast<int>(mv->num);
        if (ma >= 0 && ma <= 256) out.max_active_requests = ma;
    }
    return true;
}

bool save_app_settings_file(const std::string& path, const AppSettings& cfg, std::string* err) {
    if (path.empty()) {
        if (err) *err = "Config path is empty";
        return false;
    }
    std::error_code ec;
    const fs::path p = utf8_or_acp_to_path(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);

    std::ostringstream oss;
    oss << "{\n"
        << "  \"port\": " << cfg.port << ",\n"
        << "  \"allow_lan\": " << (cfg.allow_lan ? "true" : "false") << ",\n"
        << "  \"api_key\": \"" << json_escape_str(cfg.api_key) << "\",\n"
        << "  \"max_active_requests\": " << cfg.max_active_requests << "\n"
        << "}\n";
    const std::string content = oss.str();

    const fs::path tmp = utf8_or_acp_to_path(path + ".tmp");
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "Cannot write config file: " + path;
        return false;
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.close();

    ec.clear();
    fs::rename(tmp, p, ec);
    if (ec) {
        ec.clear();
        fs::remove(p, ec);
        ec.clear();
        fs::rename(tmp, p, ec);
        if (ec) {
            if (err) *err = "Failed replacing config file: " + ec.message();
            return false;
        }
    }
    return true;
}

}  // namespace ink4060
