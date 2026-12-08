#include "server/request_log.hpp"
#include "core/path_utils.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_set>

namespace ink4060 {

namespace fs = std::filesystem;

namespace {

inline uint64_t mix64_rl(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::string hash128_hex(const void* data, size_t len, uint64_t seed_lo = 0x494b4c4f473031ULL, uint64_t seed_hi = 0x424c4f4230303031ULL) {
    uint64_t lo = seed_lo ^ static_cast<uint64_t>(len);
    uint64_t hi = seed_hi ^ (static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ULL);
    const auto* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        lo = mix64_rl(lo ^ w);
        hi = mix64_rl(hi ^ (w * 0xbf58476d1ce4e5b9ULL + static_cast<uint64_t>(i)));
        i += 8;
    }
    if (i < len) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, len - i);
        lo = mix64_rl(lo ^ tail ^ static_cast<uint64_t>(len));
        hi = mix64_rl(hi ^ (tail * 0x94d049bb133111ebULL + static_cast<uint64_t>(len)));
    }
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(hi),
                  static_cast<unsigned long long>(lo));
    return std::string(buf, 32);
}

std::string hash_prefix_step(const std::string& prev_hex, const std::string& msg_blob_hash) {
    std::string combined = prev_hex + ":" + msg_blob_hash;
    return hash128_hex(combined.data(), combined.size(), 0x5052454649583031ULL, 0x434841494e303031ULL);
}

uint64_t now_unix_ms() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
}

std::string json_esc(const std::string& s) {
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
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", static_cast<unsigned>(c));
                    out += b;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string ext_for_mime(const std::string& mime, const uint8_t* data, size_t len) {
    if (len >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') return "png";
    if (len >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) return "jpg";
    if (len >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0) return "webp";
    if (len >= 4 && std::memcmp(data, "GIF8", 4) == 0) return "gif";
    if (len >= 2 && data[0] == 'P' && (data[1] == '6' || data[1] == '5')) return "ppm";
    if (mime.find("png") != std::string::npos) return "png";
    if (mime.find("jpeg") != std::string::npos || mime.find("jpg") != std::string::npos) return "jpg";
    if (mime.find("webp") != std::string::npos) return "webp";
    if (mime.find("gif") != std::string::npos) return "gif";
    if (mime.find("portable-pixmap") != std::string::npos) return "ppm";
    return "bin";
}

std::string mime_for_ext(const std::string& ext) {
    if (ext == "png") return "image/png";
    if (ext == "jpg" || ext == "jpeg") return "image/jpeg";
    if (ext == "webp") return "image/webp";
    if (ext == "gif") return "image/gif";
    if (ext == "ppm") return "image/x-portable-pixmap";
    return "application/octet-stream";
}

// Strict, lightweight top-level JSON object cursor for requests.jsonl
// (immune to key-like substrings inside error/preview values and handles \uXXXX escapes)
struct LogJsonCursor {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
    }

    bool consume(char c) {
        skip_ws();
        if (pos < s.size() && s[pos] == c) { ++pos; return true; }
        return false;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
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

    bool parse_hex4(uint32_t& out) {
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

    bool parse_string(std::string& out) {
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
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 2 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                            const size_t saved = pos;
                            pos += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                pos = saved;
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

    bool parse_number(double& out) {
        skip_ws();
        if (pos >= s.size()) return false;
        char* endp = nullptr;
        out = std::strtod(s.c_str() + pos, &endp);
        if (endp == s.c_str() + pos) return false;
        pos = static_cast<size_t>(endp - s.c_str());
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (s.compare(pos, 4, "true") == 0) { out = true; pos += 4; return true; }
        if (s.compare(pos, 5, "false") == 0) { out = false; pos += 5; return true; }
        return false;
    }

    bool parse_str_array(std::vector<std::string>& out) {
        out.clear();
        if (!consume('[')) return false;
        if (consume(']')) return true;
        while (pos < s.size()) {
            std::string item;
            if (!parse_string(item)) return false;
            out.push_back(std::move(item));
            if (consume(']')) return true;
            if (!consume(',')) return false;
        }
        return false;
    }

    bool skip_value() {
        skip_ws();
        if (pos >= s.size()) return false;
        const char c = s[pos];
        if (c == '"') { std::string tmp; return parse_string(tmp); }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (pos < s.size()) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
            return false;
        }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (pos < s.size()) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
            return false;
        }
        if (s.compare(pos, 4, "true") == 0) { pos += 4; return true; }
        if (s.compare(pos, 5, "false") == 0) { pos += 5; return true; }
        if (s.compare(pos, 4, "null") == 0) { pos += 4; return true; }
        double num = 0.0;
        return parse_number(num);
    }
};

std::string make_safe_preview(const std::string& s, size_t max_bytes = 120) {
    std::string out;
    out.reserve(std::min(s.size(), max_bytes));
    for (size_t i = 0; i < s.size() && out.size() < max_bytes; ++i) {
        char c = s[i];
        if (c == '\r' || c == '\n' || c == '\t') c = ' ';
        out.push_back(c);
    }
    // Trim any incomplete trailing UTF-8 sequence
    while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0u) == 0x80u) {
        out.pop_back();
    }
    if (!out.empty()) {
        unsigned char last = static_cast<unsigned char>(out.back());
        if (last >= 0xC0u) out.pop_back();
    }
    return out;
}

}  // namespace

bool RequestLogStore::init(const std::string& logs_dir, uint64_t max_bytes, std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    open_ = false;
    entries_.clear();
    id_to_idx_.clear();
    prefix_index_.clear();
    pinned_images_.clear();

    if (logs_dir.empty() || max_bytes == 0) {
        if (err) *err = "Request logging disabled";
        return false;
    }

    const fs::path root_p = utf8_or_acp_to_path(logs_dir);
    const fs::path blobs_p = root_p / "blobs";
    const fs::path images_p = root_p / "images";
    const fs::path jsonl_p = root_p / "requests.jsonl";

    logs_dir_ = path_to_utf8_str(root_p);
    blobs_dir_ = path_to_utf8_str(blobs_p);
    images_dir_ = path_to_utf8_str(images_p);
    jsonl_path_ = path_to_utf8_str(jsonl_p);
    max_bytes_ = max_bytes;

    std::error_code ec;
    fs::create_directories(blobs_p, ec);
    if (ec) {
        if (err) *err = "Cannot create logs/blobs dir: " + ec.message();
        return false;
    }
    fs::create_directories(images_p, ec);
    if (ec) {
        if (err) *err = "Cannot create logs/images dir: " + ec.message();
        return false;
    }

    load_existing_jsonl_locked();
    rebuild_prefix_index_locked();
    enforce_cap_locked();
    open_ = true;
    return true;
}

std::string RequestLogStore::save_image(const uint8_t* data, size_t len, const std::string& media_type) {
    if (!data || len == 0) return "";
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_) return "";
    const std::string h = hash128_hex(data, len, 0x494d473030303031ULL, 0x494e4b3430363031ULL);
    const std::string ext = ext_for_mime(media_type, data, len);
    const std::string fname = h + "." + ext;
    const fs::path images_p = utf8_or_acp_to_path(images_dir_);
    const fs::path dst = images_p / fname;
    std::error_code ec;
    if (!fs::exists(dst, ec)) {
        const fs::path tmp = images_p / (fname + ".tmp");
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
            ofs.close();
            fs::rename(tmp, dst, ec);
            if (ec) {
                fs::remove(tmp, ec);
            }
        }
    }
    pinned_images_[fname] = now_unix_ms();
    return fname;
}

std::string RequestLogStore::write_blob_locked(const std::string& content) {
    if (content.empty()) return "";
    const std::string h = hash128_hex(content.data(), content.size());
    const fs::path blobs_p = utf8_or_acp_to_path(blobs_dir_);
    const fs::path dst = blobs_p / (h + ".json");
    std::error_code ec;
    if (!fs::exists(dst, ec)) {
        const fs::path tmp = blobs_p / (h + ".json.tmp");
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
            ofs.close();
            fs::rename(tmp, dst, ec);
            if (ec) {
                fs::remove(tmp, ec);
            }
        }
    }
    return h;
}

bool RequestLogStore::read_blob_file(const std::string& hash, std::string& out) const {
    out.clear();
    if (hash.empty()) return true;
    const fs::path p = utf8_or_acp_to_path(blobs_dir_) / (hash + ".json");
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

std::vector<std::string> RequestLogStore::resolve_all_msg_blobs_locked(const IndexEntry& e) const {
    // Walk prefix_ref chain iteratively (guard against cycles/depth)
    std::vector<const IndexEntry*> chain;
    std::vector<size_t> lens;
    std::unordered_set<std::string> seen;

    const IndexEntry* cur = &e;
    size_t want = e.total_messages;
    while (cur != nullptr && seen.insert(cur->id).second && chain.size() < 4096) {
        chain.push_back(cur);
        lens.push_back(want);
        if (cur->prefix_ref.empty() || cur->prefix_len == 0) break;
        auto it = id_to_idx_.find(cur->prefix_ref);
        if (it == id_to_idx_.end()) break;
        want = cur->prefix_len;
        cur = &entries_[it->second];
    }

    std::vector<std::string> full;
    full.reserve(e.total_messages);
    for (size_t ci = chain.size(); ci > 0; --ci) {
        const IndexEntry* node = chain[ci - 1];
        const size_t limit = lens[ci - 1];
        // Truncate to node->prefix_len before appending node's delta
        if (full.size() > node->prefix_len) full.resize(node->prefix_len);
        for (const auto& bh : node->delta_blobs) {
            if (full.size() >= limit) break;
            full.push_back(bh);
        }
    }
    return full;
}

std::string RequestLogStore::serialize_entry_line(const IndexEntry& e) const {
    std::ostringstream oss;
    oss << "{\"id\":\"" << json_esc(e.id) << "\""
        << ",\"ts_ms\":" << e.ts_ms
        << ",\"protocol\":\"" << json_esc(e.protocol) << "\""
        << ",\"endpoint\":\"" << json_esc(e.endpoint) << "\""
        << ",\"model\":\"" << json_esc(e.model) << "\""
        << ",\"stream\":" << (e.stream ? "true" : "false")
        << ",\"status\":" << e.http_status
        << ",\"finish_reason\":\"" << json_esc(e.finish_reason) << "\""
        << ",\"error\":\"" << json_esc(e.error) << "\""
        << ",\"prefix_ref\":\"" << json_esc(e.prefix_ref) << "\""
        << ",\"prefix_len\":" << e.prefix_len
        << ",\"total_messages\":" << e.total_messages
        << ",\"delta_messages\":[";
    for (size_t i = 0; i < e.delta_blobs.size(); ++i) {
        if (i) oss << ",";
        oss << "\"" << json_esc(e.delta_blobs[i]) << "\"";
    }
    oss << "],\"tools_blob\":\"" << json_esc(e.tools_blob) << "\""
        << ",\"image_files\":[";
    for (size_t i = 0; i < e.image_files.size(); ++i) {
        if (i) oss << ",";
        oss << "\"" << json_esc(e.image_files[i]) << "\"";
    }
    oss << "],\"resp_thinking_blob\":\"" << json_esc(e.response_thinking_blob) << "\""
        << ",\"resp_content_blob\":\"" << json_esc(e.response_content_blob) << "\""
        << ",\"resp_tools_blob\":\"" << json_esc(e.response_tools_blob) << "\""
        << ",\"preview\":\"" << json_esc(e.preview) << "\""
        << ",\"prompt_tokens\":" << e.prompt_tokens
        << ",\"cached_tokens\":" << e.cached_tokens
        << ",\"completion_tokens\":" << e.completion_tokens
        << ",\"prompt_ms\":" << e.prompt_ms
        << ",\"predicted_ms\":" << e.predicted_ms
        << ",\"prefill_tps\":" << e.prefill_tps
        << ",\"decode_tps\":" << e.decode_tps
        << ",\"draft_proposed\":" << e.draft_proposed
        << ",\"draft_accepted\":" << e.draft_accepted
        << "}";
    return oss.str();
}

bool RequestLogStore::parse_entry_line(const std::string& line, IndexEntry& out) const {
    LogJsonCursor cur{line, 0};
    if (!cur.consume('{')) return false;
    if (cur.consume('}')) return false;

    while (cur.pos < line.size()) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) return false;
        double d = 0.0;
        bool ok = true;
        if (key == "id") ok = cur.parse_string(out.id);
        else if (key == "ts_ms") { ok = cur.parse_number(d); if (ok) out.ts_ms = static_cast<uint64_t>(std::max(0.0, d)); }
        else if (key == "protocol") ok = cur.parse_string(out.protocol);
        else if (key == "endpoint") ok = cur.parse_string(out.endpoint);
        else if (key == "model") ok = cur.parse_string(out.model);
        else if (key == "stream") ok = cur.parse_bool(out.stream);
        else if (key == "status") { ok = cur.parse_number(d); if (ok) out.http_status = static_cast<int>(d); }
        else if (key == "finish_reason") ok = cur.parse_string(out.finish_reason);
        else if (key == "error") ok = cur.parse_string(out.error);
        else if (key == "prefix_ref") ok = cur.parse_string(out.prefix_ref);
        else if (key == "prefix_len") { ok = cur.parse_number(d); if (ok) out.prefix_len = static_cast<size_t>(std::max(0.0, d)); }
        else if (key == "total_messages") { ok = cur.parse_number(d); if (ok) out.total_messages = static_cast<size_t>(std::max(0.0, d)); }
        else if (key == "delta_messages") ok = cur.parse_str_array(out.delta_blobs);
        else if (key == "tools_blob") ok = cur.parse_string(out.tools_blob);
        else if (key == "image_files") ok = cur.parse_str_array(out.image_files);
        else if (key == "resp_thinking_blob") ok = cur.parse_string(out.response_thinking_blob);
        else if (key == "resp_content_blob") ok = cur.parse_string(out.response_content_blob);
        else if (key == "resp_tools_blob") ok = cur.parse_string(out.response_tools_blob);
        else if (key == "preview") ok = cur.parse_string(out.preview);
        else if (key == "prompt_tokens") { ok = cur.parse_number(d); if (ok) out.prompt_tokens = static_cast<int>(d); }
        else if (key == "cached_tokens") { ok = cur.parse_number(d); if (ok) out.cached_tokens = static_cast<int>(d); }
        else if (key == "completion_tokens") { ok = cur.parse_number(d); if (ok) out.completion_tokens = static_cast<int>(d); }
        else if (key == "prompt_ms") { ok = cur.parse_number(d); if (ok) out.prompt_ms = d; }
        else if (key == "predicted_ms") { ok = cur.parse_number(d); if (ok) out.predicted_ms = d; }
        else if (key == "prefill_tps") { ok = cur.parse_number(d); if (ok) out.prefill_tps = d; }
        else if (key == "decode_tps") { ok = cur.parse_number(d); if (ok) out.decode_tps = d; }
        else if (key == "draft_proposed") { ok = cur.parse_number(d); if (ok) out.draft_proposed = static_cast<uint64_t>(std::max(0.0, d)); }
        else if (key == "draft_accepted") { ok = cur.parse_number(d); if (ok) out.draft_accepted = static_cast<uint64_t>(std::max(0.0, d)); }
        else ok = cur.skip_value();
        if (!ok) return false;
        if (cur.consume('}')) return !out.id.empty();
        if (!cur.consume(',')) return false;
    }
    return false;
}

void RequestLogStore::load_existing_jsonl_locked() {
    std::ifstream ifs(utf8_or_acp_to_path(jsonl_path_), std::ios::binary);
    if (!ifs) return;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        IndexEntry e{};
        if (parse_entry_line(line, e)) {
            id_to_idx_[e.id] = entries_.size();
            entries_.push_back(std::move(e));
        }
    }
}

void RequestLogStore::rebuild_prefix_index_locked() {
    id_to_idx_.clear();
    prefix_index_.clear();
    for (size_t i = 0; i < entries_.size(); ++i) {
        id_to_idx_[entries_[i].id] = i;
    }
    for (const auto& e : entries_) {
        const auto all_blobs = resolve_all_msg_blobs_locked(e);
        std::string cur_h = "ROOT";
        for (size_t k = 0; k < all_blobs.size(); ++k) {
            cur_h = hash_prefix_step(cur_h, all_blobs[k]);
            prefix_index_[cur_h] = {e.id, k + 1};
        }
    }
}

void RequestLogStore::rewrite_jsonl_locked() {
    const fs::path tmp = utf8_or_acp_to_path(logs_dir_) / "requests.jsonl.tmp";
    const fs::path dst = utf8_or_acp_to_path(jsonl_path_);
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return;
    for (const auto& e : entries_) {
        const std::string line = serialize_entry_line(e);
        ofs.write(line.data(), static_cast<std::streamsize>(line.size()));
        ofs.put('\n');
    }
    ofs.close();
    std::error_code ec;
    fs::rename(tmp, dst, ec);
    if (ec) {
        // Fallback overwrite on Windows if destination exists
        ec.clear();
        fs::remove(dst, ec);
        ec.clear();
        fs::rename(tmp, dst, ec);
    }
}

uint64_t RequestLogStore::compute_disk_usage_locked(size_t* out_blobs, size_t* out_imgs) const {
    uint64_t total = 0;
    size_t nb = 0, ni = 0;
    std::error_code ec;
    const fs::path jsonl_p = utf8_or_acp_to_path(jsonl_path_);
    const fs::path blobs_p = utf8_or_acp_to_path(blobs_dir_);
    const fs::path images_p = utf8_or_acp_to_path(images_dir_);
    if (fs::exists(jsonl_p, ec)) {
        total += fs::file_size(jsonl_p, ec);
    }
    ec.clear();
    for (const auto& de : fs::directory_iterator(blobs_p, ec)) {
        if (de.is_regular_file(ec)) {
            total += de.file_size(ec);
            ++nb;
        }
    }
    ec.clear();
    for (const auto& de : fs::directory_iterator(images_p, ec)) {
        if (de.is_regular_file(ec)) {
            total += de.file_size(ec);
            ++ni;
        }
    }
    if (out_blobs) *out_blobs = nb;
    if (out_imgs) *out_imgs = ni;
    return total;
}

void RequestLogStore::enforce_cap_locked() {
    if (max_bytes_ == 0) return;
    if (compute_disk_usage_locked() <= max_bytes_) return;

    const fs::path blobs_p = utf8_or_acp_to_path(blobs_dir_);
    const fs::path images_p = utf8_or_acp_to_path(images_dir_);

    auto compute_blobs_and_images = [&]() -> uint64_t {
        uint64_t total = 0;
        std::error_code ec;
        for (const auto& de : fs::directory_iterator(blobs_p, ec)) {
            if (de.is_regular_file(ec)) total += de.file_size(ec);
        }
        ec.clear();
        for (const auto& de : fs::directory_iterator(images_p, ec)) {
            if (de.is_regular_file(ec)) total += de.file_size(ec);
        }
        return total;
    };

    auto prune_unreferenced = [&](bool respect_pinned) {
        const uint64_t now_ms = now_unix_ms();
        constexpr uint64_t kPinGraceMs = 10ULL * 60ULL * 1000ULL;
        std::unordered_set<std::string> live_blobs;
        std::unordered_set<std::string> live_imgs;
        for (const auto& e : entries_) {
            for (const auto& b : e.delta_blobs) live_blobs.insert(b);
            if (!e.tools_blob.empty()) live_blobs.insert(e.tools_blob);
            if (!e.response_thinking_blob.empty()) live_blobs.insert(e.response_thinking_blob);
            if (!e.response_content_blob.empty()) live_blobs.insert(e.response_content_blob);
            if (!e.response_tools_blob.empty()) live_blobs.insert(e.response_tools_blob);
            for (const auto& im : e.image_files) live_imgs.insert(im);
        }
        if (respect_pinned) {
            for (auto it = pinned_images_.begin(); it != pinned_images_.end();) {
                if (now_ms >= it->second && (now_ms - it->second) > kPinGraceMs) {
                    it = pinned_images_.erase(it);
                } else {
                    live_imgs.insert(it->first);
                    ++it;
                }
            }
        } else {
            pinned_images_.clear();
        }

        std::error_code ec;
        for (const auto& de : fs::directory_iterator(blobs_p, ec)) {
            if (!de.is_regular_file(ec)) continue;
            std::string stem = path_to_utf8_str(de.path().stem());
            if (live_blobs.find(stem) == live_blobs.end()) {
                fs::remove(de.path(), ec);
            }
        }
        ec.clear();
        for (const auto& de : fs::directory_iterator(images_p, ec)) {
            if (!de.is_regular_file(ec)) continue;
            std::string fn = path_to_utf8_str(de.path().filename());
            if (live_imgs.find(fn) == live_imgs.end()) {
                fs::remove(de.path(), ec);
            }
        }
    };

    // 1. First sweep orphaned blobs/images (e.g. from failed 400 requests) without dropping valid entries
    prune_unreferenced(true);
    if (compute_disk_usage_locked() <= max_bytes_) return;

    // Track exact post-rewrite JSONL size so dropping oldest entries accounts for requests.jsonl shrinkage
    // without wiping all surviving entries when requests.jsonl dominates disk usage.
    uint64_t exact_jsonl_bytes = 0;
    for (const auto& e : entries_) {
        exact_jsonl_bytes += static_cast<uint64_t>(serialize_entry_line(e).size() + 1);
    }
    uint64_t blobs_imgs_bytes = compute_blobs_and_images();
    if (blobs_imgs_bytes + exact_jsonl_bytes <= max_bytes_) {
        // Stale/uncompacted JSONL lines pushed usage over cap; compact without dropping any valid entry
        rewrite_jsonl_locked();
        return;
    }

    // 2. Iteratively drop oldest entries while re-anchoring surviving children so reconstruction stays intact
    bool modified = false;
    while (!entries_.empty() && (blobs_imgs_bytes + exact_jsonl_bytes > max_bytes_)) {
        const uint64_t drop_line_bytes = static_cast<uint64_t>(serialize_entry_line(entries_.front()).size() + 1);
        exact_jsonl_bytes = (exact_jsonl_bytes >= drop_line_bytes) ? (exact_jsonl_bytes - drop_line_bytes) : 0;

        const std::string drop_id = entries_.front().id;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].prefix_ref == drop_id) {
                const uint64_t old_len = static_cast<uint64_t>(serialize_entry_line(entries_[i]).size() + 1);
                auto full = resolve_all_msg_blobs_locked(entries_[i]);
                entries_[i].prefix_ref.clear();
                entries_[i].prefix_len = 0;
                entries_[i].delta_blobs = std::move(full);
                const uint64_t new_len = static_cast<uint64_t>(serialize_entry_line(entries_[i]).size() + 1);
                exact_jsonl_bytes = (exact_jsonl_bytes >= old_len) ? (exact_jsonl_bytes - old_len + new_len) : new_len;
            }
        }
        entries_.erase(entries_.begin());
        id_to_idx_.clear();
        for (size_t i = 0; i < entries_.size(); ++i) id_to_idx_[entries_[i].id] = i;
        modified = true;

        prune_unreferenced(true);
        blobs_imgs_bytes = compute_blobs_and_images();
    }

    if (modified) {
        rewrite_jsonl_locked();
        rebuild_prefix_index_locked();
    }
    // Final fallback if entries_ is empty and oversized pinned/orphan files still exceed cap
    if (entries_.empty() && compute_disk_usage_locked() > max_bytes_) {
        prune_unreferenced(false);
    }
}

void RequestLogStore::set_redacted_api_key(const std::string& api_key) {
    std::lock_guard<std::mutex> lk(mu_);
    redacted_api_key_ = (api_key.size() >= 8) ? api_key : std::string();
}

void RequestLogStore::log_request(const LoggedRequestInput& in) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_) return;

    const std::string esc_api_key = redacted_api_key_.empty() ? std::string() : json_esc(redacted_api_key_);
    auto replace_all = [](std::string& out, const std::string& needle) {
        if (needle.empty()) return;
        size_t pos = 0;
        while ((pos = out.find(needle, pos)) != std::string::npos) {
            out.replace(pos, needle.size(), "[REDACTED]");
            pos += 10;
        }
    };
    auto redact_secret = [&](const std::string& s, bool json_context = false) -> std::string {
        if (redacted_api_key_.empty()) return s;
        const bool has_raw = (s.find(redacted_api_key_) != std::string::npos);
        const bool has_esc = (json_context && esc_api_key != redacted_api_key_ &&
                              s.find(esc_api_key) != std::string::npos);
        if (!has_raw && !has_esc) return s;
        std::string out = s;
        if (has_esc) replace_all(out, esc_api_key);
        if (has_raw) replace_all(out, redacted_api_key_);
        return out;
    };

    IndexEntry e{};
    e.id = in.id;
    e.ts_ms = now_unix_ms();
    e.protocol = in.protocol;
    e.endpoint = in.endpoint;
    e.model = in.model;
    e.stream = in.stream;
    e.http_status = in.http_status;
    e.finish_reason = in.finish_reason;
    e.error = redact_secret(in.error, false);
    e.image_files = in.image_files;
    e.prompt_tokens = in.prompt_tokens;
    e.cached_tokens = in.cached_tokens;
    e.completion_tokens = in.completion_tokens;
    e.prompt_ms = in.prompt_ms;
    e.predicted_ms = in.predicted_ms;
    e.prefill_tps = in.prefill_tps;
    e.decode_tps = in.decode_tps;
    e.draft_proposed = in.draft_proposed;
    e.draft_accepted = in.draft_accepted;

    // 1. Write content-addressed message blobs (deduplicated on disk!)
    std::vector<std::string> msg_hashes;
    msg_hashes.reserve(in.canonical_messages_json.size());
    for (const auto& mj : in.canonical_messages_json) {
        msg_hashes.push_back(write_blob_locked(redact_secret(mj, true)));
    }
    e.total_messages = msg_hashes.size();

    // 2. Find longest shared multi-turn prefix across existing logged requests
    std::string best_ref;
    size_t best_len = 0;
    std::string cur_h = "ROOT";
    for (size_t k = 0; k < msg_hashes.size(); ++k) {
        cur_h = hash_prefix_step(cur_h, msg_hashes[k]);
        auto it = prefix_index_.find(cur_h);
        if (it != prefix_index_.end() && it->second.second == k + 1) {
            best_ref = it->second.first;
            best_len = k + 1;
        }
    }
    e.prefix_ref = best_ref;
    e.prefix_len = best_len;
    for (size_t k = best_len; k < msg_hashes.size(); ++k) {
        e.delta_blobs.push_back(msg_hashes[k]);
    }

    // 3. Tools & response blobs (content-addressed!)
    const std::string safe_thinking = redact_secret(in.response_thinking, false);
    const std::string safe_content = redact_secret(in.response_content, false);
    if (!in.tools_json.empty()) e.tools_blob = write_blob_locked(redact_secret(in.tools_json, true));
    if (!safe_thinking.empty()) e.response_thinking_blob = write_blob_locked(safe_thinking);
    if (!safe_content.empty()) e.response_content_blob = write_blob_locked(safe_content);
    if (!in.response_tool_calls.empty()) {
        std::ostringstream toss;
        toss << "[";
        for (size_t i = 0; i < in.response_tool_calls.size(); ++i) {
            if (i) toss << ",";
            const auto& tc = in.response_tool_calls[i];
            toss << "{\"id\":\"" << json_esc(tc.id) << "\",\"name\":\"" << json_esc(redact_secret(tc.name, false))
                 << "\",\"arguments\":" << (tc.arguments_json.empty() ? "{}" : redact_secret(tc.arguments_json, true)) << "}";
        }
        toss << "]";
        e.response_tools_blob = write_blob_locked(toss.str());
    }

    if (!safe_content.empty()) {
        e.preview = make_safe_preview(safe_content);
    } else if (!in.response_tool_calls.empty()) {
        e.preview = "[tool_call: " + redact_secret(in.response_tool_calls[0].name, false) + "]";
    } else if (!safe_thinking.empty()) {
        e.preview = make_safe_preview(safe_thinking);
    } else if (!e.error.empty()) {
        e.preview = "ERROR: " + make_safe_preview(e.error);
    }

    // 4. Append compact index line to requests.jsonl
    {
        std::ofstream ofs(utf8_or_acp_to_path(jsonl_path_), std::ios::binary | std::ios::app);
        if (ofs) {
            const std::string line = serialize_entry_line(e);
            ofs.write(line.data(), static_cast<std::streamsize>(line.size()));
            ofs.put('\n');
        }
    }

    // 5. Register in memory + prefix index
    const size_t new_idx = entries_.size();
    id_to_idx_[e.id] = new_idx;
    cur_h = "ROOT";
    for (size_t k = 0; k < msg_hashes.size(); ++k) {
        cur_h = hash_prefix_step(cur_h, msg_hashes[k]);
        prefix_index_[cur_h] = {e.id, k + 1};
    }
    entries_.push_back(std::move(e));
    for (const auto& im : in.image_files) {
        pinned_images_.erase(im);
    }

    // 6. Enforce strict max_bytes cap (default 500 MB)
    enforce_cap_locked();
}

std::string RequestLogStore::list_recent_json(size_t limit) const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t nb = 0, ni = 0;
    const uint64_t used = open_ ? compute_disk_usage_locked(&nb, &ni) : 0;

    std::ostringstream oss;
    oss << "{\"used_bytes\":" << used
        << ",\"max_bytes\":" << max_bytes_
        << ",\"total_entries\":" << entries_.size()
        << ",\"blob_count\":" << nb
        << ",\"image_count\":" << ni
        << ",\"requests\":[";
    const size_t n = entries_.size();
    const size_t count = std::min(n, limit);
    for (size_t i = 0; i < count; ++i) {
        if (i) oss << ",";
        const auto& e = entries_[n - 1 - i];
        oss << "{\"id\":\"" << json_esc(e.id) << "\""
            << ",\"ts_ms\":" << e.ts_ms
            << ",\"protocol\":\"" << json_esc(e.protocol) << "\""
            << ",\"endpoint\":\"" << json_esc(e.endpoint) << "\""
            << ",\"stream\":" << (e.stream ? "true" : "false")
            << ",\"status\":" << e.http_status
            << ",\"finish_reason\":\"" << json_esc(e.finish_reason) << "\""
            << ",\"prefix_ref\":\"" << json_esc(e.prefix_ref) << "\""
            << ",\"prefix_len\":" << e.prefix_len
            << ",\"delta_count\":" << e.delta_blobs.size()
            << ",\"total_messages\":" << e.total_messages
            << ",\"image_count\":" << e.image_files.size()
            << ",\"prompt_tokens\":" << e.prompt_tokens
            << ",\"cached_tokens\":" << e.cached_tokens
            << ",\"completion_tokens\":" << e.completion_tokens
            << ",\"prefill_tps\":" << e.prefill_tps
            << ",\"decode_tps\":" << e.decode_tps
            << ",\"preview\":\"" << json_esc(e.preview) << "\"}";
    }
    oss << "]}";
    return oss.str();
}

bool RequestLogStore::get_detail_json(const std::string& id, std::string& out_json) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = id_to_idx_.find(id);
    if (it == id_to_idx_.end()) return false;
    const IndexEntry& e = entries_[it->second];

    const auto all_blobs = resolve_all_msg_blobs_locked(e);
    std::string tools_raw, think_raw, content_raw, tools_resp_raw;
    if (!e.tools_blob.empty()) (void)read_blob_file(e.tools_blob, tools_raw);
    if (!e.response_thinking_blob.empty()) (void)read_blob_file(e.response_thinking_blob, think_raw);
    if (!e.response_content_blob.empty()) (void)read_blob_file(e.response_content_blob, content_raw);
    if (!e.response_tools_blob.empty()) (void)read_blob_file(e.response_tools_blob, tools_resp_raw);

    std::ostringstream oss;
    oss << "{\"id\":\"" << json_esc(e.id) << "\""
        << ",\"ts_ms\":" << e.ts_ms
        << ",\"protocol\":\"" << json_esc(e.protocol) << "\""
        << ",\"endpoint\":\"" << json_esc(e.endpoint) << "\""
        << ",\"model\":\"" << json_esc(e.model) << "\""
        << ",\"stream\":" << (e.stream ? "true" : "false")
        << ",\"status\":" << e.http_status
        << ",\"finish_reason\":\"" << json_esc(e.finish_reason) << "\""
        << ",\"error\":\"" << json_esc(e.error) << "\""
        << ",\"prefix_ref\":\"" << json_esc(e.prefix_ref) << "\""
        << ",\"prefix_len\":" << e.prefix_len
        << ",\"delta_count\":" << e.delta_blobs.size()
        << ",\"messages\":[";
    for (size_t i = 0; i < all_blobs.size(); ++i) {
        if (i) oss << ",";
        std::string mj;
        if (read_blob_file(all_blobs[i], mj) && !mj.empty()) {
            oss << mj;
        } else {
            oss << "{\"role\":\"unknown\",\"content\":\"[blob pruned]\"}";
        }
    }
    oss << "],\"tools\":" << (tools_raw.empty() ? "[]" : tools_raw)
        << ",\"image_files\":[";
    for (size_t i = 0; i < e.image_files.size(); ++i) {
        if (i) oss << ",";
        oss << "\"" << json_esc(e.image_files[i]) << "\"";
    }
    oss << "],\"response\":{\"thinking\":\"" << json_esc(think_raw)
        << "\",\"content\":\"" << json_esc(content_raw)
        << "\",\"tool_calls\":" << (tools_resp_raw.empty() ? "[]" : tools_resp_raw) << "}"
        << ",\"metrics\":{\"prompt_tokens\":" << e.prompt_tokens
        << ",\"cached_tokens\":" << e.cached_tokens
        << ",\"completion_tokens\":" << e.completion_tokens
        << ",\"prompt_ms\":" << e.prompt_ms
        << ",\"predicted_ms\":" << e.predicted_ms
        << ",\"prefill_tps\":" << e.prefill_tps
        << ",\"decode_tps\":" << e.decode_tps
        << ",\"draft_proposed\":" << e.draft_proposed
        << ",\"draft_accepted\":" << e.draft_accepted << "}}";
    out_json = oss.str();
    return true;
}

bool RequestLogStore::read_image_file(const std::string& filename,
                                      std::vector<uint8_t>& out_bytes,
                                      std::string& out_mime) const {
    out_bytes.clear();
    out_mime.clear();
    // Strict basename validation: <hex>.<ext>, zero path traversal
    if (filename.size() < 5 || filename.size() > 64) return false;
    const size_t dot = filename.find('.');
    if (dot == std::string::npos || dot == 0 || dot + 1 >= filename.size()) return false;
    if (filename.find('.', dot + 1) != std::string::npos) return false;
    for (size_t i = 0; i < dot; ++i) {
        const char c = filename[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    const std::string ext = filename.substr(dot + 1);
    for (char c : ext) {
        if (!(c >= 'a' && c <= 'z')) return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (!open_) return false;
    const fs::path p = utf8_or_acp_to_path(images_dir_) / filename;
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > 64 * 1024 * 1024) return false;
    ifs.seekg(0, std::ios::beg);
    out_bytes.resize(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(out_bytes.data()), sz)) {
        out_bytes.clear();
        return false;
    }
    out_mime = mime_for_ext(ext);
    return true;
}

RequestLogStats RequestLogStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    RequestLogStats s{};
    s.max_bytes = max_bytes_;
    s.entry_count = entries_.size();
    s.logs_dir = logs_dir_;
    if (open_) {
        s.used_bytes = compute_disk_usage_locked(&s.blob_count, &s.image_count);
    }
    return s;
}

}  // namespace ink4060
