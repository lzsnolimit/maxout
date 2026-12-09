// Byte-level BPE tokenizer for the tokenizer.json of Inkling 2 Mini (o200k split rule, GPT-2 byte map,
// ignore_merges). Ported from engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/src/tokenizer/bpe_tokenizer.cpp;
// the chat template moved to tokenizer/chat_template.cpp.
#include "tokenizer/bpe_tokenizer.hpp"
#include "tokenizer/unicode_tables.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace mx {

namespace {

inline void append_utf8(std::string& out, uint32_t cp) {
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

struct Utf8Cp {
    uint32_t cp;
    size_t start;
    size_t end;
};

std::vector<Utf8Cp> decode_utf8_cps(const std::string& s) {
    std::vector<Utf8Cp> cps;
    cps.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const size_t st = i;
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        uint32_t cp = 0xFFFDu;
        if (b0 < 0x80u) {
            cp = b0;
            i += 1;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            if ((b1 & 0xC0u) == 0x80u) {
                cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
                i += 2;
            } else {
                cp = b0;
                i += 1;
            }
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < n) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
                i += 3;
            } else {
                cp = b0;
                i += 1;
            }
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < n) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
                i += 4;
            } else {
                cp = b0;
                i += 1;
            }
        } else {
            cp = b0;
            i += 1;
        }
        cps.push_back({cp, st, i});
    }
    return cps;
}

inline int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Fast streaming JSON cursor with full \uXXXX + UTF-16 surrogate pair support
struct TokJsonCursor {
    const char* data = nullptr;
    size_t len = 0;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len) {
            const char c = data[pos];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
            else break;
        }
    }

    bool consume(char c) {
        skip_ws();
        if (pos < len && data[pos] == c) {
            ++pos;
            return true;
        }
        return false;
    }

    char peek() {
        skip_ws();
        return (pos < len) ? data[pos] : '\0';
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > len) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const int h = hex_val(data[pos + i]);
            if (h < 0) return false;
            v = (v << 4) | static_cast<uint32_t>(h);
        }
        pos += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= len || data[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < len) {
            const char c = data[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= len) return false;
                const char e = data[pos++];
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
                        uint32_t u1 = 0;
                        if (!parse_hex4(u1)) return false;
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu && pos + 6 <= len &&
                            data[pos] == '\\' && data[pos + 1] == 'u') {
                            pos += 2;
                            uint32_t u2 = 0;
                            if (!parse_hex4(u2)) return false;
                            if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                                const uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                                append_utf8(out, cp);
                            } else {
                                append_utf8(out, u1);
                                append_utf8(out, u2);
                            }
                        } else {
                            append_utf8(out, u1);
                        }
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

    bool parse_int(int64_t& out) {
        skip_ws();
        if (pos >= len) return false;
        bool neg = false;
        if (data[pos] == '-') {
            neg = true;
            ++pos;
        }
        if (pos >= len || !std::isdigit(static_cast<unsigned char>(data[pos]))) return false;
        int64_t v = 0;
        while (pos < len && std::isdigit(static_cast<unsigned char>(data[pos]))) {
            v = v * 10 + (data[pos++] - '0');
        }
        out = neg ? -v : v;
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (pos + 4 <= len && std::memcmp(data + pos, "true", 4) == 0) {
            pos += 4;
            out = true;
            return true;
        }
        if (pos + 5 <= len && std::memcmp(data + pos, "false", 5) == 0) {
            pos += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool skip_string() {
        skip_ws();
        if (pos >= len || data[pos] != '"') return false;
        ++pos;
        while (pos < len) {
            const char c = data[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= len) return false;
                ++pos;
            }
        }
        return false;
    }

    bool skip_value() {
        skip_ws();
        if (pos >= len) return false;
        const char c = data[pos];
        if (c == '"') return skip_string();
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                if (!skip_string() || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (pos + 4 <= len && std::memcmp(data + pos, "true", 4) == 0) { pos += 4; return true; }
        if (pos + 5 <= len && std::memcmp(data + pos, "false", 5) == 0) { pos += 5; return true; }
        if (pos + 4 <= len && std::memcmp(data + pos, "null", 4) == 0) { pos += 4; return true; }
        // Number
        const char* st = data + pos;
        char* end = nullptr;
        (void)std::strtod(st, &end);
        if (end == st) return false;
        pos = static_cast<size_t>(end - data);
        return true;
    }
};

inline uint64_t pack_pair(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

// Match case-insensitive ASCII contraction (?i:'s|'t|'re|'ve|'m|'ll|'d) at cps[idx]
size_t match_contraction(const std::vector<Utf8Cp>& cps, size_t idx) {
    const size_t n = cps.size();
    if (idx + 1 >= n || cps[idx].cp != '\'') return 0;
    const uint32_t c1 = cps[idx + 1].cp;
    const char l1 = (c1 < 128) ? static_cast<char>(std::tolower(static_cast<unsigned char>(c1))) : 0;
    if (l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd') return 2;
    if (idx + 2 < n) {
        const uint32_t c2 = cps[idx + 2].cp;
        const char l2 = (c2 < 128) ? static_cast<char>(std::tolower(static_cast<unsigned char>(c2))) : 0;
        if ((l1 == 'r' && l2 == 'e') || (l1 == 'v' && l2 == 'e') || (l1 == 'l' && l2 == 'l')) return 3;
    }
    return 0;
}

inline bool is_word_prefix(uint32_t cp) {
    return cp != '\r' && cp != '\n' && !unicode::is_letter(cp) && !unicode::is_number(cp);
}

// Match [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+ starting at s; returns end index or 0 if no match.
size_t match_u_star_l_plus(const std::vector<Utf8Cp>& cps, size_t s) {
    const size_t n = cps.size();
    size_t u_end = s;
    while (u_end < n && unicode::is_upper_group(cps[u_end].cp)) ++u_end;
    size_t l_end = u_end;
    while (l_end < n && unicode::is_lower_group(cps[l_end].cp)) ++l_end;
    if (l_end > u_end) return l_end;
    // Backtrack inside [s, u_end) to find the last char in LowerGroup (handles Lm, Lo, M overlap!)
    for (size_t i = u_end; i > s; --i) {
        if (unicode::is_lower_group(cps[i - 1].cp)) return i;
    }
    return 0;
}

// Match [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]* starting at s; returns end index or 0 if no match.
size_t match_u_plus_l_star(const std::vector<Utf8Cp>& cps, size_t s) {
    const size_t n = cps.size();
    size_t u_end = s;
    while (u_end < n && unicode::is_upper_group(cps[u_end].cp)) ++u_end;
    if (u_end == s) return 0;
    size_t l_end = u_end;
    while (l_end < n && unicode::is_lower_group(cps[l_end].cp)) ++l_end;
    return l_end;
}

}  // namespace

void BpeTokenizer::init_byte_tables() {
    bool is_printable[256] = {};
    for (int b = '!'; b <= '~'; ++b) is_printable[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_printable[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_printable[b] = true;

    cp_to_byte_.clear();
    cp_to_byte_.reserve(512);
    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = is_printable[b] ? static_cast<uint32_t>(b) : (256u + extra++);
        byte_to_u8_[b].clear();
        append_utf8(byte_to_u8_[b], cp);
        cp_to_byte_[cp] = static_cast<uint8_t>(b);
    }
}

std::string BpeTokenizer::bytes_to_gpt2_unicode(const std::string& bytes) const {
    std::string out;
    out.reserve(bytes.size() * 2);
    for (unsigned char b : bytes) {
        out.append(byte_to_u8_[b]);
    }
    return out;
}

std::string BpeTokenizer::gpt2_unicode_to_bytes(const std::string& text) const {
    const auto cps = decode_utf8_cps(text);
    std::string out;
    out.reserve(text.size());
    for (const auto& item : cps) {
        auto it = cp_to_byte_.find(item.cp);
        if (it != cp_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(text.data() + item.start, item.end - item.start);
        }
    }
    return out;
}

std::vector<std::string> BpeTokenizer::pretokenize_o200k(const std::string& text) {
    std::vector<std::string> pieces;
    if (text.empty()) return pieces;
    const auto cps = decode_utf8_cps(text);
    const size_t n = cps.size();
    size_t i = 0;
    while (i < n) {
        size_t end = 0;

        // Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
        if (is_word_prefix(cps[i].cp) && i + 1 < n) {
            size_t e = match_u_star_l_plus(cps, i + 1);
            if (e > 0) end = e + match_contraction(cps, e);
        }
        if (end == 0) {
            size_t e = match_u_star_l_plus(cps, i);
            if (e > 0) end = e + match_contraction(cps, e);
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
        if (end == 0) {
            if (is_word_prefix(cps[i].cp) && i + 1 < n) {
                size_t e = match_u_plus_l_star(cps, i + 1);
                if (e > 0) end = e + match_contraction(cps, e);
            }
            if (end == 0) {
                size_t e = match_u_plus_l_star(cps, i);
                if (e > 0) end = e + match_contraction(cps, e);
            }
        }

        // Branch 3: \p{N}{1,3}
        if (end == 0 && unicode::is_number(cps[i].cp)) {
            size_t j = i;
            while (j < n && j < i + 3 && unicode::is_number(cps[j].cp)) ++j;
            end = j;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if (end == 0) {
            auto is_punct = [](uint32_t cp) {
                return !unicode::is_space(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);
            };
            size_t s = i;
            if (cps[i].cp == ' ' && i + 1 < n && is_punct(cps[i + 1].cp)) {
                s = i + 1;
            }
            if (is_punct(cps[s].cp)) {
                size_t j = s;
                while (j < n && is_punct(cps[j].cp)) ++j;
                while (j < n && (cps[j].cp == '\r' || cps[j].cp == '\n' || cps[j].cp == '/')) ++j;
                end = j;
            }
        }

        // Branch 5: \s*[\r\n]+
        if (end == 0 && unicode::is_space(cps[i].cp)) {
            size_t j = i;
            size_t last_nl = std::numeric_limits<size_t>::max();
            while (j < n && unicode::is_space(cps[j].cp)) {
                if (cps[j].cp == '\r' || cps[j].cp == '\n') last_nl = j;
                ++j;
            }
            if (last_nl != std::numeric_limits<size_t>::max()) {
                end = last_nl + 1;
            } else {
                // Branch 6: \s+(?!\S)
                if (j == n) {
                    end = j;
                } else if (j - 1 > i) {
                    end = j - 1;
                } else {
                    // Branch 7: \s+
                    end = j;
                }
            }
        }

        // Fallback (should never happen since branches cover all codepoints, but guarantee forward progress)
        if (end <= i) end = i + 1;

        pieces.emplace_back(text.data() + cps[i].start, cps[end - 1].end - cps[i].start);
        i = end;
    }
    return pieces;
}

bool BpeTokenizer::load_from_file(const std::string& path, std::string* err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "Cannot open tokenizer file: " + path;
        return false;
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0) {
        if (err) *err = "Empty tokenizer file: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::string content(static_cast<size_t>(sz), '\0');
    if (!f.read(content.data(), sz)) {
        if (err) *err = "Failed reading tokenizer file: " + path;
        return false;
    }
    return load_from_json_str(content, err);
}

bool BpeTokenizer::load_from_json_str(const std::string& json_text, std::string* err) {
    loaded_ = false;
    ignore_merges_ = true;
    vocab_.clear();
    id_to_token_.clear();
    id_is_special_.clear();
    merges_.clear();
    added_tokens_.clear();
    added_token_map_.clear();
    init_byte_tables();

    TokJsonCursor cur{json_text.data(), json_text.size(), 0};
    if (!cur.consume('{')) {
        if (err) *err = "tokenizer.json: expected '{'";
        return false;
    }

    int32_t max_id = -1;
    std::vector<std::pair<std::string, std::string>> raw_merges;

    if (!cur.consume('}')) {
        while (true) {
            std::string key;
            if (!cur.parse_string(key) || !cur.consume(':')) {
                if (err) *err = "tokenizer.json: parse key error at offset " + std::to_string(cur.pos);
                return false;
            }
            if (key == "added_tokens") {
                if (!cur.consume('[')) {
                    if (err) *err = "tokenizer.json: expected '[' for added_tokens";
                    return false;
                }
                if (!cur.consume(']')) {
                    while (true) {
                        if (!cur.consume('{')) return false;
                        AddedToken at{};
                        if (!cur.consume('}')) {
                            while (true) {
                                std::string ak;
                                if (!cur.parse_string(ak) || !cur.consume(':')) return false;
                                if (ak == "id") { int64_t v = 0; if (!cur.parse_int(v)) return false; at.id = static_cast<int32_t>(v); }
                                else if (ak == "content") { if (!cur.parse_string(at.content)) return false; }
                                else if (ak == "special") { if (!cur.parse_bool(at.special)) return false; }
                                else if (ak == "single_word") { if (!cur.parse_bool(at.single_word)) return false; }
                                else if (ak == "lstrip") { if (!cur.parse_bool(at.lstrip)) return false; }
                                else if (ak == "rstrip") { if (!cur.parse_bool(at.rstrip)) return false; }
                                else if (ak == "normalized") { if (!cur.parse_bool(at.normalized)) return false; }
                                else if (!cur.skip_value()) return false;
                                if (cur.consume('}')) break;
                                if (!cur.consume(',')) return false;
                            }
                        }
                        if (at.id >= 0 && !at.content.empty()) {
                            added_tokens_.push_back(at);
                            added_token_map_[at.content] = at.id;
                            if (at.id > max_id) max_id = at.id;
                        }
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
            } else if (key == "model") {
                if (!cur.consume('{')) {
                    if (err) *err = "tokenizer.json: expected '{' for model";
                    return false;
                }
                if (!cur.consume('}')) {
                    while (true) {
                        std::string mk;
                        if (!cur.parse_string(mk) || !cur.consume(':')) return false;
                        if (mk == "ignore_merges") {
                            if (cur.peek() == 'n') { cur.skip_value(); ignore_merges_ = false; }
                            else if (!cur.parse_bool(ignore_merges_)) return false;
                        } else if (mk == "vocab") {
                            if (!cur.consume('{')) return false;
                            vocab_.reserve(210000);
                            if (!cur.consume('}')) {
                                std::string tok;
                                while (true) {
                                    int64_t id = 0;
                                    if (!cur.parse_string(tok) || !cur.consume(':') || !cur.parse_int(id)) return false;
                                    vocab_.emplace(tok, static_cast<int32_t>(id));
                                    if (id > max_id) max_id = static_cast<int32_t>(id);
                                    if (cur.consume('}')) break;
                                    if (!cur.consume(',')) return false;
                                }
                            }
                        } else if (mk == "merges") {
                            if (!cur.consume('[')) return false;
                            raw_merges.reserve(210000);
                            if (!cur.consume(']')) {
                                std::string a, b, s;
                                while (true) {
                                    const char p = cur.peek();
                                    if (p == '[') {
                                        if (!cur.consume('[') || !cur.parse_string(a) || !cur.consume(',') ||
                                            !cur.parse_string(b) || !cur.consume(']')) {
                                            if (err) *err = "tokenizer.json: malformed array merge entry";
                                            return false;
                                        }
                                        raw_merges.emplace_back(std::move(a), std::move(b));
                                    } else if (p == '"') {
                                        if (!cur.parse_string(s)) return false;
                                        const size_t sp = s.find(' ');
                                        if (sp != std::string::npos) {
                                            raw_merges.emplace_back(s.substr(0, sp), s.substr(sp + 1));
                                        }
                                    } else {
                                        if (err) *err = "tokenizer.json: unexpected merge entry";
                                        return false;
                                    }
                                    if (cur.consume(']')) break;
                                    if (!cur.consume(',')) return false;
                                }
                            }
                        } else {
                            if (!cur.skip_value()) return false;
                        }
                        if (cur.consume('}')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
            } else {
                if (!cur.skip_value()) return false;
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) return false;
        }
    }

    if (vocab_.empty() || max_id < 0) {
        if (err) *err = "tokenizer.json: empty vocab";
        return false;
    }

    // Build reverse lookup tables
    id_to_token_.assign(static_cast<size_t>(max_id) + 1, std::string());
    id_is_special_.assign(static_cast<size_t>(max_id) + 1, 0);
    for (const auto& kv : vocab_) {
        if (kv.second >= 0 && static_cast<size_t>(kv.second) < id_to_token_.size()) {
            id_to_token_[static_cast<size_t>(kv.second)] = kv.first;
        }
    }
    for (const auto& at : added_tokens_) {
        if (at.id >= 0 && static_cast<size_t>(at.id) < id_to_token_.size()) {
            id_to_token_[static_cast<size_t>(at.id)] = at.content;
            id_is_special_[static_cast<size_t>(at.id)] = at.special ? 1 : 0;
        }
        if (at.content == "<|content_model_end_sampling|>") eos_id_ = at.id;
        if (at.content == "<|endoftext|>") pad_id_ = at.id;
    }

    // Sort added_tokens longest-first for greedy literal matching
    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) {
                  if (a.content.size() != b.content.size()) return a.content.size() > b.content.size();
                  return a.id < b.id;
              });

    // Index merges by (id_a, id_b) -> (rank, id_ab)
    merges_.reserve(raw_merges.size() * 2);
    for (size_t rank = 0; rank < raw_merges.size(); ++rank) {
        auto ita = vocab_.find(raw_merges[rank].first);
        auto itb = vocab_.find(raw_merges[rank].second);
        if (ita == vocab_.end() || itb == vocab_.end()) continue;
        std::string merged = raw_merges[rank].first + raw_merges[rank].second;
        auto itm = vocab_.find(merged);
        if (itm == vocab_.end()) continue;
        const uint64_t pk = pack_pair(ita->second, itb->second);
        if (merges_.find(pk) == merges_.end()) {
            merges_.emplace(pk, MergeInfo{static_cast<uint32_t>(rank), itm->second});
        }
    }

    loaded_ = true;
    return true;
}

int32_t BpeTokenizer::token_to_id(const std::string& token) const {
    auto it_a = added_token_map_.find(token);
    if (it_a != added_token_map_.end()) return it_a->second;
    auto it_v = vocab_.find(token);
    if (it_v != vocab_.end()) return it_v->second;
    return -1;
}

void BpeTokenizer::bpe_encode_piece(const std::string& raw_utf8, std::vector<int32_t>& out) const {
    if (raw_utf8.empty()) return;
    const std::string piece = bytes_to_gpt2_unicode(raw_utf8);

    // Inkling-2 / o200k has ignore_merges=true: if the whole piece is in vocab, emit directly!
    if (ignore_merges_) {
        auto it = vocab_.find(piece);
        if (it != vocab_.end()) {
            out.push_back(it->second);
            return;
        }
    }

    // Initialize symbol list from individual bytes
    std::vector<int32_t> ids;
    ids.reserve(raw_utf8.size());
    for (unsigned char b : raw_utf8) {
        auto it = vocab_.find(byte_to_u8_[b]);
        if (it != vocab_.end()) {
            ids.push_back(it->second);
        }
    }
    if (ids.size() <= 1) {
        out.insert(out.end(), ids.begin(), ids.end());
        return;
    }

    // Iterative BPE merge: repeatedly merge lowest-rank adjacent pair
    while (ids.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        int32_t best_merged = -1;
        int32_t best_a = -1, best_b = -1;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            auto it = merges_.find(pack_pair(ids[i], ids[i + 1]));
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_merged = it->second.merged_id;
                best_a = ids[i];
                best_b = ids[i + 1];
            }
        }
        if (best_merged < 0) break;

        size_t w = 0;
        for (size_t i = 0; i < ids.size();) {
            if (i + 1 < ids.size() && ids[i] == best_a && ids[i + 1] == best_b) {
                ids[w++] = best_merged;
                i += 2;
            } else {
                ids[w++] = ids[i++];
            }
        }
        ids.resize(w);
    }

    out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;

    auto encode_plain = [&](const std::string& seg) {
        if (seg.empty()) return;
        const auto pieces = pretokenize_o200k(seg);
        for (const auto& p : pieces) {
            bpe_encode_piece(p, out);
        }
    };

    if (!parse_special || added_tokens_.empty()) {
        encode_plain(text);
        return out;
    }

    // Fast literal splitting on added_tokens (only check candidate positions matching first char, e.g. '<')
    bool first_char[256] = {};
    for (const auto& at : added_tokens_) {
        if (!at.content.empty()) first_char[static_cast<unsigned char>(at.content[0])] = true;
    }

    size_t seg_start = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        if (first_char[static_cast<unsigned char>(text[pos])]) {
            const AddedToken* matched = nullptr;
            for (const auto& at : added_tokens_) {
                if (pos + at.content.size() <= text.size() &&
                    std::memcmp(text.data() + pos, at.content.data(), at.content.size()) == 0) {
                    matched = &at;
                    break;
                }
            }
            if (matched) {
                if (pos > seg_start) {
                    encode_plain(text.substr(seg_start, pos - seg_start));
                }
                out.push_back(matched->id);
                pos += matched->content.size();
                seg_start = pos;
                continue;
            }
        }
        ++pos;
    }
    if (seg_start < text.size()) {
        encode_plain(text.substr(seg_start));
    }
    return out;
}

std::string BpeTokenizer::decode_token(int32_t id, bool skip_special_tokens) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
    if (id_is_special_[static_cast<size_t>(id)]) {
        return skip_special_tokens ? "" : id_to_token_[static_cast<size_t>(id)];
    }
    return gpt2_unicode_to_bytes(id_to_token_[static_cast<size_t>(id)]);
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        out.append(decode_token(id, skip_special_tokens));
    }
    return out;
}

}  // namespace mx
