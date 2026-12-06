#include "tokenizer/qwen4_tokenizer.hpp"

#include "core/json_lite.hpp"
#include "tokenizer/unicode_tables.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace qwen4 {

namespace {

bool decode_base64(std::string_view in, std::string& out) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        int8_t d = kDec[c];
        if (d == -2) break;  // '=' padding
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return true;
}

struct Utf8Cp {
    uint32_t cp = 0;
    size_t start = 0;
    size_t end = 0;
};

std::vector<Utf8Cp> decode_utf8(const std::string& s) {
    std::vector<Utf8Cp> out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t start = i;
        uint32_t cp = 0;
        size_t len = 1;
        if (c < 0x80) {
            cp = c;
            len = 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((c & 0x0Fu) << 12) |
                 ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((c & 0x07u) << 18) |
                 ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
            len = 4;
        } else {
            cp = c;
            len = 1;
        }
        i += len;
        out.push_back(Utf8Cp{cp, start, i});
    }
    return out;
}

inline bool is_lm(uint32_t cp) {
    return unicode::is_letter(cp) || unicode::is_lower_group(cp) || unicode::is_upper_group(cp);
}

inline bool is_lmn(uint32_t cp) {
    return is_lm(cp) || unicode::is_number(cp);
}

inline bool is_crlf(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

inline uint32_t ascii_lower(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? (cp + 32) : cp;
}

// Match Qwen4 pat_str starting at cps[pos], returning new position (> pos).
size_t match_qwen4_chunk(const std::vector<Utf8Cp>& cps, size_t pos) {
    const size_t n = cps.size();
    const uint32_t c0 = cps[pos].cp;

    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (c0 == '\'' && pos + 1 < n) {
        uint32_t c1 = ascii_lower(cps[pos + 1].cp);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return pos + 2;
        if (pos + 2 < n) {
            uint32_t c2 = ascii_lower(cps[pos + 2].cp);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                return pos + 3;
            }
        }
    }

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (is_lm(c0)) {
        size_t j = pos + 1;
        while (j < n && is_lm(cps[j].cp)) ++j;
        return j;
    }
    if (!is_crlf(c0) && !unicode::is_letter(c0) && !unicode::is_number(c0) &&
        pos + 1 < n && is_lm(cps[pos + 1].cp)) {
        size_t j = pos + 2;
        while (j < n && is_lm(cps[j].cp)) ++j;
        return j;
    }

    // 3. \p{N} (single digit!)
    if (unicode::is_number(c0)) {
        return pos + 1;
    }

    // 4. " ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    {
        size_t j = pos;
        if (cps[j].cp == ' ' && j + 1 < n && !unicode::is_space(cps[j + 1].cp) && !is_lmn(cps[j + 1].cp)) {
            ++j;
        }
        if (j < n && !unicode::is_space(cps[j].cp) && !is_lmn(cps[j].cp)) {
            ++j;
            while (j < n && !unicode::is_space(cps[j].cp) && !is_lmn(cps[j].cp)) ++j;
            while (j < n && is_crlf(cps[j].cp)) ++j;
            return j;
        }
    }

    // 5. \s*[\r\n]+
    if (unicode::is_space(c0)) {
        size_t j = pos;
        size_t last_crlf = pos;
        bool has_crlf = false;
        while (j < n && unicode::is_space(cps[j].cp)) {
            if (is_crlf(cps[j].cp)) {
                has_crlf = true;
                last_crlf = j + 1;
            } else if (has_crlf) {
                break;
            }
            ++j;
        }
        if (has_crlf) return last_crlf;

        // 6. \s+(?!\S)  (all spaces except the last one if followed by non-space)
        if (j < n && j > pos + 1) {
            return j - 1;
        }
        // 7. \s+
        return j;
    }

    return pos + 1;
}

}  // namespace

bool Qwen4Tokenizer::load(const std::string& model_dir, std::string* err) {
    const std::filesystem::path dir(model_dir);
    const auto tiktoken_path = dir / "tiktoken.model";
    std::ifstream ifs(tiktoken_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "failed to open tiktoken.model in " + model_dir;
        return false;
    }

    id_to_bytes_.clear();
    bytes_to_id_.clear();
    special_to_id_.clear();
    specials_by_len_desc_.clear();

    std::vector<std::pair<int32_t, std::string>> entries;
    entries.reserve(250000);
    int32_t max_rank = -1;
    std::string line;
    std::string raw;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string_view b64(line.data(), sp);
        int32_t rank = std::atoi(line.c_str() + sp + 1);
        if (!decode_base64(b64, raw)) continue;
        entries.emplace_back(rank, raw);
        if (rank > max_rank) max_rank = rank;
    }

    num_base_tokens_ = max_rank + 1;
    constexpr int kNumReservedSpecials = 276;
    const int total_vocab = num_base_tokens_ + kNumReservedSpecials;
    id_to_bytes_.resize(total_vocab);
    bytes_to_id_.reserve(static_cast<size_t>(num_base_tokens_) * 2);

    for (auto& [rank, tok] : entries) {
        if (rank >= 0 && rank < num_base_tokens_) {
            bytes_to_id_.emplace(tok, rank);
            id_to_bytes_[rank] = std::move(tok);
        }
    }

    // Load special tokens from tokenizer_config.json["added_tokens_decoder"].
    std::unordered_map<int32_t, std::string> known_specials;
    {
        std::ifstream tfs(dir / "tokenizer_config.json", std::ios::binary);
        if (tfs) {
            std::ostringstream oss;
            oss << tfs.rdbuf();
            JsonValue tj;
            if (parse_json(oss.str(), tj, nullptr)) {
                if (const auto* atd = tj.get("added_tokens_decoder"); atd && atd->is_object()) {
                    for (const auto& [id_str, info] : atd->obj) {
                        int32_t id = std::atoi(id_str.c_str());
                        if (const auto* c = info.get("content"); c && c->is_string()) {
                            known_specials[id] = c->as_string();
                        }
                    }
                }
            }
        }
    }

    for (int32_t id = num_base_tokens_; id < total_vocab; ++id) {
        auto it = known_specials.find(id);
        std::string name = (it != known_specials.end())
                               ? it->second
                               : ("<|reserved_token_" + std::to_string(id) + "|>");
        id_to_bytes_[id] = name;
        special_to_id_[name] = id;
        specials_by_len_desc_.emplace_back(name, id);
    }
    std::sort(specials_by_len_desc_.begin(), specials_by_len_desc_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    if (auto it = special_to_id_.find("<|endoftext|>"); it != special_to_id_.end()) eos_id_ = it->second;
    if (auto it = special_to_id_.find("<|im_start|>"); it != special_to_id_.end()) im_start_id_ = it->second;
    if (auto it = special_to_id_.find("<|im_end|>"); it != special_to_id_.end()) im_end_id_ = it->second;

    return num_base_tokens_ > 0;
}

void Qwen4Tokenizer::bpe_encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;
    // Fast path: whole chunk is already in vocab
    if (auto it = bytes_to_id_.find(chunk); it != bytes_to_id_.end()) {
        out.push_back(it->second);
        return;
    }
    if (chunk.size() == 1) {
        auto it = bytes_to_id_.find(chunk);
        if (it != bytes_to_id_.end()) out.push_back(it->second);
        return;
    }

    // Standard tiktoken byte-pair merge by minimum rank.
    // Parts are represented as indices into `chunk`: part i spans [parts[i], parts[i+1]).
    std::vector<size_t> parts;
    parts.reserve(chunk.size() + 1);
    for (size_t i = 0; i <= chunk.size(); ++i) parts.push_back(i);

    std::string key;
    auto pair_rank = [&](size_t idx) -> int32_t {
        if (idx + 2 >= parts.size()) return INT32_MAX;
        key.assign(chunk.data() + parts[idx], parts[idx + 2] - parts[idx]);
        auto it = bytes_to_id_.find(key);
        return (it != bytes_to_id_.end()) ? it->second : INT32_MAX;
    };

    std::vector<int32_t> ranks(chunk.size() - 1);
    for (size_t i = 0; i < ranks.size(); ++i) ranks[i] = pair_rank(i);

    while (parts.size() > 2) {
        int32_t min_rank = INT32_MAX;
        size_t min_idx = 0;
        for (size_t i = 0; i < ranks.size(); ++i) {
            if (ranks[i] < min_rank) {
                min_rank = ranks[i];
                min_idx = i;
            }
        }
        if (min_rank == INT32_MAX) break;

        // Merge parts[min_idx] and parts[min_idx + 1] by erasing boundary parts[min_idx + 1].
        parts.erase(parts.begin() + static_cast<ptrdiff_t>(min_idx + 1));
        ranks.erase(ranks.begin() + static_cast<ptrdiff_t>(min_idx));
        if (min_idx > 0) ranks[min_idx - 1] = pair_rank(min_idx - 1);
        if (min_idx < ranks.size()) ranks[min_idx] = pair_rank(min_idx);
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        key.assign(chunk.data() + parts[i], parts[i + 1] - parts[i]);
        auto it = bytes_to_id_.find(key);
        if (it != bytes_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

void Qwen4Tokenizer::encode_ordinary(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    auto cps = decode_utf8(text);
    size_t pos = 0;
    std::string chunk;
    while (pos < cps.size()) {
        size_t next = match_qwen4_chunk(cps, pos);
        size_t b0 = cps[pos].start;
        size_t b1 = cps[next - 1].end;
        chunk.assign(text.data() + b0, b1 - b0);
        bpe_encode_chunk(chunk, out);
        pos = next;
    }
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;
    if (!allow_special) {
        encode_ordinary(text, out);
        return out;
    }
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto& [tok, id] : specials_by_len_desc_) {
            size_t f = text.find(tok, pos);
            if (f != std::string::npos && (f < best_pos || (f == best_pos && tok.size() > best_len))) {
                best_pos = f;
                best_len = tok.size();
                best_id = id;
                if (best_pos == pos) break;
            }
        }
        if (best_pos == std::string::npos) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_ordinary(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string Qwen4Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) return {};
    return id_to_bytes_[id];
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) continue;
        if (skip_special && is_special(id)) continue;
        out += id_to_bytes_[id];
    }
    return out;
}

std::vector<int32_t> Qwen4Tokenizer::encode_chat_prompt(const std::string& system_prompt,
                                                        const std::string& user_prompt,
                                                        bool enable_thinking) const {
    std::vector<int32_t> ids;
    auto push_seg = [&](const std::string& s, bool allow_sp) {
        auto v = encode(s, allow_sp);
        ids.insert(ids.end(), v.begin(), v.end());
    };
    if (!system_prompt.empty()) {
        push_seg("<|im_start|>system\n", true);
        push_seg(system_prompt, false);
        push_seg("<|im_end|>\n", true);
    }
    push_seg("<|im_start|>user\n", true);
    push_seg(user_prompt, false);
    push_seg("<|im_end|>\n", true);
    push_seg("<|im_start|>assistant\n", true);
    if (!enable_thinking) {
        push_seg("<think>\n\n</think>\n\n", true);
    }
    return ids;
}

}  // namespace qwen4
