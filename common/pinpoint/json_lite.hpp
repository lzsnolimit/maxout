#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace pinpoint {

struct JsonValue {
    enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };
    Type type = Type::kNull;
    bool bval = false;
    double nval = 0.0;
    int64_t ival = 0;
    bool is_int = false;
    std::string sval;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    bool is_null() const { return type == Type::kNull; }
    bool is_bool() const { return type == Type::kBool; }
    bool is_number() const { return type == Type::kNumber; }
    bool is_string() const { return type == Type::kString; }
    bool is_array() const { return type == Type::kArray; }
    bool is_object() const { return type == Type::kObject; }

    bool has(const std::string& k) const {
        return type == Type::kObject && obj.find(k) != obj.end();
    }
    const JsonValue* get(const std::string& k) const {
        if (type != Type::kObject) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
    int64_t as_int(int64_t def = 0) const {
        if (type != Type::kNumber) return def;
        return is_int ? ival : static_cast<int64_t>(nval);
    }
    double as_double(double def = 0.0) const {
        return (type == Type::kNumber) ? nval : def;
    }
    bool as_bool(bool def = false) const {
        return (type == Type::kBool) ? bval : def;
    }
    const std::string& as_string() const { return sval; }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : s_(src), pos_(0) {}

    bool parse(JsonValue& out, std::string* err = nullptr) {
        skip_ws();
        if (!parse_value(out, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            if (err) *err = "trailing characters after JSON value";
            return false;
        }
        return true;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(JsonValue& out, std::string* err) {
        skip_ws();
        if (pos_ >= s_.size()) {
            if (err) *err = "unexpected end of JSON";
            return false;
        }
        char c = s_[pos_];
        if (c == '{') return parse_object(out, err);
        if (c == '[') return parse_array(out, err);
        if (c == '"') {
            out = JsonValue{};
            out.type = JsonValue::Type::kString;
            return parse_string(out.sval, err);
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out = JsonValue{};
            out.type = JsonValue::Type::kBool;
            out.bval = true;
            return true;
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out = JsonValue{};
            out.type = JsonValue::Type::kBool;
            out.bval = false;
            return true;
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out = JsonValue{};
            out.type = JsonValue::Type::kNull;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, err);
        }
        if (err) *err = std::string("unexpected char in JSON: ") + c;
        return false;
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp <= 0x7F) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            dst.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            dst.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            dst.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            dst.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out, std::string* err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            if (err) *err = "expected '\"'";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    if (err) *err = "unterminated escape";
                    return false;
                }
                char e = s_[pos_++];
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
                        if (!parse_hex4(cp)) {
                            if (err) *err = "invalid \\u escape";
                            return false;
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low)) {
                                if (err) *err = "invalid surrogate pair";
                                return false;
                            }
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        if (err) *err = "unknown escape sequence";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        if (err) *err = "unterminated string";
        return false;
    }

    bool parse_number(JsonValue& out, std::string* err) {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        bool is_float = false;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        std::string tmp(s_.substr(start, pos_ - start));
        out = JsonValue{};
        out.type = JsonValue::Type::kNumber;
        if (!is_float) {
            char* endp = nullptr;
            long long v = std::strtoll(tmp.c_str(), &endp, 10);
            if (endp == tmp.c_str() + tmp.size()) {
                out.is_int = true;
                out.ival = static_cast<int64_t>(v);
                out.nval = static_cast<double>(v);
                return true;
            }
        }
        char* endp = nullptr;
        out.nval = std::strtod(tmp.c_str(), &endp);
        if (endp != tmp.c_str() + tmp.size()) {
            if (err) *err = "invalid number: " + tmp;
            return false;
        }
        return true;
    }

    bool parse_array(JsonValue& out, std::string* err) {
        ++pos_;  // '['
        out = JsonValue{};
        out.type = JsonValue::Type::kArray;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            JsonValue elem;
            if (!parse_value(elem, err)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) break;
            if (s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (err) *err = "expected ',' or ']' in array";
            return false;
        }
        if (err) *err = "unterminated array";
        return false;
    }

    bool parse_object(JsonValue& out, std::string* err) {
        ++pos_;  // '{'
        out = JsonValue{};
        out.type = JsonValue::Type::kObject;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                if (err) *err = "expected ':' in object";
                return false;
            }
            ++pos_;
            JsonValue val;
            if (!parse_value(val, err)) return false;
            out.obj.emplace(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) break;
            if (s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (err) *err = "expected ',' or '}' in object";
            return false;
        }
        if (err) *err = "unterminated object";
        return false;
    }

    std::string_view s_;
    size_t pos_;
};

inline bool parse_json(std::string_view src, JsonValue& out, std::string* err = nullptr) {
    JsonParser p(src);
    return p.parse(out, err);
}

}  // namespace pinpoint
