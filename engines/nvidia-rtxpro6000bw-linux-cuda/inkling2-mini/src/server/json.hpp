// Small JSON value with insertion-ordered objects, a strict parser and a writer that gives the same text as
// Python json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=...). The chat template needs the
// Python text (the template of the checkpoint is rendered by Python with these options), and the HTTP layer
// needs a parser for the request bodies. Header only.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mx {

class Json {
public:
    enum class Type { Null, Bool, Int, Float, String, Array, Object };
    using Member = std::pair<std::string, Json>;

    Json() = default;
    static Json boolean(bool b) { Json j; j.t_ = Type::Bool; j.b_ = b; return j; }
    static Json integer(int64_t v) { Json j; j.t_ = Type::Int; j.num_ = std::to_string(v); j.d_ = static_cast<double>(v); return j; }
    static Json number(double v) { Json j; j.t_ = Type::Float; j.d_ = v; return j; }
    static Json string(std::string s) { Json j; j.t_ = Type::String; j.s_ = std::move(s); return j; }
    static Json array() { Json j; j.t_ = Type::Array; return j; }
    static Json object() { Json j; j.t_ = Type::Object; return j; }

    Type type() const { return t_; }
    bool is_null() const { return t_ == Type::Null; }
    bool is_bool() const { return t_ == Type::Bool; }
    bool is_number() const { return t_ == Type::Int || t_ == Type::Float; }
    bool is_int() const { return t_ == Type::Int; }
    bool is_string() const { return t_ == Type::String; }
    bool is_array() const { return t_ == Type::Array; }
    bool is_object() const { return t_ == Type::Object; }

    bool as_bool(bool def = false) const { return t_ == Type::Bool ? b_ : def; }
    double as_double(double def = 0.0) const { return is_number() ? d_ : def; }
    int64_t as_int(int64_t def = 0) const {
        if (t_ == Type::Int) return std::strtoll(num_.c_str(), nullptr, 10);
        if (t_ == Type::Float && std::isfinite(d_)) return static_cast<int64_t>(d_);
        return def;
    }
    const std::string& str() const { return s_; }
    const std::vector<Json>& items() const { return arr_; }
    std::vector<Json>& items() { return arr_; }
    const std::vector<Member>& members() const { return obj_; }
    size_t size() const { return t_ == Type::Array ? arr_.size() : (t_ == Type::Object ? obj_.size() : 0); }

    // Jinja truth value: false for null, false, 0, "", [] and {}.
    bool truthy() const {
        switch (t_) {
            case Type::Null: return false;
            case Type::Bool: return b_;
            case Type::Int:
            case Type::Float: return d_ != 0.0;
            case Type::String: return !s_.empty();
            case Type::Array: return !arr_.empty();
            case Type::Object: return !obj_.empty();
        }
        return false;
    }

    const Json* get(std::string_view key) const {
        if (t_ != Type::Object) return nullptr;
        for (const auto& m : obj_)
            if (m.first == key) return &m.second;
        return nullptr;
    }
    // Set a member; an existing key keeps its place (as a Python dict does).
    Json& set(std::string key, Json v) {
        for (auto& m : obj_)
            if (m.first == key) { m.second = std::move(v); return m.second; }
        obj_.emplace_back(std::move(key), std::move(v));
        return obj_.back().second;
    }
    void push(Json v) { arr_.push_back(std::move(v)); }

    // Parse. Throws std::runtime_error with the byte offset on bad input.
    static Json parse(std::string_view text) {
        Parser p{text, 0, 0};
        p.ws();
        Json v = p.value();
        p.ws();
        if (p.i != text.size()) p.fail("text after the value");
        return v;
    }

    // Python json.dumps(..., ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys).
    std::string dump(bool sort_keys = false) const {
        std::string out;
        write(out, sort_keys);
        return out;
    }

    static void write_string(std::string& out, std::string_view s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
    }

    // Python repr() of a finite float: the shortest text that reads back to the same double; fixed notation
    // for decimal exponents -4..15, else d.ddde+XX.
    static std::string python_float(double v) {
        if (std::isnan(v)) return "NaN";
        if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
        char buf[40];
        int prec = 1;
        for (; prec <= 17; ++prec) {
            std::snprintf(buf, sizeof(buf), "%.*e", prec - 1, v);
            if (std::strtod(buf, nullptr) == v) break;
        }
        // buf = [-]d.ddde[+-]XX ; split digits and exponent.
        std::string s(buf);
        const size_t e = s.find('e');
        const int exp10 = std::atoi(s.c_str() + e + 1);
        std::string mant = s.substr(0, e);
        const bool neg = mant[0] == '-';
        if (neg) mant.erase(0, 1);
        std::string digits;
        for (char c : mant)
            if (c != '.') digits.push_back(c);
        while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
        std::string r = neg ? "-" : "";
        if (exp10 >= -4 && exp10 < 16) {
            if (exp10 < 0) {
                r += "0." + std::string(static_cast<size_t>(-exp10 - 1), '0') + digits;
            } else if (static_cast<int>(digits.size()) <= exp10 + 1) {
                r += digits + std::string(static_cast<size_t>(exp10 + 1 - static_cast<int>(digits.size())), '0') + ".0";
            } else {
                r += digits.substr(0, static_cast<size_t>(exp10 + 1)) + "." + digits.substr(static_cast<size_t>(exp10 + 1));
            }
        } else {
            r += digits.substr(0, 1);
            if (digits.size() > 1) r += "." + digits.substr(1);
            char eb[16];
            std::snprintf(eb, sizeof(eb), "e%c%02d", exp10 < 0 ? '-' : '+', exp10 < 0 ? -exp10 : exp10);
            r += eb;
        }
        return r;
    }

private:
    Type t_ = Type::Null;
    bool b_ = false;
    double d_ = 0.0;
    std::string num_;  // integer text (arbitrary length, as Python keeps it)
    std::string s_;
    std::vector<Json> arr_;
    std::vector<Member> obj_;

    void write(std::string& out, bool sort_keys) const {
        switch (t_) {
            case Type::Null: out += "null"; break;
            case Type::Bool: out += b_ ? "true" : "false"; break;
            case Type::Int: out += num_; break;
            case Type::Float: out += python_float(d_); break;
            case Type::String: write_string(out, s_); break;
            case Type::Array:
                out.push_back('[');
                for (size_t i = 0; i < arr_.size(); ++i) {
                    if (i) out.push_back(',');
                    arr_[i].write(out, sort_keys);
                }
                out.push_back(']');
                break;
            case Type::Object: {
                std::vector<const Member*> ms;
                for (const auto& m : obj_) ms.push_back(&m);
                if (sort_keys) {
                    // Python sorts str keys by code point; for valid UTF-8 the byte order is the same.
                    std::sort(ms.begin(), ms.end(), [](const Member* a, const Member* b) { return a->first < b->first; });
                }
                out.push_back('{');
                for (size_t i = 0; i < ms.size(); ++i) {
                    if (i) out.push_back(',');
                    write_string(out, ms[i]->first);
                    out.push_back(':');
                    ms[i]->second.write(out, sort_keys);
                }
                out.push_back('}');
                break;
            }
        }
    }

    struct Parser {
        std::string_view s;
        size_t i;
        int depth;
        [[noreturn]] void fail(const char* what) const {
            throw std::runtime_error(std::string("JSON: ") + what + " at offset " + std::to_string(i));
        }
        void ws() {
            while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
        }
        bool lit(const char* w) {
            const size_t n = std::strlen(w);
            if (s.substr(i, n) == w) { i += n; return true; }
            return false;
        }
        static void utf8(std::string& o, uint32_t cp) {
            if (cp < 0x80) o.push_back(static_cast<char>(cp));
            else if (cp < 0x800) { o.push_back(static_cast<char>(0xC0 | (cp >> 6))); o.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
            else if (cp < 0x10000) { o.push_back(static_cast<char>(0xE0 | (cp >> 12))); o.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); o.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
            else { o.push_back(static_cast<char>(0xF0 | (cp >> 18))); o.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F))); o.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); o.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
        }
        uint32_t hex4() {
            if (i + 4 > s.size()) fail("short \\u escape");
            uint32_t v = 0;
            for (int k = 0; k < 4; ++k) {
                const char c = s[i++];
                v <<= 4;
                if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
                else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
                else fail("bad \\u escape");
            }
            return v;
        }
        std::string str() {
            if (i >= s.size() || s[i] != '"') fail("expected a string");
            ++i;
            std::string o;
            for (;;) {
                if (i >= s.size()) fail("open string");
                const char c = s[i++];
                if (c == '"') return o;
                if (static_cast<unsigned char>(c) < 0x20) fail("control character in a string");
                if (c != '\\') { o.push_back(c); continue; }
                if (i >= s.size()) fail("open escape");
                const char e = s[i++];
                switch (e) {
                    case '"': o.push_back('"'); break;
                    case '\\': o.push_back('\\'); break;
                    case '/': o.push_back('/'); break;
                    case 'b': o.push_back('\b'); break;
                    case 'f': o.push_back('\f'); break;
                    case 'n': o.push_back('\n'); break;
                    case 'r': o.push_back('\r'); break;
                    case 't': o.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                            const size_t save = i;
                            i += 2;
                            const uint32_t lo = hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            else { i = save; cp = 0xFFFD; }
                        } else if (cp >= 0xD800 && cp <= 0xDFFF) {
                            cp = 0xFFFD;  // lone surrogate: not valid UTF-8
                        }
                        utf8(o, cp);
                        break;
                    }
                    default: fail("bad escape");
                }
            }
        }
        Json value() {
            if (++depth > 256) fail("nesting too deep");
            ws();
            if (i >= s.size()) fail("expected a value");
            Json v;
            const char c = s[i];
            if (c == '{') {
                ++i;
                v.t_ = Type::Object;
                ws();
                if (i < s.size() && s[i] == '}') { ++i; --depth; return v; }
                for (;;) {
                    ws();
                    std::string k = str();
                    ws();
                    if (i >= s.size() || s[i] != ':') fail("expected ':'");
                    ++i;
                    Json m = value();
                    v.set(std::move(k), std::move(m));
                    ws();
                    if (i < s.size() && s[i] == ',') { ++i; continue; }
                    if (i < s.size() && s[i] == '}') { ++i; break; }
                    fail("expected ',' or '}'");
                }
            } else if (c == '[') {
                ++i;
                v.t_ = Type::Array;
                ws();
                if (i < s.size() && s[i] == ']') { ++i; --depth; return v; }
                for (;;) {
                    v.arr_.push_back(value());
                    ws();
                    if (i < s.size() && s[i] == ',') { ++i; continue; }
                    if (i < s.size() && s[i] == ']') { ++i; break; }
                    fail("expected ',' or ']'");
                }
            } else if (c == '"') {
                v.t_ = Type::String;
                v.s_ = str();
            } else if (lit("true")) {
                v.t_ = Type::Bool; v.b_ = true;
            } else if (lit("false")) {
                v.t_ = Type::Bool; v.b_ = false;
            } else if (lit("null")) {
                v.t_ = Type::Null;
            } else {
                const size_t st = i;
                if (i < s.size() && s[i] == '-') ++i;
                if (i >= s.size() || s[i] < '0' || s[i] > '9') fail("bad value");
                if (s[i] == '0') ++i;
                else while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
                bool is_float = false;
                if (i < s.size() && s[i] == '.') {
                    is_float = true;
                    ++i;
                    if (i >= s.size() || s[i] < '0' || s[i] > '9') fail("bad number");
                    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
                }
                if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
                    is_float = true;
                    ++i;
                    if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
                    if (i >= s.size() || s[i] < '0' || s[i] > '9') fail("bad number");
                    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
                }
                const std::string text(s.substr(st, i - st));
                v.d_ = std::strtod(text.c_str(), nullptr);
                if (is_float) {
                    v.t_ = Type::Float;
                } else {
                    v.t_ = Type::Int;
                    v.num_ = (text == "-0") ? "0" : text;
                }
            }
            --depth;
            return v;
        }
    };
};

}  // namespace mx
