#include "format/safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>

namespace mx {
namespace {

// Minimal JSON reader for the safetensors header: objects, arrays, strings, numbers, true/false/null.
struct Json {
    std::string_view s;
    size_t i = 0;

    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error(std::string("safetensors header: ") + what + " at byte " + std::to_string(i));
    }
    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i;
    }
    char peek() {
        ws();
        if (i >= s.size()) fail("unexpected end");
        return s[i];
    }
    void expect(char c) {
        if (peek() != c) fail("unexpected character");
        ++i;
    }
    std::string str() {
        expect('"');
        std::string out;
        while (true) {
            if (i >= s.size()) fail("open string");
            char c = s[i++];
            if (c == '"') break;
            if (c == '\\') {
                if (i >= s.size()) fail("open escape");
                char e = s[i++];
                switch (e) {
                    case 'n': out.push_back('\n'); break;
                    case 't': out.push_back('\t'); break;
                    case 'r': out.push_back('\r'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'u':
                        // Tensor names are ASCII. Keep the escape text; it is not interpreted.
                        if (i + 4 > s.size()) fail("short unicode escape");
                        out.append("\\u").append(s.substr(i, 4));
                        i += 4;
                        break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }
    uint64_t uint() {
        ws();
        if (i >= s.size() || s[i] < '0' || s[i] > '9') fail("number expected");
        uint64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            const uint64_t d = static_cast<uint64_t>(s[i] - '0');
            if (v > (UINT64_MAX - d) / 10) fail("number too large");
            v = v * 10 + d;
            ++i;
        }
        return v;
    }
    // Skips any value (used for __metadata__ and unknown keys).
    void skip() {
        char c = peek();
        if (c == '"') {
            (void)str();
        } else if (c == '{') {
            ++i;
            if (peek() == '}') { ++i; return; }
            while (true) {
                (void)str();
                expect(':');
                skip();
                if (peek() == ',') { ++i; continue; }
                expect('}');
                break;
            }
        } else if (c == '[') {
            ++i;
            if (peek() == ']') { ++i; return; }
            while (true) {
                skip();
                if (peek() == ',') { ++i; continue; }
                expect(']');
                break;
            }
        } else {
            size_t start = i;
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n') ++i;
            if (i == start) fail("value expected");
        }
    }
};

}  // namespace

std::map<std::string, TensorInfo> parse_safetensors_header(std::string_view json, uint64_t data_size) {
    std::map<std::string, TensorInfo> out;
    Json j{json};
    j.expect('{');
    if (j.peek() == '}') return out;
    while (true) {
        std::string name = j.str();
        j.expect(':');
        if (name == "__metadata__") {
            j.skip();
        } else {
            TensorInfo t;
            bool has_dtype = false, has_shape = false, has_off = false;
            j.expect('{');
            while (true) {
                std::string key = j.str();
                j.expect(':');
                if (key == "dtype") {
                    t.dtype = j.str();
                    has_dtype = true;
                } else if (key == "shape") {
                    j.expect('[');
                    if (j.peek() != ']') {
                        while (true) {
                            t.shape.push_back(static_cast<int64_t>(j.uint()));
                            if (j.peek() == ',') { ++j.i; continue; }
                            break;
                        }
                    }
                    j.expect(']');
                    has_shape = true;
                } else if (key == "data_offsets") {
                    j.expect('[');
                    t.begin = j.uint();
                    j.expect(',');
                    t.end = j.uint();
                    j.expect(']');
                    has_off = true;
                } else {
                    j.skip();
                }
                if (j.peek() == ',') { ++j.i; continue; }
                j.expect('}');
                break;
            }
            if (!has_dtype || !has_shape || !has_off) throw std::runtime_error("safetensors header: incomplete entry " + name);
            if (t.end < t.begin || t.end > data_size) throw std::runtime_error("safetensors header: offsets out of range for " + name);
            const int es = dtype_size(t.dtype);
            if (es == 0) throw std::runtime_error("safetensors header: unknown dtype " + t.dtype + " for " + name);
            if (static_cast<uint64_t>(t.numel()) * static_cast<uint64_t>(es) != t.nbytes())
                throw std::runtime_error("safetensors header: shape and byte count differ for " + name);
            if (!out.emplace(std::move(name), std::move(t)).second) throw std::runtime_error("safetensors header: duplicate tensor name");
        }
        if (j.peek() == ',') { ++j.i; continue; }
        j.expect('}');
        break;
    }
    return out;
}

SafetensorsFile::SafetensorsFile(const std::string& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
        ::close(fd_);
        throw std::runtime_error("cannot stat or file too small: " + path);
    }
    size_ = static_cast<uint64_t>(st.st_size);
    void* m = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) {
        ::close(fd_);
        throw std::runtime_error("cannot map " + path);
    }
    map_ = static_cast<uint8_t*>(m);
    uint64_t n = 0;
    memcpy(&n, map_, 8);
    if (n > size_ - 8) {
        ::munmap(map_, size_);
        ::close(fd_);
        throw std::runtime_error("header length out of range: " + path);
    }
    data_ = map_ + 8 + n;
    try {
        tensors_ = parse_safetensors_header(std::string_view(reinterpret_cast<const char*>(map_ + 8), n), size_ - 8 - n);
    } catch (...) {
        ::munmap(map_, size_);
        ::close(fd_);
        throw;
    }
}

SafetensorsFile::~SafetensorsFile() {
    if (map_) ::munmap(map_, size_);
    if (fd_ >= 0) ::close(fd_);
}

const TensorInfo& SafetensorsFile::info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("tensor not found: " + name);
    return it->second;
}

uint64_t checksum_bytes(const uint8_t* p, uint64_t nbytes) {
    uint64_t sum = 0;
    const uint64_t words = nbytes / 8;
    for (uint64_t i = 0; i < words; ++i) {
        uint64_t w;
        memcpy(&w, p + i * 8, 8);
        sum += checksum_mix(w, i);
    }
    if (nbytes % 8) {
        uint64_t w = 0;
        memcpy(&w, p + words * 8, nbytes % 8);
        sum += checksum_mix(w, words);
    }
    return sum;
}

}  // namespace mx
