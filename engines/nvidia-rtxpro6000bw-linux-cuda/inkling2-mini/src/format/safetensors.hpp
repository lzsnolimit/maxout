// Small read-only safetensors reader. The file is mapped; tensor bytes are used as stored (no conversion).
// File layout: 8 bytes little-endian header length N, N bytes of JSON, then the tensor bytes.
#pragma once
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mx {

struct TensorInfo {
    std::string dtype;            // "BF16", "F32", "U8", "F8_E4M3", ...
    std::vector<int64_t> shape;
    uint64_t begin = 0;           // offsets relative to the start of the data section
    uint64_t end = 0;
    uint64_t nbytes() const { return end - begin; }
    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

// Bytes per element of a safetensors dtype name. 0 for an unknown name.
inline int dtype_size(std::string_view dtype) {
    if (dtype == "BF16" || dtype == "F16" || dtype == "I16" || dtype == "U16") return 2;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
    if (dtype == "U8" || dtype == "I8" || dtype == "BOOL" || dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1;
    return 0;
}

// Parses the JSON header text. Throws std::runtime_error on a malformed header or an inconsistent entry.
// data_size: size of the data section (file size - 8 - header length); offsets are checked against it.
std::map<std::string, TensorInfo> parse_safetensors_header(std::string_view json, uint64_t data_size);

class SafetensorsFile {
public:
    explicit SafetensorsFile(const std::string& path);
    ~SafetensorsFile();
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    const TensorInfo& info(const std::string& name) const;
    const uint8_t* data(const TensorInfo& t) const { return data_ + t.begin; }
    const std::string& path() const { return path_; }

private:
    std::string path_;
    int fd_ = -1;
    uint8_t* map_ = nullptr;
    uint64_t size_ = 0;
    const uint8_t* data_ = nullptr;
    std::map<std::string, TensorInfo> tensors_;
};

// Position-dependent 64-bit checksum of a byte range. The device kernel in kernels/ref_kernels.cuh computes the
// same value, so equal checksums show that the device copy has the same bytes as the file.
// Definition: the bytes are read as little-endian 64-bit words (the last word is padded with zero bytes);
// sum over the words of mix(word + (index + 1) * 0x9E3779B97F4A7C15), modulo 2^64.
inline uint64_t checksum_mix(uint64_t w, uint64_t index) {
    uint64_t x = w + (index + 1) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}
uint64_t checksum_bytes(const uint8_t* p, uint64_t nbytes);

}  // namespace mx
