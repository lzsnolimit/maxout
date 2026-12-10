// Writer for an uncompressed .npz file (a ZIP archive with stored .npy members). numpy.load reads it.
// Limits: each array and the whole file are below 4 GiB (no ZIP64).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx {

inline uint32_t crc32_update(uint32_t crc, const uint8_t* p, size_t n) {
    static uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        ready = true;
    }
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
    return ~crc;
}

// Builds the .npy (format 1.0) header for a little-endian array. descr: "<f4", "<i4", "|u1".
inline std::vector<uint8_t> npy_header(const std::string& descr, const std::vector<int64_t>& shape) {
    std::string dict = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) {
        dict += std::to_string(shape[i]);
        if (shape.size() == 1 || i + 1 < shape.size()) dict += ",";
        if (i + 1 < shape.size()) dict += " ";
    }
    dict += "), }";
    size_t total = 10 + dict.size() + 1;
    size_t pad = (64 - total % 64) % 64;
    dict.append(pad, ' ');
    dict.push_back('\n');
    std::vector<uint8_t> h = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    h.push_back(static_cast<uint8_t>(dict.size() & 0xff));
    h.push_back(static_cast<uint8_t>((dict.size() >> 8) & 0xff));
    h.insert(h.end(), dict.begin(), dict.end());
    return h;
}

class NpzWriter {
public:
    explicit NpzWriter(const std::string& path) : f_(std::fopen(path.c_str(), "wb")) {
        if (!f_) throw std::runtime_error("cannot write " + path);
    }
    ~NpzWriter() {
        if (f_) close();
    }
    NpzWriter(const NpzWriter&) = delete;
    NpzWriter& operator=(const NpzWriter&) = delete;

    void add(const std::string& name, const std::string& descr, const std::vector<int64_t>& shape, const void* data,
             size_t nbytes) {
        std::vector<uint8_t> head = npy_header(descr, shape);
        const uint64_t size64 = head.size() + nbytes;
        if (size64 >= 0xffffffffull || offset_ + size64 >= 0xffffffffull) throw std::runtime_error("npz member too large: " + name);
        uint32_t crc = crc32_update(0, head.data(), head.size());
        crc = crc32_update(crc, static_cast<const uint8_t*>(data), nbytes);
        Entry e{name + ".npy", crc, static_cast<uint32_t>(size64), static_cast<uint32_t>(offset_)};
        std::vector<uint8_t> lh;
        put32(lh, 0x04034b50u);
        put16(lh, 20); put16(lh, 0); put16(lh, 0); put16(lh, 0); put16(lh, 0x21);
        put32(lh, e.crc); put32(lh, e.size); put32(lh, e.size);
        put16(lh, static_cast<uint16_t>(e.name.size())); put16(lh, 0);
        lh.insert(lh.end(), e.name.begin(), e.name.end());
        write(lh.data(), lh.size());
        write(head.data(), head.size());
        write(data, nbytes);
        entries_.push_back(e);
    }
    void add_f32(const std::string& name, const std::vector<int64_t>& shape, const float* d, size_t n) { add(name, "<f4", shape, d, n * 4); }
    void add_i32(const std::string& name, const std::vector<int64_t>& shape, const int32_t* d, size_t n) { add(name, "<i4", shape, d, n * 4); }
    void add_text(const std::string& name, const std::string& text) {
        add(name, "|u1", {static_cast<int64_t>(text.size())}, text.data(), text.size());
    }

    void close() {
        const uint64_t cd_start = offset_;
        for (const Entry& e : entries_) {
            std::vector<uint8_t> ch;
            put32(ch, 0x02014b50u);
            put16(ch, 20); put16(ch, 20); put16(ch, 0); put16(ch, 0); put16(ch, 0); put16(ch, 0x21);
            put32(ch, e.crc); put32(ch, e.size); put32(ch, e.size);
            put16(ch, static_cast<uint16_t>(e.name.size())); put16(ch, 0); put16(ch, 0); put16(ch, 0); put16(ch, 0);
            put32(ch, 0); put32(ch, e.offset);
            ch.insert(ch.end(), e.name.begin(), e.name.end());
            write(ch.data(), ch.size());
        }
        const uint64_t cd_size = offset_ - cd_start;
        std::vector<uint8_t> eo;
        put32(eo, 0x06054b50u);
        put16(eo, 0); put16(eo, 0);
        put16(eo, static_cast<uint16_t>(entries_.size())); put16(eo, static_cast<uint16_t>(entries_.size()));
        put32(eo, static_cast<uint32_t>(cd_size)); put32(eo, static_cast<uint32_t>(cd_start));
        put16(eo, 0);
        write(eo.data(), eo.size());
        std::fclose(f_);
        f_ = nullptr;
    }

private:
    struct Entry {
        std::string name;
        uint32_t crc, size, offset;
    };
    static void put16(std::vector<uint8_t>& v, uint16_t x) {
        v.push_back(static_cast<uint8_t>(x & 0xff));
        v.push_back(static_cast<uint8_t>(x >> 8));
    }
    static void put32(std::vector<uint8_t>& v, uint32_t x) {
        for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xff));
    }
    void write(const void* p, size_t n) {
        if (n && std::fwrite(p, 1, n, f_) != n) throw std::runtime_error("npz write failed");
        offset_ += n;
    }
    FILE* f_;
    uint64_t offset_ = 0;
    std::vector<Entry> entries_;
};

}  // namespace mx
