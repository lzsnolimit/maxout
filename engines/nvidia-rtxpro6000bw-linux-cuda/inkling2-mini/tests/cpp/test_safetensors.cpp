// Host tests of the safetensors reader and of the loader checksum (src/format/safetensors.*).
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "format/safetensors.hpp"
#include "mini_test.hpp"

using namespace mx;

static void write_file(const std::string& path, const std::string& header, const std::vector<uint8_t>& data) {
    std::ofstream f(path, std::ios::binary);
    const uint64_t n = header.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    // dtype sizes.
    CHECK(dtype_size("BF16") == 2 && dtype_size("F32") == 4 && dtype_size("U8") == 1 && dtype_size("F8_E4M3") == 1 && dtype_size("I64") == 8);
    CHECK(dtype_size("X9") == 0);

    // A good header: metadata, three tensors, an unknown key, a scalar (empty shape).
    const std::string good =
        "{\"__metadata__\": {\"format\": \"pt\", \"n\": [1, {\"a\": null}]}, "
        "\"b.weight\": {\"dtype\": \"BF16\", \"shape\": [2, 3], \"data_offsets\": [0, 12]}, "
        "\"a\\\"q\": {\"dtype\": \"U8\", \"shape\": [5], \"data_offsets\": [12, 17], \"extra\": true}, "
        "\"s\": {\"data_offsets\": [17, 21], \"shape\": [], \"dtype\": \"F32\"}}   ";
    auto m = parse_safetensors_header(good, 21);
    CHECK(m.size() == 3u);
    CHECK(m.at("b.weight").dtype == "BF16" && m.at("b.weight").shape == std::vector<int64_t>({2, 3}));
    CHECK(m.at("b.weight").begin == 0 && m.at("b.weight").end == 12 && m.at("b.weight").nbytes() == 12 && m.at("b.weight").numel() == 6);
    CHECK(m.count("a\"q") == 1 && m.at("a\"q").nbytes() == 5);
    CHECK(m.at("s").shape.empty() && m.at("s").numel() == 1);
    CHECK(parse_safetensors_header("{}", 0).empty());
    CHECK(parse_safetensors_header("{\"__metadata__\": {}}", 0).empty());

    // Bad headers.
    CHECK_THROWS(parse_safetensors_header("", 0));
    CHECK_THROWS(parse_safetensors_header("[]", 0));
    CHECK_THROWS(parse_safetensors_header("{\"a\": {\"dtype\": \"U8\", \"shape\": [5], \"data_offsets\": [0, 5]}", 5));            // open object
    CHECK_THROWS(parse_safetensors_header("{\"a\": {\"dtype\": \"U8\", \"shape\": [5], \"data_offsets\": [0, 5]}}", 4));           // past the end
    CHECK_THROWS(parse_safetensors_header("{\"a\": {\"dtype\": \"U8\", \"shape\": [5], \"data_offsets\": [3, 2]}}", 9));           // end < begin
    CHECK_THROWS(parse_safetensors_header("{\"a\": {\"dtype\": \"BF16\", \"shape\": [5], \"data_offsets\": [0, 5]}}", 9));         // bytes != shape
    CHECK_THROWS(parse_safetensors_header("{\"a\": {\"dtype\": \"Q7\", \"shape\": [5], \"data_offsets\": [0, 5]}}", 9));           // dtype
    CHECK_THROWS(parse_safetensors_header("{\"a\": {\"dtype\": \"U8\", \"shape\": [5]}}", 9));                                       // no offsets
    CHECK_THROWS(parse_safetensors_header("{\"a\": {\"dtype\": \"U8\", \"shape\": [-5], \"data_offsets\": [0, 5]}}", 9));          // negative
    CHECK_THROWS(parse_safetensors_header("{\"a\": {\"dtype\": \"U8\", \"shape\": [5], \"data_offsets\": [0, 5]}, "
                                          "\"a\": {\"dtype\": \"U8\", \"shape\": [5], \"data_offsets\": [0, 5]}}", 9));             // duplicate
    CHECK_THROWS(parse_safetensors_header("{\"a\": {\"dtype\": \"U8\", \"shape\": [99999999999999999999999], \"data_offsets\": [0, 5]}}", 9));
    CHECK_THROWS(parse_safetensors_header("{\"a\": {\"dtype\": \"U8, \"shape\": [5]}}", 9));                                         // broken string
    CHECK_THROWS(parse_safetensors_header("{\"a\" {\"dtype\": \"U8\"}}", 9));                                                        // no colon

    // A file: the mapped bytes are the stored bytes.
    std::vector<uint8_t> data(21);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i * 37 + 11);
    const std::string path = dir + "/test_safetensors_good.safetensors";
    write_file(path, good, data);
    {
        SafetensorsFile f(path);
        CHECK(f.tensors().size() == 3u && f.has("s") && !f.has("zz") && f.path() == path);
        CHECK(memcmp(f.data(f.info("b.weight")), data.data(), 12) == 0);
        CHECK(memcmp(f.data(f.info("a\"q")), data.data() + 12, 5) == 0);
        CHECK(memcmp(f.data(f.info("s")), data.data() + 17, 4) == 0);
        CHECK_THROWS(f.info("zz"));
    }
    CHECK_THROWS(SafetensorsFile(dir + "/no_such_file.safetensors"));
    {
        std::ofstream f(dir + "/test_safetensors_short.safetensors", std::ios::binary);
        f.write("abc", 3);
    }
    CHECK_THROWS(SafetensorsFile(dir + "/test_safetensors_short.safetensors"));
    {
        std::ofstream f(dir + "/test_safetensors_badlen.safetensors", std::ios::binary);
        const uint64_t n = 1000;
        f.write(reinterpret_cast<const char*>(&n), 8);
        f.write("{}", 2);
    }
    CHECK_THROWS(SafetensorsFile(dir + "/test_safetensors_badlen.safetensors"));
    write_file(dir + "/test_safetensors_badjson.safetensors", "{\"a\": ", {});
    CHECK_THROWS(SafetensorsFile(dir + "/test_safetensors_badjson.safetensors"));

    // Checksum: definition, tail bytes, sensitivity to a changed byte and to a changed order.
    std::vector<uint8_t> buf(64);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(i * 13 + 5);
    CHECK(checksum_bytes(buf.data(), 0) == 0);
    for (uint64_t n = 1; n <= 33; ++n) {
        uint64_t want = 0;
        for (uint64_t w = 0; w * 8 < n; ++w) {
            uint64_t word = 0;
            const uint64_t take = (n - w * 8 < 8) ? n - w * 8 : 8;
            memcpy(&word, buf.data() + w * 8, take);
            want += checksum_mix(word, w);
        }
        CHECK(checksum_bytes(buf.data(), n) == want);
    }
    const uint64_t base = checksum_bytes(buf.data(), 64);
    for (size_t i = 0; i < 64; ++i) {
        buf[i] ^= 1;
        CHECK(checksum_bytes(buf.data(), 64) != base);
        buf[i] ^= 1;
    }
    std::vector<uint8_t> swapped = buf;
    for (int i = 0; i < 8; ++i) std::swap(swapped[static_cast<size_t>(i)], swapped[static_cast<size_t>(8 + i)]);
    CHECK(checksum_bytes(swapped.data(), 64) != base);
    CHECK(checksum_mix(0, 0) != checksum_mix(0, 1));
    return test_result("test_safetensors");
}
