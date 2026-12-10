// Host tests of the token file reader, the top-k helper and the .npz writer (src/io/*).
#include <cmath>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "io/npz_writer.hpp"
#include "io/token_file.hpp"
#include "io/topk.hpp"
#include "mini_test.hpp"

using namespace mx;

static uint32_t rd32(const std::vector<uint8_t>& b, size_t o) {
    return static_cast<uint32_t>(b[o]) | (static_cast<uint32_t>(b[o + 1]) << 8) | (static_cast<uint32_t>(b[o + 2]) << 16) |
           (static_cast<uint32_t>(b[o + 3]) << 24);
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    // Token ids.
    CHECK(parse_token_ids("[1, 2,3]\n4") == std::vector<int32_t>({1, 2, 3, 4}));
    CHECK(parse_token_ids("200006 0\t7") == std::vector<int32_t>({200006, 0, 7}));
    CHECK(parse_token_ids("").empty());
    CHECK(parse_token_ids("2147483647") == std::vector<int32_t>({2147483647}));
    CHECK_THROWS(parse_token_ids("1 -2"));
    CHECK_THROWS(parse_token_ids("2147483648"));
    {
        std::ofstream f(dir + "/test_io_ids.txt");
        f << "[5, 6, 7]\n";
    }
    CHECK(read_token_file(dir + "/test_io_ids.txt") == std::vector<int32_t>({5, 6, 7}));
    CHECK_THROWS(read_token_file(dir + "/no_such_ids.txt"));

    // Top-k: descending value, a tie in ascending index.
    const float v[8] = {1.0f, 5.0f, 3.0f, 5.0f, -2.0f, 0.0f, 5.0f, 4.0f};
    CHECK(topk_indices(v, 8, 4) == std::vector<int32_t>({1, 3, 6, 7}));
    CHECK(topk_indices(v, 8, 1) == std::vector<int32_t>({1}));
    CHECK(topk_indices(v, 3, 10) == std::vector<int32_t>({1, 2, 0}));
    const float u[3] = {0.0f, 0.0f, 0.0f};
    CHECK(std::fabs(log_sum_exp(u, 3) - std::log(3.0)) < 1e-12);
    const float big[2] = {1000.0f, 1000.0f};
    CHECK(std::fabs(log_sum_exp(big, 2) - (1000.0 + std::log(2.0))) < 1e-9);

    // CRC-32 of "123456789" is 0xCBF43926.
    const char* digits = "123456789";
    CHECK(crc32_update(0, reinterpret_cast<const uint8_t*>(digits), 9) == 0xCBF43926u);
    CHECK(crc32_update(crc32_update(0, reinterpret_cast<const uint8_t*>(digits), 4), reinterpret_cast<const uint8_t*>(digits) + 4, 5) == 0xCBF43926u);

    // .npy header: 64-byte aligned, ends with a line end, has the shape text.
    for (const auto& shape : {std::vector<int64_t>{}, std::vector<int64_t>{7}, std::vector<int64_t>{3, 4}, std::vector<int64_t>{2, 3, 5}}) {
        const std::vector<uint8_t> h = npy_header("<f4", shape);
        CHECK(h.size() % 64 == 0 && h.back() == '\n' && h[0] == 0x93 && h[6] == 1 && h[7] == 0);
        CHECK(static_cast<size_t>(h[8]) + (static_cast<size_t>(h[9]) << 8) == h.size() - 10);
    }
    const std::vector<uint8_t> h1 = npy_header("<i4", {7});
    CHECK(std::string(h1.begin() + 10, h1.end()).find("'shape': (7,)") != std::string::npos);
    const std::vector<uint8_t> h2 = npy_header("<i4", {3, 4});
    CHECK(std::string(h2.begin() + 10, h2.end()).find("'shape': (3, 4)") != std::string::npos);
    const std::vector<uint8_t> h0 = npy_header("<f4", {});
    CHECK(std::string(h0.begin() + 10, h0.end()).find("'shape': ()") != std::string::npos);

    // .npz file: members, sizes and CRC values in the ZIP records. tests/cpp/check_npz.py loads it with numpy.
    const std::string path = dir + "/test_io_out.npz";
    const std::vector<float> f = {1.5f, -2.0f, 3.25f, 4.0f, 5.0f, 6.0f};
    const std::vector<int32_t> ii = {7, -8, 9};
    {
        NpzWriter w(path);
        w.add_f32("f", {2, 3}, f.data(), f.size());
        w.add_i32("i", {3}, ii.data(), ii.size());
        w.add_text("meta", "{\"k\": 1}");
        w.close();
    }
    std::ifstream in(path, std::ios::binary);
    const std::vector<uint8_t> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(b.size() > 22 && rd32(b, 0) == 0x04034b50u);
    const size_t eocd = b.size() - 22;
    CHECK(rd32(b, eocd) == 0x06054b50u);
    CHECK(b[eocd + 10] == 3 && b[eocd + 8] == 3);
    const size_t cd = rd32(b, eocd + 16);
    CHECK(rd32(b, cd) == 0x02014b50u);
    // First member: name f.npy, stored, CRC over header and data.
    const uint32_t size0 = rd32(b, 18), name0 = static_cast<uint32_t>(b[26]) | (static_cast<uint32_t>(b[27]) << 8);
    CHECK(std::string(b.begin() + 30, b.begin() + 30 + name0) == "f.npy");
    CHECK(b[8] == 0 && b[9] == 0);
    CHECK(size0 == npy_header("<f4", {2, 3}).size() + 24);
    CHECK(crc32_update(0, b.data() + 30 + name0, size0) == rd32(b, 14));
    {
        // The writer closes the file in its destructor too, and refuses a path that it cannot open.
        NpzWriter w2(dir + "/test_io_out2.npz");
        w2.add_i32("x", {1}, ii.data(), 1);
    }
    std::ifstream in2(dir + "/test_io_out2.npz", std::ios::binary);
    const std::vector<uint8_t> b2((std::istreambuf_iterator<char>(in2)), std::istreambuf_iterator<char>());
    CHECK(b2.size() > 22 && rd32(b2, b2.size() - 22) == 0x06054b50u);
    CHECK_THROWS(NpzWriter(dir + "/no_such_dir/x.npz"));
    return test_result("test_io");
}
