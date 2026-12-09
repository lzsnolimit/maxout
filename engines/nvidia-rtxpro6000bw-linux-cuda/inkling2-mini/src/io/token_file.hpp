// Token id files: any text with non-negative decimal integers (a JSON list, or numbers separated by spaces,
// commas or line ends). Every run of digits is one token id.
#pragma once
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mx {

inline std::vector<int32_t> parse_token_ids(std::string_view text) {
    std::vector<int32_t> ids;
    size_t i = 0;
    while (i < text.size()) {
        if (text[i] == '-' && i + 1 < text.size() && text[i + 1] >= '0' && text[i + 1] <= '9')
            throw std::runtime_error("token file: negative token id");
        if (text[i] < '0' || text[i] > '9') {
            ++i;
            continue;
        }
        int64_t v = 0;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
            v = v * 10 + (text[i] - '0');
            if (v > INT32_MAX) throw std::runtime_error("token file: token id too large");
            ++i;
        }
        ids.push_back(static_cast<int32_t>(v));
    }
    return ids;
}

inline std::vector<int32_t> read_token_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return parse_token_ids(ss.str());
}

}  // namespace mx
