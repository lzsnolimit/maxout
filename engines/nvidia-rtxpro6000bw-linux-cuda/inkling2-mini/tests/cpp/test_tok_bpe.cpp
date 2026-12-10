// Tokenizer: token ids against the reference (HF tokenizers 0.22 on the official tokenizer.json; cases in
// tests/data/tok_cases.jsonl), decode round trip, the o200k split rule, and the mini tokenizer of the tests.
// usage: test_tok_bpe DATA_DIR [OFFICIAL_TOKENIZER_JSON]
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "mini_test.hpp"
#include "server/json.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

using namespace mx;

static std::vector<Json> read_jsonl(const std::string& path) {
    std::ifstream f(path);
    std::vector<Json> out;
    std::string line;
    while (std::getline(f, line))
        if (!line.empty()) out.push_back(Json::parse(line));
    return out;
}

static std::vector<int32_t> ids_of(const Json& a) {
    std::vector<int32_t> v;
    for (const Json& x : a.items()) v.push_back(static_cast<int32_t>(x.as_int()));
    return v;
}

int main(int argc, char** argv) {
    const std::string data = argc > 1 ? argv[1] : "tests/data";
    const std::string official = argc > 2 ? argv[2] : "";

    // o200k split rule on fixed strings (independent of any file).
    {
        auto p = BpeTokenizer::pretokenize_o200k("Hello world's  big\n\n test123456 ...!");
        const std::vector<std::string> want = {"Hello", " world's", " ", " big", "\n\n", " test", "123", "456", " ...!"};
        CHECK(p == want);
        CHECK(BpeTokenizer::pretokenize_o200k("").empty());
        auto q = BpeTokenizer::pretokenize_o200k("a  \n b");
        CHECK((q == std::vector<std::string>{"a", "  \n", " b"}));
    }

    // Mini tokenizer: byte tokens and the special tokens at the official ids.
    {
        BpeTokenizer t;
        std::string err;
        CHECK(t.load_from_file(data + "/mini_tokenizer.json", &err));
        CHECK(t.eos_token_id() == 200006);
        CHECK(t.pad_token_id() == 199999);
        CHECK(t.token_to_id("<|end_message|>") == 200010);
        CHECK(t.token_to_id("nope") == -1);
        const auto ids = t.encode("Hi<|end_message|>\xC3\xA9");
        CHECK((ids == std::vector<int32_t>{72, 105, 200010, 195, 169}));
        CHECK(t.encode("<|end_message|>", false).size() == 15);  // parse_special false: plain bytes
        CHECK(t.decode(ids) == "Hi<|end_message|>\xC3\xA9");
        CHECK(t.decode(ids, true) == "Hi\xC3\xA9");
        CHECK(t.is_special_token(200010) && !t.is_special_token(72) && !t.is_special_token(-1));
        CHECK(t.decode_token(-5).empty());
        BpeTokenizer bad;
        CHECK(!bad.load_from_file(data + "/no_such_file.json", &err));
        CHECK(!bad.load_from_json_str("{\"model\": {\"vocab\": {}}}", &err));
        CHECK(!bad.load_from_json_str("[", &err));
    }

    // Official tokenizer against the reference ids.
    int rc = 0;
    std::ifstream probe(official);
    if (official.empty() || !probe) {
        std::printf("official tokenizer.json not given or absent: reference id cases skipped\n");
        rc = 77;
    } else {
        BpeTokenizer t;
        std::string err;
        CHECK(t.load_from_file(official, &err));
        CHECK(t.eos_token_id() == 200006);
        const auto cases = read_jsonl(data + "/tok_cases.jsonl");
        CHECK(cases.size() >= 40);
        int bad = 0;
        for (const Json& c : cases) {
            const std::string& text = c.get("text")->str();
            const auto want = ids_of(*c.get("ids"));
            const auto got = t.encode(text);
            if (got != want) {
                ++bad;
                std::fprintf(stderr, "mismatch: text %s\n", Json::string(text.substr(0, 80)).dump().c_str());
            }
            CHECK(t.decode(got) == text);
        }
        CHECK(bad == 0);
        std::printf("reference cases: %zu, mismatches: %d\n", cases.size(), bad);
    }
    const int r = test_result("tok_bpe");
    return r != 0 ? r : rc;
}
