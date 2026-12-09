// Chat template: rendered text against the official chat_template.jinja rendered by transformers
// (tests/data/template_cases.jsonl), the error cases, the effort number text, and (with the official tokenizer)
// the token ids of the rendered prompt.
// usage: test_tok_template DATA_DIR [OFFICIAL_TOKENIZER_JSON]
#include <fstream>
#include <string>
#include <vector>

#include "mini_test.hpp"
#include "server/json.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "tokenizer/chat_template.hpp"

using namespace mx;

static ChatTemplateInput input_of(const Json& in) {
    ChatTemplateInput t;
    t.messages = *in.get("messages");
    if (const Json* x = in.get("tools")) t.tools = *x;
    if (const Json* x = in.get("reasoning_effort")) t.reasoning_effort = *x;
    return t;
}

int main(int argc, char** argv) {
    const std::string data = argc > 1 ? argv[1] : "tests/data";
    const std::string official = argc > 2 ? argv[2] : "";

    CHECK(effort_text(0.0) == "0");
    CHECK(effort_text(0.9) == "0.9");
    CHECK(effort_text(0.99) == "0.99");
    CHECK(effort_text(0.1) == "0.1");
    CHECK(Json::python_float(1.0) == "1.0");
    CHECK(Json::python_float(-0.0) == "-0.0");
    CHECK(Json::python_float(1e16) == "1e+16");
    CHECK(Json::python_float(123456789012345.0) == "123456789012345.0");
    CHECK(Json::python_float(1.5e-7) == "1.5e-07");
    CHECK(Json::python_float(0.0001) == "0.0001");
    CHECK(Json::python_float(0.1 + 0.2) == "0.30000000000000004");

    BpeTokenizer tok;
    std::ifstream probe(official);
    const bool have_tok = !official.empty() && probe && tok.load_from_file(official);

    std::ifstream f(data + "/template_cases.jsonl");
    std::string line;
    int n = 0, n_err = 0, n_ids = 0;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        const Json c = Json::parse(line);
        ++n;
        std::string out, err;
        const bool ok = render_chat_template(input_of(*c.get("input")), out, &err);
        const Json* want = c.get("prompt");
        if (want->is_null()) {
            ++n_err;
            CHECK(!ok);
            CHECK(!err.empty());
            if (ok) std::fprintf(stderr, "case %d: expected an error (%s)\n", n, c.get("error")->str().c_str());
            continue;
        }
        CHECK(ok);
        if (out != want->str())
            std::fprintf(stderr, "case %d:\n got  %s\n want %s\n err %s\n", n, Json::string(out).dump().c_str(),
                         want->dump().c_str(), err.c_str());
        CHECK(out == want->str());
        if (have_tok) {
            std::vector<int32_t> w;
            for (const Json& x : c.get("ids")->items()) w.push_back(static_cast<int32_t>(x.as_int()));
            CHECK(tok.encode(out) == w);
            ++n_ids;
        }
    }
    CHECK(n >= 20);
    CHECK(n_err >= 5);
    std::printf("template cases %d (errors %d), id checks %d\n", n, n_err, n_ids);

    // Not an array of messages.
    {
        ChatTemplateInput t;
        std::string out, err;
        CHECK(!render_chat_template(t, out, &err));
    }
    const int r = test_result("tok_template");
    if (r != 0) return r;
    if (!have_tok) std::printf("official tokenizer.json not given or absent: id checks skipped\n");
    return have_tok ? 0 : 77;
}
