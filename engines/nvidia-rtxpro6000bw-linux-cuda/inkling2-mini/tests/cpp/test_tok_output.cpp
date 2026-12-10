// Output parser: reasoning and content channels, tool calls, eos, ignore_eos, stop strings across tokens,
// UTF-8 hold-back and sanitising. Uses the mini tokenizer (byte tokens, official special ids).
// usage: test_tok_output DATA_DIR
#include <string>
#include <vector>

#include "mini_test.hpp"
#include "tokenizer/bpe_tokenizer.hpp"
#include "tokenizer/output_parser.hpp"

using namespace mx;

static BpeTokenizer g_tok;

struct Run {
    OutputDelta all;
    bool ended = false;
    int ended_at = -1;
};

static OutputParser make(std::vector<std::string> stops = {}, bool ignore_eos = false) {
    return OutputParser(
        SpecialIds{}, [](int32_t t) { return g_tok.decode_token(t, true); }, [](int32_t t) { return g_tok.is_special_token(t); },
        std::move(stops), ignore_eos);
}

static Run feed(OutputParser& p, const std::vector<int32_t>& toks, bool finish = true) {
    Run r;
    for (size_t i = 0; i < toks.size(); ++i) {
        OutputDelta d;
        const bool end = p.push(toks[i], d);
        r.all.content += d.content;
        r.all.reasoning += d.reasoning;
        for (auto& tc : d.tool_calls) r.all.tool_calls.push_back(tc);
        if (end) {
            r.ended = true;
            r.ended_at = static_cast<int>(i);
            break;
        }
    }
    if (finish) {
        OutputDelta d;
        p.finish(d);
        r.all.content += d.content;
        r.all.reasoning += d.reasoning;
        for (auto& tc : d.tool_calls) r.all.tool_calls.push_back(tc);
    }
    return r;
}

static std::vector<int32_t> cat(std::initializer_list<std::vector<int32_t>> parts) {
    std::vector<int32_t> o;
    for (const auto& p : parts) o.insert(o.end(), p.begin(), p.end());
    return o;
}
static std::vector<int32_t> T(const std::string& s) { return g_tok.encode(s, false); }

int main(int argc, char** argv) {
    const std::string data = argc > 1 ? argv[1] : "tests/data";
    CHECK(g_tok.load_from_file(data + "/mini_tokenizer.json"));
    const SpecialIds s;
    const std::vector<int32_t> MM{s.message_model}, TH{s.content_thinking}, TX{s.content_text}, EM{s.end_message},
        EOS{s.eos}, TJ{s.content_invoke_tool_json};

    // Reasoning, then content, then eos.
    {
        auto p = make();
        auto r = feed(p, cat({MM, TH, T("think"), EM, MM, TX, T("Hello!"), EM, EOS, T("after")}));
        CHECK(r.all.reasoning == "think");
        CHECK(r.all.content == "Hello!");
        CHECK(r.ended && p.stopped_by_eos() && !p.stopped_by_stop_string());
    }
    // Text outside a channel is content; a name after <|message_model|> is not output.
    {
        auto p = make();
        auto r = feed(p, cat({T("plain "), MM, T("name"), TX, T("x")}));
        CHECK(r.all.content == "plain x");
        CHECK(!r.ended);
    }
    // ignore_eos: the eos token gives no text and does not end.
    {
        auto p = make({}, true);
        auto r = feed(p, cat({TX, T("a"), EOS, T("b")}));
        CHECK(r.all.content == "ab");
        CHECK(!r.ended);
    }
    // Stop string across token borders: text before it only; the held-back prefix is not leaked.
    {
        auto p = make({"STOP"});
        std::vector<std::string> seen;
        auto toks = cat({TX, T("abcST"), T("OPxyz")});
        Run r;
        for (int32_t t : toks) {
            OutputDelta d;
            const bool end = p.push(t, d);
            r.all.content += d.content;
            if (!d.content.empty()) seen.push_back(r.all.content);
            if (end) { r.ended = true; break; }
        }
        CHECK(r.ended && p.stopped_by_stop_string());
        CHECK(r.all.content == "abc");
        for (const auto& x : seen) CHECK(x.find("ST") == std::string::npos);
    }
    // A held-back stop prefix that does not complete is emitted later or at finish.
    {
        auto p = make({"STOP"});
        auto r = feed(p, cat({TX, T("aST")}));
        CHECK(r.all.content == "aST");
        CHECK(!r.ended);
    }
    // UTF-8: a 3-byte character split over byte tokens comes out whole; invalid bytes become U+FFFD.
    {
        auto p = make();
        OutputDelta d1, d2, d3;
        p.push(s.content_text, d1);
        const std::vector<int32_t> euro = T("\xE2\x82\xAC");
        CHECK(euro.size() == 3);
        p.push(euro[0], d1);
        p.push(euro[1], d2);
        CHECK(d1.content.empty() && d2.content.empty());
        p.push(euro[2], d3);
        CHECK(d3.content == "\xE2\x82\xAC");
        CHECK(utf8_sanitize("a\xFF" "b") == "a\xEF\xBF\xBD" "b");
        CHECK(utf8_sanitize("\xC0\xAF") == "\xEF\xBF\xBD\xEF\xBF\xBD");  // overlong
        CHECK(utf8_sanitize("\xED\xA0\x80") == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");  // surrogate
        CHECK(utf8_safe_prefix("ab\xE2\x82") == 2);
        CHECK(utf8_safe_prefix("ab\xF0") == 2);
        CHECK(utf8_safe_prefix("ab") == 2);
        auto q = make();
        auto r = feed(q, cat({TX, std::vector<int32_t>{euro[0], euro[1]}}));
        CHECK(r.all.content == "\xEF\xBF\xBD\xEF\xBF\xBD");  // incomplete at finish: replaced
    }
    // Tool call JSON -> tool_calls; invalid JSON -> content.
    {
        auto p = make();
        auto r = feed(p, cat({MM, T("get_weather"), TJ, T("{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}"), EM, EOS}));
        CHECK(r.all.tool_calls.size() == 1);
        if (!r.all.tool_calls.empty()) {
            CHECK(r.all.tool_calls[0].name == "get_weather");
            CHECK(r.all.tool_calls[0].arguments == "{\"city\":\"Paris\"}");
            CHECK(r.all.tool_calls[0].id == "call_0");
        }
        CHECK(r.all.content.empty());
        auto q = make();
        auto r2 = feed(q, cat({TJ, T("{bad"), EM}));
        CHECK(r2.all.tool_calls.empty());
        CHECK(r2.all.content == "{bad");
    }
    // Empty stop strings are ignored; push after the end returns true.
    {
        auto p = make({""});
        auto r = feed(p, cat({TX, T("a"), EOS}), false);
        CHECK(r.all.content == "a");
        OutputDelta d;
        CHECK(p.push(T("b")[0], d));
    }
    return test_result("tok_output");
}
