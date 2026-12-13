// Protocol: JSON parser and writer, chat request parsing (the fields that bench_http.py sends and the others),
// tool-call argument canonicalisation, refusals, response and chunk JSON, HTTP head parsing.
#include <string>

#include "mini_test.hpp"
#include "server/http.hpp"
#include "server/json.hpp"
#include "server/protocol.hpp"

using namespace mx;

static bool parse(const std::string& body, ChatRequest& r, std::string& err) {
    ProtocolLimits lim;
    lim.default_max_tokens = 77;
    return parse_chat_request(body, lim, r, err);
}

int main() {
    // JSON.
    {
        const Json j = Json::parse(" {\"b\":1,\"a\":[true,false,null,-0,1.5e3,\"x\\u00e9\\ud83d\\ude00\\n\"],\"b\":2} ");
        CHECK(j.is_object() && j.members().size() == 2);
        CHECK(j.members()[0].first == "b" && j.get("b")->as_int() == 2);  // duplicate key: last value, first place
        CHECK(j.dump() == "{\"b\":2,\"a\":[true,false,null,0,1500.0,\"x\xC3\xA9\xF0\x9F\x98\x80\\n\"]}");
        CHECK(j.dump(true) == "{\"a\":[true,false,null,0,1500.0,\"x\xC3\xA9\xF0\x9F\x98\x80\\n\"],\"b\":2}");
        CHECK(Json::parse("12345678901234567890123").dump() == "12345678901234567890123");
        CHECK(Json::parse("\"\\ud800x\"").str() == "\xEF\xBF\xBDx");
        CHECK(Json::parse("\"\\u0001\"").dump() == "\"\\u0001\"");
        CHECK(!Json::parse("[]").truthy() && Json::parse("[0]").truthy() && !Json::parse("0.0").truthy());
        CHECK_THROWS(Json::parse("{\"a\":}"));
        CHECK_THROWS(Json::parse("[1,]"));
        CHECK_THROWS(Json::parse("01"));
        CHECK_THROWS(Json::parse("\"a\nb\""));
        CHECK_THROWS(Json::parse("1 2"));
        CHECK_THROWS(Json::parse(std::string(300, '[')));
        CHECK_THROWS(Json::parse("\"\\x\""));
    }

    // The request of baselines/bench_http.py.
    {
        ChatRequest r;
        std::string err;
        const std::string body =
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"[hdr]\\nHi\"}],\"stream\":true,"
            "\"max_tokens\":128,\"temperature\":0.0,\"seed\":1234,\"stream_options\":{\"include_usage\":true},"
            "\"ignore_eos\":true}";
        CHECK(parse(body, r, err));
        CHECK(r.model == "m" && r.stream && r.include_usage && r.ignore_eos);
        CHECK(r.max_tokens == 128 && r.sp.temperature == 0.0f && r.sp.seed == 1234u);
        CHECK(r.tmpl.messages.size() == 1);
    }
    // Defaults and the other fields.
    {
        ChatRequest r;
        std::string err;
        CHECK(parse("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", r, err));
        CHECK(!r.stream && !r.include_usage && !r.ignore_eos && r.max_tokens == 77);
        CHECK(r.sp.temperature == 0.0f && r.sp.top_p == 1.0f && r.stop.empty());
        CHECK(parse("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_completion_tokens\":9,\"top_p\":0.5,"
                    "\"top_k\":40,\"min_p\":0.1,\"temperature\":0.7,\"stop\":[\"a\",\"bc\"],\"presence_penalty\":0.5,"
                    "\"frequency_penalty\":-0.5,\"repetition_penalty\":1.1,\"reasoning_effort\":\"low\",\"n\":1,"
                    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]}",
                    r, err));
        CHECK(r.max_tokens == 9 && r.sp.top_p == 0.5f && r.sp.top_k == 40 && r.sp.temperature == 0.7f);
        CHECK(r.stop.size() == 2 && r.stop[1] == "bc");
        CHECK(r.tmpl.reasoning_effort.str() == "low" && r.tmpl.tools.size() == 1);
        CHECK(parse("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":\"END\",\"top_k\":-1,"
                    "\"chat_template_kwargs\":{\"reasoning_effort\":0.2}}",
                    r, err));
        CHECK(r.stop.size() == 1 && r.stop[0] == "END" && r.sp.top_k == 0);
        CHECK(r.tmpl.reasoning_effort.as_double() == 0.2);
    }
    // Tool-call arguments as an OpenAI string become an object; the order of the keys is kept.
    {
        ChatRequest r;
        std::string err;
        CHECK(parse("{\"messages\":[{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"type\":"
                    "\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"z\\\":1,\\\"a\\\":2}\"}},"
                    "{\"id\":\"d\",\"function\":{\"name\":\"g\",\"arguments\":\"\"}}]}]}",
                    r, err));
        const Json& args = *r.tmpl.messages.items()[0].get("tool_calls")->items()[0].get("function")->get("arguments");
        CHECK(args.is_object() && args.dump() == "{\"z\":1,\"a\":2}");
        const Json& a2 = *r.tmpl.messages.items()[0].get("tool_calls")->items()[1].get("function")->get("arguments");
        CHECK(a2.is_object() && a2.size() == 0);
    }
    // Refusals.
    {
        ChatRequest r;
        std::string err;
        const char* bad[] = {
            "not json",
            "[]",
            "{}",
            "{\"messages\":[]}",
            "{\"messages\":[1]}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":0}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":1.5}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"temperature\":3}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"top_p\":0}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"n\":2}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":\"yes\"}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"seed\":\"s\"}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":[1]}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":5}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":{}}",
            "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"x\"}}]}]}",
            "{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":\"{bad\"}}]}]}",
        };
        for (const char* b : bad) {
            err.clear();
            const bool ok = parse(b, r, err);
            CHECK(!ok);
            CHECK(!err.empty());
            if (ok) std::fprintf(stderr, "accepted: %s\n", b);
        }
        ProtocolLimits lim;
        lim.max_stop_strings = 1;
        CHECK(!parse_chat_request("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":[\"a\",\"b\"]}", lim, r, err));
    }
    // Response JSON.
    {
        ResponseIds ids{"chatcmpl-1", 1700000000, "m"};
        CHECK(sse_frame("{}") == "data: {}\n\n");
        CHECK(std::string(sse_done()) == "data: [DONE]\n\n");
        const Json role = Json::parse(chunk_role(ids));
        CHECK(role.get("object")->str() == "chat.completion.chunk");
        CHECK(role.get("choices")->items()[0].get("delta")->get("role")->str() == "assistant");
        OutputDelta d;
        d.content = "a\"b";
        d.reasoning = "r";
        d.tool_calls.push_back({"call_0", "f", "{\"x\":1}"});
        const Json c = Json::parse(chunk_delta(ids, d, 2));
        const Json& delta = *c.get("choices")->items()[0].get("delta");
        CHECK(delta.get("content")->str() == "a\"b" && delta.get("reasoning_content")->str() == "r");
        CHECK(delta.get("tool_calls")->items()[0].get("index")->as_int() == 2);
        CHECK(c.get("choices")->items()[0].get("finish_reason")->is_null());
        const Json f = Json::parse(chunk_finish(ids, "length"));
        CHECK(f.get("choices")->items()[0].get("finish_reason")->str() == "length");
        const Json u = Json::parse(chunk_usage(ids, 10, 5));
        CHECK(u.get("usage")->get("prompt_tokens_details") == nullptr);
        const Json uc = Json::parse(chunk_usage(ids, 10, 5, 10));
        CHECK(uc.get("usage")->get("prompt_tokens_details")->get("cached_tokens")->as_int() == 10);
        CHECK(Json::parse(completion_json(ids, OutputDelta{}, "stop", 3, 4, 3)).get("usage")->get("prompt_tokens_details")->get("cached_tokens")->as_int() == 3);
        CHECK(u.get("choices")->size() == 0 && u.get("usage")->get("total_tokens")->as_int() == 15);
        const Json full = Json::parse(completion_json(ids, d, "stop", 3, 4));
        CHECK(full.get("object")->str() == "chat.completion");
        CHECK(full.get("choices")->items()[0].get("message")->get("content")->str() == "a\"b");
        CHECK(full.get("usage")->get("completion_tokens")->as_int() == 4);
        OutputDelta only_tool;
        only_tool.tool_calls.push_back({"call_0", "f", "{}"});
        const Json ft = Json::parse(completion_json(ids, only_tool, "tool_calls", 1, 1));
        CHECK(ft.get("choices")->items()[0].get("message")->get("content")->is_null());
        const Json e = Json::parse(error_json("bad", "invalid_request_error", 400));
        CHECK(e.get("error")->get("code")->as_int() == 400);
    }
    // HTTP head.
    {
        HttpRequest r;
        CHECK(parse_http_head("POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: a\r\nContent-Length:  12 \r\nX-Y: z", r));
        CHECK(r.method == "POST" && r.target == "/v1/chat/completions" && r.query == "x=1");
        CHECK(r.headers["content-length"] == "12" && r.headers["x-y"] == "z");
        CHECK(!parse_http_head("GARBAGE", r));
        CHECK(!parse_http_head("GET nopath HTTP/1.1", r));
        CHECK(!parse_http_head("GET / HTTP/1.1\r\nno colon", r));
        CHECK(std::string(http_reason(404)) == "Not Found");
    }
    // Server defaults of the sampling fields (A4 hook; review R7-N6) and the seed rule (A6; review R7-N2).
    {
        const std::string none = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}";
        ProtocolLimits lim;
        lim.default_sp.temperature = 1.0f;
        lim.default_sp.top_p = 0.95f;
        ChatRequest r;
        std::string err;
        CHECK(parse_chat_request(none, lim, r, err));
        CHECK(r.sp.temperature == 1.0f && r.sp.top_p == 0.95f && r.sp.top_k == 0 && !r.sp.has_penalties());
        CHECK(parse_chat_request("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"temperature\":0,\"top_p\":0.5}", lim, r, err));
        CHECK(r.sp.temperature == 0.0f && r.sp.top_p == 0.5f && r.sp.greedy());
        // Default of the library: a random seed per request without a seed field; a seed field wins.
        CHECK(ProtocolLimits{}.random_seed);
        ChatRequest r2;
        CHECK(parse_chat_request(none, lim, r, err) && parse_chat_request(none, lim, r2, err));
        CHECK(r.sp.seed != r2.sp.seed);
        CHECK(parse_chat_request("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"seed\":5}", lim, r, err) && r.sp.seed == 5u);
        CHECK(parse_chat_request("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"seed\":null}", lim, r, err) && r.sp.seed != 5u);
        // The switch for tests: the fixed default seed (0 = the old rule).
        lim.random_seed = false;
        CHECK(parse_chat_request(none, lim, r, err) && r.sp.seed == 0u);
        lim.default_sp.seed = 77;
        CHECK(parse_chat_request(none, lim, r, err) && r.sp.seed == 77u);
        CHECK(parse_chat_request("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"seed\":5}", lim, r, err) && r.sp.seed == 5u);
        // draw_request_seed: no repeat in many calls.
        uint64_t prev = draw_request_seed();
        bool distinct = true;
        for (int i = 0; i < 1000; ++i) {
            const uint64_t s = draw_request_seed();
            distinct = distinct && s != prev;
            prev = s;
        }
        CHECK(distinct);
    }
    // Server options: --default-temperature (strict number; a bad value is refused, review R7-N6), --default-seed.
    {
        double d = -1.0;
        CHECK(parse_number_option("1.0", 0.0, 2.0, d) && d == 1.0);
        CHECK(parse_number_option("0", 0.0, 2.0, d) && d == 0.0);
        CHECK(parse_number_option("2", 0.0, 2.0, d) && d == 2.0);
        d = 0.5;
        for (const char* bad : {"abc", "", "1.0x", " ", "nan", "inf", "2.01", "-0.1", "1e999"}) CHECK(!parse_number_option(bad, 0.0, 2.0, d));
        CHECK(!parse_number_option(nullptr, 0.0, 2.0, d));
        CHECK(d == 0.5);   // unchanged on a refusal
        bool rnd = false;
        uint64_t s = 9;
        CHECK(parse_seed_option("random", rnd, s) && rnd && s == 9u);
        CHECK(parse_seed_option("0", rnd, s) && !rnd && s == 0u);
        CHECK(parse_seed_option("18446744073709551615", rnd, s) && !rnd && s == 18446744073709551615ULL);
        rnd = true;
        for (const char* bad : {"", "-1", "+1", " 5", "5 ", "1e3", "abc", "Random", "18446744073709551616"}) CHECK(!parse_seed_option(bad, rnd, s));
        CHECK(!parse_seed_option(nullptr, rnd, s));
        CHECK(rnd && s == 18446744073709551615ULL);   // unchanged on a refusal
    }
    {
        // Defaults of the server options that do not change the output (owner rule of 2026-12-10).
        ServerSwitches sw;
        ServerDefaults d = resolve_server_defaults(sw, true, true, true);   // device engine, full build
        CHECK(d.prefix_cache && d.prefix_extend && d.draft && d.chunks_per_step == 16 && d.first_burst == 4);
        d = resolve_server_defaults(sw, true, false, false);                // device engine, build without the two parts
        CHECK(d.prefix_cache && !d.prefix_extend && !d.draft && d.chunks_per_step == 16 && d.first_burst == 4);
        d = resolve_server_defaults(sw, false, true, true);                 // fake engine: as before
        CHECK(!d.prefix_cache && !d.prefix_extend && !d.draft && d.chunks_per_step == 1 && d.first_burst == 0);
        sw.prefix_cache = 0;                                                // cache off: the extension follows it
        d = resolve_server_defaults(sw, true, true, true);
        CHECK(!d.prefix_cache && !d.prefix_extend && d.draft);
        sw = ServerSwitches{};
        sw.prefix_extend = 0; sw.draft = 0; sw.chunks_per_step = 8; sw.first_burst = 0;   // each off switch and value wins
        d = resolve_server_defaults(sw, true, true, true);
        CHECK(d.prefix_cache && !d.prefix_extend && !d.draft && d.chunks_per_step == 8 && d.first_burst == 0);
        sw = ServerSwitches{};
        sw.prefix_cache = 1; sw.prefix_extend = 1; sw.draft = 1;            // explicit on switches, also with the fake engine
        d = resolve_server_defaults(sw, false, false, false);
        CHECK(d.prefix_cache && d.prefix_extend && d.draft && d.chunks_per_step == 1 && d.first_burst == 0);
    }
    {
        // Server option --attn-def: only "1" or "2"; the default is version 1.
        CHECK(kServerAttnDefDefault == 2);
        CHECK(kServerMemLimitGibDefault == 80.0);
        CHECK(resolve_attn_def(0, true) == 2 && resolve_attn_def(0, false) == 1);   // not given: by the engine kind
        CHECK(resolve_attn_def(1, true) == 1 && resolve_attn_def(2, true) == 2 && resolve_attn_def(1, false) == 1);   // a given value wins
        int a = 7;
        CHECK(parse_attn_def_option("1", a) && a == 1);
        CHECK(parse_attn_def_option("2", a) && a == 2);
        a = 7;
        CHECK(parse_attn_def_option("3", a) && a == 3);   // A3v3 hook: definition 3 is a valid value (not the default)
        a = 7;   // A3v3 hook
        for (const char* bad : {"", "0", "4", "12", "21", "31", "1 ", " 2", "+1", "-2", "2.0", "1x", "v2", "two"}) CHECK(!parse_attn_def_option(bad, a));
        CHECK(!parse_attn_def_option(nullptr, a));
        CHECK(a == 7);   // unchanged on a refusal
    }
    return test_result("srv_protocol");
}
