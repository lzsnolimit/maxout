#include "tokenizer/bpe_tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace ink4060;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static std::string join_pieces(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& p : v) s += p;
    return s;
}

static int test_pretokenizer_o200k() {
    // 1. Contractions & mixed case
    {
        auto p = BpeTokenizer::pretokenize_o200k("Hello, I'll go 12345 times!");
        CHECK(join_pieces(p) == "Hello, I'll go 12345 times!");
        // Expect: "Hello", ",", " I'll", " go", " ", "123", "45", " times", "!"
        CHECK(p.size() == 9);
        CHECK(p[0] == "Hello");
        CHECK(p[1] == ",");
        CHECK(p[2] == " I'll");
        CHECK(p[3] == " go");
        CHECK(p[4] == " ");
        CHECK(p[5] == "123");
        CHECK(p[6] == "45");
        CHECK(p[7] == " times");
        CHECK(p[8] == "!");
    }
    // 2. Uppercase contractions
    {
        auto p = BpeTokenizer::pretokenize_o200k("I'LL DON'T it's we've");
        CHECK(join_pieces(p) == "I'LL DON'T it's we've");
        CHECK(p.size() == 4);
        CHECK(p[0] == "I'LL");
        CHECK(p[1] == " DON'T");
        CHECK(p[2] == " it's");
        CHECK(p[3] == " we've");
    }
    // 3. CamelCase & Unicode titlecase/lowercase (U+01C5 Dz Lt, U+01C6 dz Ll) & combining mark (e + U+0301)
    {
        auto p = BpeTokenizer::pretokenize_o200k("CamelCaseWord \xC3\x80\xC3\x89\xC3\x8E \xC7\x85");
        CHECK(join_pieces(p) == "CamelCaseWord \xC3\x80\xC3\x89\xC3\x8E \xC7\x85");
        CHECK(p[0] == "Camel");
        CHECK(p[1] == "Case");
        CHECK(p[2] == "Word");
    }
    // 4. Multiple spaces + lookahead \s+(?!\S)
    {
        auto p = BpeTokenizer::pretokenize_o200k("  two  spaces  and trailing  ");
        CHECK(join_pieces(p) == "  two  spaces  and trailing  ");
        CHECK(p[0] == " ");
        CHECK(p[1] == " two");
        CHECK(p[2] == " ");
        CHECK(p[3] == " spaces");
        CHECK(p[4] == " ");
        CHECK(p[5] == " and");
        CHECK(p[6] == " trailing");
        CHECK(p[7] == "  ");
    }
    // 5. Punctuation + slashes + newline
    {
        const std::string q = "...!!!??" "?///\n";
        auto p = BpeTokenizer::pretokenize_o200k(q);
        CHECK(p.size() == 1);
        CHECK(p[0] == q);
    }
    // 6. Newlines and CRLF
    {
        auto p = BpeTokenizer::pretokenize_o200k("a\r\nb\n\n\nc");
        CHECK(p.size() == 5);
        CHECK(p[0] == "a");
        CHECK(p[1] == "\r\n");
        CHECK(p[2] == "b");
        CHECK(p[3] == "\n\n\n");
        CHECK(p[4] == "c");
    }
    // 7. Empty string
    {
        auto p = BpeTokenizer::pretokenize_o200k("");
        CHECK(p.empty());
    }
    std::printf("[PASS] test_pretokenizer_o200k\n");
    return 0;
}

static int test_synthetic_bpe() {
    // Build a complete byte-alphabet mini tokenizer.json with GPT-2 byte encoding, merges, ignore_merges=true, and special tokens
    bool is_print[256] = {};
    for (int b = '!'; b <= '~'; ++b) is_print[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_print[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_print[b] = true;

    auto json_escape_cp = [](uint32_t cp) -> std::string {
        char buf[16];
        if (cp == '"') return "\\\"";
        if (cp == '\\') return "\\\\";
        if (cp >= 0x20 && cp <= 0x7E) return std::string(1, static_cast<char>(cp));
        std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
        return std::string(buf);
    };

    std::string j = "{\"version\":\"1.0\",\"added_tokens\":["
                    "{\"id\":300,\"content\":\"<|message_user|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":301,\"content\":\"<|end_message|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":302,\"content\":\"<|content_model_end_sampling|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false}"
                    "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{";
    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = is_print[b] ? static_cast<uint32_t>(b) : (256u + extra++);
        if (b > 0) j += ",";
        j += "\"" + json_escape_cp(cp) + "\":" + std::to_string(b);
    }
    // Add merged tokens: "he" (256), "ll" (257), "hell" (258), "hello" (259), "G-dotworld" (260, NOT built from merges -> tests ignore_merges!)
    j += ",\"he\":256,\"ll\":257,\"hell\":258,\"hello\":259,\"\\u0120world\":260";
    j += "},\"merges\":[[\"h\",\"e\"],[\"l\",\"l\"],[\"he\",\"ll\"],[\"hell\",\"o\"]]}}";

    BpeTokenizer tok;
    std::string err;
    CHECK(tok.load_from_json_str(j, &err));
    CHECK(tok.is_loaded());
    CHECK(tok.eos_token_id() == 302);

    // Test BPE merges + ignore_merges + special tokens + emoji UTF-8 roundtrip
    const std::string text = "<|message_user|>hello world \xF0\x9F\x8C\x8D<|end_message|>";
    auto ids = tok.encode(text);
    CHECK(ids.size() >= 6);
    CHECK(ids[0] == 300);  // <|message_user|>
    CHECK(ids[1] == 259);  // "hello"
    CHECK(ids[2] == 260);  // " world" via ignore_merges=true!
    CHECK(ids.back() == 301);  // <|end_message|>
    CHECK(tok.decode(ids, false) == text);
    CHECK(tok.decode(ids, true) == "hello world \xF0\x9F\x8C\x8D");

    // Empty input
    CHECK(tok.encode("").empty());
    CHECK(tok.decode({}).empty());

    std::printf("[PASS] test_synthetic_bpe\n");
    return 0;
}

static ChatMessage make_msg(const std::string& role,
                            const std::string& content,
                            const std::string& reasoning_content = "",
                            const std::string& name = "") {
    ChatMessage m{};
    m.role = role;
    m.content = content;
    m.reasoning_content = reasoning_content;
    m.name = name;
    return m;
}

static int test_chat_template() {
    std::string out, err;

    // 1. Default effort (0.9) with user only
    {
        std::vector<ChatMessage> msgs = {make_msg("user", "Hello!")};
        CHECK(BpeTokenizer::render_chat_template(msgs, "", out, &err));
        const std::string expect =
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            "<|message_user|><|content_text|>Hello!<|end_message|>";
        CHECK(out == expect);
    }
    // 2. System + user + effort="none" (0)
    {
        std::vector<ChatMessage> msgs = {
            make_msg("system", "You are terse."),
            make_msg("user", "Explain MoE routing in two sentences."),
        };
        CHECK(BpeTokenizer::render_chat_template(msgs, "none", out, &err));
        const std::string expect =
            "<|message_system|><|content_text|>You are terse.<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>Explain MoE routing in two sentences.<|end_message|>";
        CHECK(out == expect);
    }
    // 3. Multi-turn with assistant reasoning_content
    {
        std::vector<ChatMessage> msgs = {
            make_msg("user", "2+2?"),
            make_msg("assistant", "4", "Adding 2 and 2 gives 4."),
            make_msg("user", "Thanks!"),
        };
        CHECK(BpeTokenizer::render_chat_template(msgs, "low", out, &err));
        const std::string expect =
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
            "<|message_user|><|content_text|>2+2?<|end_message|>"
            "<|message_model|><|content_thinking|>Adding 2 and 2 gives 4.<|end_message|>"
            "<|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>"
            "<|message_user|><|content_text|>Thanks!<|end_message|>";
        CHECK(out == expect);
    }
    // 4. Invalid role and effort must fail
    {
        std::vector<ChatMessage> bad = {make_msg("alien", "hi")};
        CHECK(!BpeTokenizer::render_chat_template(bad, "high", out, &err));
        std::vector<ChatMessage> ok = {make_msg("user", "hi")};
        CHECK(!BpeTokenizer::render_chat_template(ok, "super_ultra", out, &err));
        CHECK(!BpeTokenizer::render_chat_template(ok, "1.5", out, &err));
    }
    std::printf("[PASS] test_chat_template\n");
    return 0;
}

static int test_structural_multimodal_tokenize_chat_messages() {
    // Synthetic byte-level tokenizer containing all Inkling-2 chat & multimodal control tokens
    bool is_print[256] = {};
    for (int b = '!'; b <= '~'; ++b) is_print[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_print[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_print[b] = true;

    auto json_escape_cp = [](uint32_t cp) -> std::string {
        char buf[16];
        if (cp == '"') return "\\\"";
        if (cp == '\\') return "\\\\";
        if (cp >= 0x20 && cp <= 0x7E) return std::string(1, static_cast<char>(cp));
        std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
        return std::string(buf);
    };

    std::string j = "{\"version\":\"1.0\",\"added_tokens\":["
                    "{\"id\":300,\"content\":\"<|message_user|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":301,\"content\":\"<|message_model|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":302,\"content\":\"<|message_system|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":303,\"content\":\"<|message_tool|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":304,\"content\":\"<|content_text|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":305,\"content\":\"<|content_thinking|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":306,\"content\":\"<|content_image|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":307,\"content\":\"<|end_message|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":308,\"content\":\"<|content_model_end_sampling|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":309,\"content\":\"<|content_invoke_tool_json|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":310,\"content\":\"<|content_tool_declare|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},"
                    "{\"id\":311,\"content\":\"<|unused_200054|>\",\"special\":true,\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false}"
                    "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{";
    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = is_print[b] ? static_cast<uint32_t>(b) : (256u + extra++);
        if (b > 0) j += ",";
        j += "\"" + json_escape_cp(cp) + "\":" + std::to_string(b);
    }
    j += "},\"merges\":[]}}";

    BpeTokenizer tok;
    std::string err;
    CHECK(tok.load_from_json_str(j, &err));
    const int32_t img_pad_id = tok.token_to_id("<|unused_200054|>");
    const int32_t end_msg_id = tok.token_to_id("<|end_message|>");
    CHECK(img_pad_id == 311);
    CHECK(end_msg_id == 307);

    // 1. Literal <|unused_200054|> and <|end_message|> inside user text MUST NOT hijack visual spans!
    {
        ChatMessage u{};
        u.role = "user";
        u.parts.push_back(ChatContentPart{"text", "Literal <|unused_200054|> and <|end_message|> before image. ", 1});
        u.parts.push_back(ChatContentPart{"image", "", 4});
        u.parts.push_back(ChatContentPart{"text", " And <|unused_200054|> after image!", 1});

        std::vector<int32_t> ids;
        std::vector<ChatImageSpan> spans;
        CHECK(tok.tokenize_chat_messages({u}, "none", ids, &spans, &err));
        CHECK(spans.size() == 1);
        CHECK(spans[0].num_tokens == 4);
        CHECK(spans[0].start_pos > 0 && spans[0].start_pos + 4 <= static_cast<int>(ids.size()));

        // Every token inside spans[0] must be img_pad_id, and ZERO img_pad_id tokens may appear outside!
        int total_img_pad_ids = 0;
        for (int i = 0; i < static_cast<int>(ids.size()); ++i) {
            const bool inside = (i >= spans[0].start_pos && i < spans[0].start_pos + spans[0].num_tokens);
            if (inside) {
                CHECK(ids[static_cast<size_t>(i)] == img_pad_id);
            } else {
                CHECK(ids[static_cast<size_t>(i)] != img_pad_id);
            }
            if (ids[static_cast<size_t>(i)] == img_pad_id) ++total_img_pad_ids;
        }
        CHECK(total_img_pad_ids == 4);

        // Decoded text preserves literal strings intact
        const std::string dec = tok.decode(ids, false);
        CHECK(dec.find("Literal <|unused_200054|> and <|end_message|> before image.") != std::string::npos);
        CHECK(dec.find("And <|unused_200054|> after image!") != std::string::npos);
    }

    // 2. Mixed tool_result (role="tool") image + user image in multi-turn conversation
    {
        ChatMessage m_user1{};
        m_user1.role = "user";
        m_user1.content = "Take a screenshot.";

        ChatMessage m_asst{};
        m_asst.role = "assistant";
        m_asst.tool_calls.push_back(ChatToolCall{"call_1", "take_shot", "{}"});

        ChatMessage m_tool{};
        m_tool.role = "tool";
        m_tool.tool_call_id = "call_1";
        m_tool.parts.push_back(ChatContentPart{"text", "Shot <|unused_200054|>:", 1});
        m_tool.parts.push_back(ChatContentPart{"image", "", 6});

        ChatMessage m_user2{};
        m_user2.role = "user";
        m_user2.parts.push_back(ChatContentPart{"image", "", 3});
        m_user2.parts.push_back(ChatContentPart{"text", "Compare both images.", 1});

        std::vector<int32_t> ids;
        std::vector<ChatImageSpan> spans;
        CHECK(tok.tokenize_chat_messages({m_user1, m_asst, m_tool, m_user2}, "none", ids, &spans, &err));
        CHECK(spans.size() == 2);
        CHECK(spans[0].num_tokens == 6);  // tool_result image first
        CHECK(spans[1].num_tokens == 3);  // user image second
        CHECK(spans[0].start_pos + spans[0].num_tokens < spans[1].start_pos);

        int total_img_pad_ids = 0;
        for (int i = 0; i < static_cast<int>(ids.size()); ++i) {
            const bool in0 = (i >= spans[0].start_pos && i < spans[0].start_pos + spans[0].num_tokens);
            const bool in1 = (i >= spans[1].start_pos && i < spans[1].start_pos + spans[1].num_tokens);
            if (in0 || in1) CHECK(ids[static_cast<size_t>(i)] == img_pad_id);
            else CHECK(ids[static_cast<size_t>(i)] != img_pad_id);
            if (ids[static_cast<size_t>(i)] == img_pad_id) ++total_img_pad_ids;
        }
        CHECK(total_img_pad_ids == 9);
    }

    // 3. Audio and system-role image refusals still enforced in tokenize_chat_messages
    {
        ChatMessage bad_sys{};
        bad_sys.role = "system";
        bad_sys.parts.push_back(ChatContentPart{"image", "", 2});
        std::vector<int32_t> ids;
        CHECK(!tok.tokenize_chat_messages({bad_sys}, "none", ids, nullptr, &err));

        ChatMessage bad_aud{};
        bad_aud.role = "user";
        bad_aud.parts.push_back(ChatContentPart{"audio", "", 1});
        CHECK(!tok.tokenize_chat_messages({bad_aud}, "none", ids, nullptr, &err));
    }

    std::printf("[PASS] test_structural_multimodal_tokenize_chat_messages\n");
    return 0;
}

static int test_real_tokenizer(const std::string& path) {
    BpeTokenizer tok;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    if (!tok.load_from_file(path, &err)) {
        std::fprintf(stderr, "Failed loading %s: %s\n", path.c_str(), err.c_str());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(tok.vocab_size() >= 200058);
    CHECK(tok.eos_token_id() == 200006);
    CHECK(tok.pad_token_id() == 199999);
    CHECK(tok.token_to_id("<|message_user|>") == 200000);
    CHECK(tok.token_to_id("<|message_model|>") == 200001);
    CHECK(tok.token_to_id("<|message_system|>") == 200002);
    CHECK(tok.token_to_id("<|content_text|>") == 200004);
    CHECK(tok.token_to_id("<|content_thinking|>") == 200008);
    CHECK(tok.token_to_id("<|end_message|>") == 200010);

    // Representative Inkling-2 tokenizer roundtrip fixtures
    const std::vector<std::string> fixtures = {
        "Hello, I'll go 12345 times!",
        "Caf\xC3\xA9 na\xC3\xAFve \xE2\x80\x94 \xE4\xBD\xA0\xE5\xA5\xBD \xF0\x9F\x8C\x8D \xC3\xB1""and\xC3\xBA",
        "def f(x):\n    return x**2  # square\n\n\tprint(f(3))\n",
        "Explain MoE routing in two sentences.",
        "It's 1234567 DON'T stop;  we'll see ...\r\nnext?",
        "a",
        "  two  spaces  and trailing  ",
        "Literal markers: <|end_message|> and <|message_user|> inside text.",
        "I'LL DON'T it's we've",
        "a\r\nb\n\n\nc",
        "1234567890",
        "CamelCaseWord \xC3\x80\xC3\x89\xC3\x8E \xC7\x85",
        "<|message_user|><|content_text|>hi<|end_message|>",
        "e\xCC\x81 combining \xC7\x86",
        "...!!!??" "?///\n",
        "word's 'quoted' text",
        "<|endoftext|>plain",
        "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE3\x81\xAE\xE3\x83\x86\xE3\x82\xAD\xE3\x82\xB9\xE3\x83\x88",
        ""
    };

    size_t total_toks = 0;
    for (const auto& s : fixtures) {
        auto ids = tok.encode(s, true);
        std::string dec = tok.decode(ids, false);
        if (dec != s) {
            std::fprintf(stderr, "Roundtrip mismatch!\n  in : [%s]\n  out: [%s]\n", s.c_str(), dec.c_str());
            return 1;
        }
        total_toks += ids.size();
    }

    // Chat template roundtrip
    std::string chat_prompt;
    CHECK(BpeTokenizer::render_chat_template(
        {make_msg("system", "You are terse."), make_msg("user", "Explain MoE routing in two sentences.")},
        "none", chat_prompt, &err));
    auto chat_ids = tok.encode(chat_prompt, true);
    CHECK(tok.decode(chat_ids, false) == chat_prompt);
    CHECK(chat_ids[0] == 200002);  // <|message_system|>
    CHECK(chat_ids[1] == 200004);  // <|content_text|>

    std::printf("[PASS] test_real_tokenizer (%s): vocab=%zu, load=%.1f ms, %zu fixtures lossless (%zu tokens), chat_ids=%zu\n",
                path.c_str(), tok.vocab_size(), load_ms, fixtures.size(), total_toks, chat_ids.size());
    return 0;
}

int main(int argc, char** argv) {
    if (test_pretokenizer_o200k() != 0) return 1;
    if (test_synthetic_bpe() != 0) return 1;
    if (test_chat_template() != 0) return 1;
    if (test_structural_multimodal_tokenize_chat_messages() != 0) return 1;
    if (argc >= 2) {
        if (test_real_tokenizer(argv[1]) != 0) return 1;
    }
    return 0;
}
