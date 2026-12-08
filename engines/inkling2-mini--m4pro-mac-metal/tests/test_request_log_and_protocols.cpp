#include "core/config.hpp"
#include "core/path_utils.hpp"
#include "core/sampling.hpp"
#include "engine/vision_cpu.hpp"
#include "server/protocol_utils.hpp"
#include "server/request_log.hpp"
#include "test_config_fixture.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ink4060;
namespace fs = std::filesystem;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static fs::path make_temp_dir(const std::string& tag) {
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path p = fs::temp_directory_path() / utf8_or_acp_to_path("ink4060_proto_" + std::to_string(now_ns) + "_" + tag);
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p;
}

static std::string to_base64(const std::string& raw) {
    static const char* kB64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string b64;
    for (size_t i = 0; i < raw.size(); i += 3) {
        uint32_t v = static_cast<uint8_t>(raw[i]) << 16;
        if (i + 1 < raw.size()) v |= static_cast<uint8_t>(raw[i + 1]) << 8;
        if (i + 2 < raw.size()) v |= static_cast<uint8_t>(raw[i + 2]);
        b64.push_back(kB64[(v >> 18) & 63]);
        b64.push_back(kB64[(v >> 12) & 63]);
        b64.push_back((i + 1 < raw.size()) ? kB64[(v >> 6) & 63] : '=');
        b64.push_back((i + 2 < raw.size()) ? kB64[v & 63] : '=');
    }
    return b64;
}

static uint64_t folder_disk_bytes(const fs::path& root) {
    uint64_t total = 0;
    std::error_code ec;
    for (const auto& de : fs::recursive_directory_iterator(root, ec)) {
        if (de.is_regular_file(ec)) total += de.file_size(ec);
    }
    return total;
}

static bool folder_contains_substring(const fs::path& root, const std::string& needle) {
    std::error_code ec;
    for (const auto& de : fs::recursive_directory_iterator(root, ec)) {
        if (!de.is_regular_file(ec)) continue;
        std::ifstream ifs(de.path(), std::ios::binary);
        std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (content.find(needle) != std::string::npos) return true;
    }
    return false;
}

// =============================================================================
// 1. Vision CPU Helpers (Scratch Budget, Case-Insensitive Data URI, HTTP Guard)
// =============================================================================
static int test_vision_cpu_helpers() {
    // 1a. max_tokens_for_scratch across small --chunk 256/512 and normal --chunk 1024
    CHECK(vision_max_tokens_for_scratch(0, 1024) == 1024);
    CHECK(vision_max_tokens_for_scratch(0, 512) == 512);
    // Tiny scratch (<= 35 MiB + 16*50 KiB) clamps safely to 16
    CHECK(vision_max_tokens_for_scratch(30ULL * 1024 * 1024, 1024) == 16);
    CHECK(vision_max_tokens_for_scratch(35ULL * 1024 * 1024, 1024) == 16);
    // --chunk 256 (~52.1 MiB scratch): (52.1 - 35) MiB / 50 KiB ~= 350 tokens (< 1024!)
    const int tok_c256 = vision_max_tokens_for_scratch(52ULL * 1024 * 1024, 1024);
    CHECK(tok_c256 >= 300 && tok_c256 < 400);
    // --chunk 512 (~80 MiB scratch): (80 - 35) MiB / 50 KiB ~= 921 tokens (< 1024!)
    const int tok_c512 = vision_max_tokens_for_scratch(80ULL * 1024 * 1024, 1024);
    CHECK(tok_c512 > tok_c256 && tok_c512 < 1024);
    // --chunk 1024 (~167 MiB scratch): hits full cap 1024
    CHECK(vision_max_tokens_for_scratch(167ULL * 1024 * 1024, 1024) == 1024);

    // 1b. Case-insensitive RFC 2397 data: URI (uppercase DATA:IMAGE/...;BASE64,...)
    const std::string ppm_raw("P6\n2 2\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\xff", 23);
    const std::string b64 = to_base64(ppm_raw);
    RgbImage img{};
    std::string err;
    CHECK(vision_decode_image_url_or_path("DATA:IMAGE/X-PORTABLE-PIXMAP;BASE64," + b64, img, &err, false));
    CHECK(img.width == 2 && img.height == 2 && img.rgb.size() == 12);
    CHECK(img.rgb[0] == 255 && img.rgb[4] == 255 && img.rgb[8] == 255);
    CHECK(img.content_hash != 0);

    // 1c. data:audio/ rejection (both lowercase & uppercase)
    CHECK(!vision_decode_image_url_or_path("data:audio/wav;base64," + b64, img, &err, false));
    CHECK(err.find("audio") != std::string::npos);
    CHECK(!vision_decode_image_url_or_path("DATA:AUDIO/MP3;BASE64," + b64, img, &err, false));
    CHECK(err.find("audio") != std::string::npos);

    // 1d. Remote http(s):// rejection
    CHECK(!vision_decode_image_url_or_path("http://example.com/pic.png", img, &err, true));
    CHECK(!vision_decode_image_url_or_path("HTTPS://example.com/pic.png", img, &err, false));

    // 1e. allow_local_files=false blocks bare path & file:// over HTTP, while allow_local_files=true succeeds for CLI (incl. Unicode path!)
    const fs::path tmp_dir = make_temp_dir("vision_\xE5\x9B\xBE\xE5\x83\x8F");
    const fs::path ppm_file = tmp_dir / utf8_or_acp_to_path("sample_\xE5\x9B\xBE.ppm");
    const std::string ppm_utf8 = path_to_utf8_str(ppm_file);
    {
        std::ofstream ofs(ppm_file, std::ios::binary);
        ofs.write(ppm_raw.data(), static_cast<std::streamsize>(ppm_raw.size()));
    }
    CHECK(!vision_decode_image_url_or_path(ppm_utf8, img, &err, false));
    CHECK(!vision_decode_image_url_or_path("file://" + ppm_utf8, img, &err, false));
    CHECK(vision_decode_image_url_or_path(ppm_utf8, img, &err, true));
    CHECK(img.width == 2 && img.height == 2);
    CHECK(vision_decode_image_url_or_path("file://" + ppm_utf8, img, &err, true));
    CHECK(img.width == 2 && img.height == 2);

    // 1f. Grid clamp for 1920x1080 under --chunk 256 scratch budget
    InklingConfig cfg{};
    CHECK(test_fixture::load_test_config("", cfg, nullptr, &err));
    int gh = 0, gw = 0;
    vision_compute_image_grid(1920, 1080, cfg.vision, tok_c256, gh, gw);
    CHECK(gh > 0 && gw > 0 && gh * gw <= tok_c256);

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    std::printf("[PASS] test_vision_cpu_helpers (c256=%d tok, c512=%d tok, case-insensitive data:, audio/local guards OK)\n",
                tok_c256, tok_c512);
    return 0;
}

// =============================================================================
// 2. ModelOutputParser (Thinking, Text, Tool Calls, Streaming Splits, <div>)
// =============================================================================
static int test_model_output_parser() {
    const std::string framed =
        "<|message_model|><|content_thinking|>Step 1: check weather.<|end_message|>"
        "<|message_model|><|content_text|>Calling tool now.<|end_message|>"
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"args\":{\"city\":\"Tokyo\",\"unit\":\"c\"},\"name\":\"get_weather\"}<|end_message|>"
        "<|message_model|>bash<|content_invoke_tool_text|>ls -la<|end_message|>"
        "<|content_model_end_sampling|>";

    // 2a. Byte-by-byte streaming feed (worst-case chunk splitting across every control tag!)
    {
        ModelOutputParser p(42, "call_");
        std::string stream_think, stream_text;
        std::vector<ParsedToolCall> stream_tools;
        p.on_thinking = [&](const std::string& s) { stream_think += s; };
        p.on_text = [&](const std::string& s) { stream_text += s; };
        p.on_tool_call = [&](const ParsedToolCall& tc) { stream_tools.push_back(tc); };

        for (char c : framed) {
            p.feed(std::string(1, c));
        }
        p.finish();

        CHECK(stream_think == "Step 1: check weather.");
        CHECK(p.full_thinking() == "Step 1: check weather.");
        CHECK(stream_text == "Calling tool now.");
        CHECK(p.full_text() == "Calling tool now.");
        CHECK(stream_tools.size() == 2);
        CHECK(stream_tools[0].id == "call_42_0");
        CHECK(stream_tools[0].name == "get_weather");
        CHECK(stream_tools[0].arguments_json == "{\"city\":\"Tokyo\",\"unit\":\"c\"}");
        CHECK(stream_tools[1].id == "call_42_1");
        CHECK(stream_tools[1].name == "bash");
        CHECK(stream_tools[1].arguments_json == "{\"input\":\"ls -la\"}");
    }

    // 2b. Unframed HTML/XML starting with '<' (e.g. <div>hello</div>) MUST NOT be dropped on flush!
    {
        ModelOutputParser p(7, "toolu_");
        p.feed("<div");
        p.feed(" class=\"box\">Hi</div>");
        p.finish();
        CHECK(p.full_text() == "<div class=\"box\">Hi</div>");
        CHECK(p.full_thinking().empty());
        CHECK(p.tool_calls().empty());
    }

    // 2c. Short unframed "<a>" flushed immediately in SEEK_HEADER must be preserved
    {
        ModelOutputParser p(8, "call_");
        p.feed("<a>");
        p.finish();
        CHECK(p.full_text() == "<a>");
    }

    // 2d. Truncated partial control tag "<|end_mess" at EOF is dropped cleanly (never leaked!)
    {
        ModelOutputParser p(9, "call_");
        p.feed("<|content_text|>Hello world<|end_mess");
        p.finish();
        CHECK(p.full_text() == "Hello world");
    }

    // 2e. Literal non-control <|custom|> inside code/text is preserved verbatim
    {
        ModelOutputParser p(10, "call_");
        p.feed("<|content_text|>Use <|custom_token|> here.<|end_message|>");
        p.finish();
        CHECK(p.full_text() == "Use <|custom_token|> here.");
    }

    std::printf("[PASS] test_model_output_parser (byte-by-byte tags, tools, unframed <div>, literal <|custom|> OK)\n");
    return 0;
}

// =============================================================================
// 3. Stop Sequences, Sampling (top_k, min_p, penalties), Chunked Pipelining & Anthropic
// =============================================================================
static int test_stop_sequences_and_chunked_pipelining() {
    // 3a. Earliest stop sequence & matched-string tracking
    {
        const std::string text = "1, 2, 3, STOP_B, 4, STOP_A";
        size_t pos = std::string::npos;
        std::string matched;
        CHECK(find_stop_sequence_match(text, 0, {"", "STOP_A", "STOP_B"}, pos, matched));
        CHECK(pos == 9);
        CHECK(matched == "STOP_B");

        // Starting past STOP_B finds STOP_A
        CHECK(find_stop_sequence_match(text, 15, {"STOP_A", "STOP_B"}, pos, matched));
        CHECK(pos == 20);
        CHECK(matched == "STOP_A");

        // No match
        CHECK(!find_stop_sequence_match(text, 0, {"NONE"}, pos, matched));
        CHECK(pos == std::string::npos && matched.empty());
    }

    // 3b. decode_chunked_body_consumed pipelining (two back-to-back chunked bodies in one buffer!)
    {
        const std::string req1 = "5;ext=1\r\nHello\r\n6\r\n World\r\n0\r\n\r\n";
        const std::string req2 = "4\r\nNext\r\n0\r\nX-Trailer: yes\r\n\r\nPOST /v1/models HTTP/1.1\r\n";
        std::string rx = req1 + req2;

        std::string body1, body2;
        size_t consumed1 = 0, consumed2 = 0;
        CHECK(decode_chunked_body_consumed(rx, body1, 1024, &consumed1));
        CHECK(body1 == "Hello World");
        CHECK(consumed1 == req1.size());
        rx.erase(0, consumed1);

        CHECK(decode_chunked_body_consumed(rx, body2, 1024, &consumed2));
        CHECK(body2 == "Next");
        rx.erase(0, consumed2);
        CHECK(rx == "POST /v1/models HTTP/1.1\r\n");

        // Incomplete chunk returns false
        std::string tmp;
        CHECK(!decode_chunked_body_consumed("5\r\nHel", tmp, 1024, &consumed1));
        // Overflow rejected
        CHECK(!decode_chunked_body_consumed("10\r\n0123456789abcdef\r\n0\r\n\r\n", tmp, 8, &consumed1));
    }

    // 3c. Anthropic compaction block history truncation & "prompt is too long" formatting
    {
        const std::string msgs_json = R"JSON([
            {"role":"user","content":"Old turn 1"},
            {"role":"assistant","content":[{"type":"compaction","content":"Summary 1"}]},
            {"role":"user","content":"Middle turn"},
            {"role":"assistant","content":[{"type":"compaction","content":"Summary 2"}]},
            {"role":"user","content":"Current turn"}
        ])JSON";
        JsonParser jp{msgs_json, 0};
        JsonVal arr;
        CHECK(jp.parse_val(arr) && arr.type == JsonVal::J_ARR);
        // Must drop everything before the LAST compaction message (index 3)
        CHECK(find_anthropic_compaction_start(arr) == 3);

        const std::string plain_json = R"JSON([{"role":"user","content":"hi"},{"role":"assistant","content":"ok"}])JSON";
        JsonParser jp2{plain_json, 0};
        JsonVal arr2;
        CHECK(jp2.parse_val(arr2));
        CHECK(find_anthropic_compaction_start(arr2) == 0);

        CHECK(format_anthropic_prompt_too_long(240014, 156560) ==
              "prompt is too long: 240014 tokens > 156560 maximum");
    }

    std::printf("[PASS] test_stop_sequences_and_chunked_pipelining\n");
    return 0;
}

static int test_sampling_top_k_min_p_and_penalties() {
    const float logits[6] = {5.0f, 4.0f, 3.0f, 1.0f, 0.0f, -2.0f};

    // 1. top_k = 2 keeps ONLY indices 0 and 1
    {
        SamplingParams sp{};
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        sp.top_k = 2;
        std::vector<float> p;
        compute_sampling_probs(logits, 6, sp, p);
        CHECK(p[0] > 0.0f && p[1] > 0.0f);
        CHECK(p[2] == 0.0f && p[3] == 0.0f && p[4] == 0.0f && p[5] == 0.0f);
        CHECK(std::fabs((p[0] + p[1]) - 1.0f) < 1e-5f);
    }

    // 2. min_p = 0.2: exp(5-5)=1.0, exp(4-5)=0.3679 >= 0.2 (keep), exp(3-5)=0.1353 < 0.2 (drop!)
    {
        SamplingParams sp{};
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        sp.min_p = 0.2f;
        std::vector<float> p;
        compute_sampling_probs(logits, 6, sp, p);
        CHECK(p[0] > 0.0f && p[1] > 0.0f);
        CHECK(p[2] == 0.0f && p[3] == 0.0f && p[4] == 0.0f && p[5] == 0.0f);
    }

    // 3. repetition_penalty: divides positive logits (>0) and multiplies negative logits (<0)
    {
        const float l2[3] = {4.0f, 3.0f, -1.0f};
        SamplingParams sp{};
        sp.temperature = 0.0f;  // greedy after penalty!
        sp.repetition_penalty = 2.0f;
        std::unordered_map<int32_t, int> counts = {{0, 1}, {2, 1}};
        // Token 0: 4.0 / 2.0 = 2.0 < Token 1 (3.0) -> argmax flips from 0 to 1!
        CHECK(sample_logits_host(l2, 3, sp, 1, &counts) == 1);

        // Also check negative logit penalty in isolation: -1.0 * 2.0 = -2.0 lowers prob of token 2 vs unpenalized
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        std::unordered_map<int32_t, int> counts_neg = {{2, 1}};
        std::vector<float> p_no, p_rep;
        SamplingParams sp_no = sp;
        sp_no.repetition_penalty = 1.0f;
        compute_sampling_probs(l2, 3, sp_no, p_no, &counts_neg);
        compute_sampling_probs(l2, 3, sp, p_rep, &counts_neg);
        CHECK(p_rep[2] < p_no[2] * 0.5f);
    }

    // 4. presence_penalty & frequency_penalty
    {
        const float l3[3] = {5.0f, 4.5f, 4.0f};
        SamplingParams sp{};
        sp.temperature = 0.0f;
        sp.presence_penalty = 0.4f;
        sp.frequency_penalty = 0.5f;
        // Token 0 seen 3 times: 5.0 - 0.4 - 1.5 = 3.1
        // Token 1 seen 1 time:  4.5 - 0.4 - 0.5 = 3.6
        // Token 2 unseen:       4.0 -> MUST win!
        std::unordered_map<int32_t, int> counts = {{0, 3}, {1, 1}};
        CHECK(sample_logits_host(l3, 3, sp, 7, &counts) == 2);
    }

    // 5. Fixed seed determinism across identical calls
    {
        SamplingParams sp{};
        sp.temperature = 0.8f;
        sp.top_p = 0.95f;
        sp.top_k = 4;
        sp.min_p = 0.05f;
        sp.seed = 123456789ULL;
        const int32_t t1 = sample_logits_host(logits, 6, sp, 17);
        const int32_t t2 = sample_logits_host(logits, 6, sp, 17);
        CHECK(t1 == t2);
        CHECK(t1 >= 0 && t1 < 4);
    }

    // 6. Non-finite top_p / temperature guard (NaN must never crash or pick out-of-range!)
    {
        const float l_nan[4] = {1.0f, 9.0f, 2.0f, 3.0f};
        SamplingParams sp_nan_t{};
        sp_nan_t.temperature = std::nanf("");
        CHECK(sample_logits_host(l_nan, 4, sp_nan_t, 1) == 1);

        SamplingParams sp_nan_p{};
        sp_nan_p.temperature = 0.7f;
        sp_nan_p.top_p = std::nanf("");
        const int32_t tok = sample_logits_host(l_nan, 4, sp_nan_p, 2);
        CHECK(tok >= 0 && tok < 4);
    }

    std::printf("[PASS] test_sampling_top_k_min_p_and_penalties\n");
    return 0;
}

// =============================================================================
// 4. AppSettings (ink4060.config.json) Roundtrip (incl. Unicode/Chinese dir!)
// =============================================================================
static int test_app_settings_roundtrip() {
    const fs::path tmp_dir = make_temp_dir("cfg_\xE9\x85\x8D\xE7\xBD\xAE\xE4\xB8\xAD\xE6\x96\x87");
    const fs::path cfg_path = tmp_dir / "ink4060.config.json";
    const std::string cfg_utf8 = path_to_utf8_str(cfg_path);

    AppSettings in{};
    in.port = 18089;
    in.allow_lan = true;
    in.api_key = "sk-local-\"quote\"\\slash-99";
    std::string err;
    CHECK(save_app_settings_file(cfg_utf8, in, &err));

    AppSettings out{};
    CHECK(load_app_settings_file(cfg_utf8, out, &err));
    CHECK(out.port == 18089);
    CHECK(out.allow_lan == true);
    CHECK(out.api_key == in.api_key);

    // Out-of-range port (e.g. 80 or 99999) leaves default port intact
    {
        std::ofstream ofs(cfg_path, std::ios::binary | std::ios::trunc);
        ofs << "{\"port\": 80, \"allow_lan\": false, \"api_key\": \"\"}\n";
    }
    AppSettings clamped{};
    clamped.port = 18088;
    CHECK(load_app_settings_file(cfg_utf8, clamped, &err));
    CHECK(clamped.port == 18088);
    CHECK(clamped.allow_lan == false);
    CHECK(clamped.api_key.empty());

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    std::printf("[PASS] test_app_settings_roundtrip (incl. Unicode path)\n");
    return 0;
}

// =============================================================================
// 5. Prefix-Dedup RequestLogStore (Dedup, Blobs/Images, Cap + Pinned Safety,
//    JSONL-Cap Survival, Parent-Eviction Re-Anchor, LogJsonCursor, Escaped Key Redaction)
// =============================================================================
static int test_request_log_store_comprehensive() {
    const fs::path log_dir = make_temp_dir("logs_\xE6\x97\xA5\xE5\xBF\x97\xE4\xB8\xAD\xE6\x96\x87");
    const std::string log_dir_utf8 = path_to_utf8_str(log_dir);
    std::string err;

    const std::string msg_sys = R"({"role":"system","content":"You are a coding assistant."})";
    const std::string msg_u1  = R"({"role":"user","content":"Write a hash function."})";
    const std::string msg_a1  = R"({"role":"assistant","content":"Here is FNV-1a."})";
    const std::string msg_u2  = R"({"role":"user","content":"Now add unit tests."})";

    // Fake minimal PNG header + payload bytes
    const uint8_t png_bytes[] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3, 4, 5, 6, 7, 8};

    std::string img_name_1;
    const std::string secret_key = "sk-local-\"quote\"\\slash-99";
    const std::string secret_key_esc = json_escape_str(secret_key);
    {
        RequestLogStore store;
        CHECK(store.init(log_dir_utf8, 10ULL * 1024 * 1024, &err));
        store.set_redacted_api_key(secret_key);

        // 5a. Image content-addressed dedup + path traversal rejection
        img_name_1 = store.save_image(png_bytes, sizeof(png_bytes), "image/png");
        const std::string img_name_2 = store.save_image(png_bytes, sizeof(png_bytes), "image/png");
        CHECK(!img_name_1.empty() && img_name_1 == img_name_2);
        CHECK(img_name_1.size() > 4 && img_name_1.substr(img_name_1.size() - 4) == ".png");

        std::vector<uint8_t> read_img;
        std::string mime;
        CHECK(store.read_image_file(img_name_1, read_img, mime));
        CHECK(mime == "image/png" && read_img.size() == sizeof(png_bytes));
        CHECK(std::memcmp(read_img.data(), png_bytes, sizeof(png_bytes)) == 0);
        // Reject path traversal
        CHECK(!store.read_image_file("../requests.jsonl", read_img, mime));
        CHECK(!store.read_image_file("..\\requests.jsonl", read_img, mime));

        // 5b. Turn 1 + Turn 2 multi-turn prefix_ref + delta_messages + blob dedup
        LoggedRequestInput r1{};
        r1.id = "req_turn1";
        r1.protocol = "openai";
        r1.endpoint = "/v1/chat/completions";
        r1.model = "ink4060-inkling-2-mini";
        r1.http_status = 200;
        r1.finish_reason = "stop";
        r1.canonical_messages_json = {msg_sys, msg_u1};
        r1.response_thinking = "Thinking about FNV-1a";
        r1.response_content = "Here is FNV-1a.";
        r1.image_files = {img_name_1};
        r1.prompt_tokens = 20;
        r1.completion_tokens = 10;
        store.log_request(r1);
        const size_t blobs_after_t1 = store.stats().blob_count;

        LoggedRequestInput r2{};
        r2.id = "req_turn2";
        r2.protocol = "openai";
        r2.endpoint = "/v1/chat/completions";
        r2.model = "ink4060-inkling-2-mini";
        r2.http_status = 200;
        r2.finish_reason = "stop";
        r2.canonical_messages_json = {msg_sys, msg_u1, msg_a1, msg_u2};
        r2.response_content = "Added tests.";
        r2.prompt_tokens = 40;
        r2.cached_tokens = 20;
        r2.completion_tokens = 8;
        store.log_request(r2);
        // Shared msg_sys & msg_u1 must NOT create duplicate blobs!
        CHECK(store.stats().blob_count == blobs_after_t1 + 3);  // msg_a1 + msg_u2 + response_content
        CHECK(store.stats().image_count == 1);

        std::string detail2;
        CHECK(store.get_detail_json("req_turn2", detail2));
        JsonParser jp{detail2, 0};
        JsonVal d2;
        CHECK(jp.parse_val(d2) && d2.type == JsonVal::J_OBJ);
        CHECK(d2.get("prefix_ref") && d2.get("prefix_ref")->str == "req_turn1");
        CHECK(d2.get("prefix_len") && static_cast<int>(d2.get("prefix_len")->num) == 2);
        CHECK(d2.get("messages") && d2.get("messages")->arr.size() == 4);
        CHECK(d2.get("messages")->arr[0].get("role")->str == "system");
        CHECK(d2.get("messages")->arr[3].get("content")->str == "Now add unit tests.");

        // 5c. JSON-key poison + raw & JSON-escaped API key redaction check (key has " and \!)
        LoggedRequestInput r_poison{};
        r_poison.id = "req_poison";
        r_poison.protocol = "anthropic";
        r_poison.endpoint = "/v1/messages";
        r_poison.model = "ink4060-inkling-2-mini";
        r_poison.http_status = 200;
        r_poison.finish_reason = "end_turn";
        r_poison.canonical_messages_json = {
            "{\"role\":\"user\",\"content\":\"Try " + secret_key_esc + " and \\\"status\\\":999\"}"
        };
        r_poison.tools_json = "[{\"name\":\"auth\",\"description\":\"uses " + secret_key_esc + "\"}]";
        r_poison.response_content = "Echo: \"status\":999,\"prefix_ref\":\"POISON\",\"delta_messages\":[\"bad\"] key=" + secret_key;
        r_poison.response_tool_calls.push_back(LoggedToolCall{"call_1", "auth", "{\"token\":\"" + secret_key_esc + "\"}"});
        r_poison.error = "debug token " + secret_key;
        store.log_request(r_poison);

        // Neither raw nor JSON-escaped API key may EVER appear in any file under log_dir!
        CHECK(!folder_contains_substring(log_dir, secret_key));
        CHECK(!folder_contains_substring(log_dir, secret_key_esc));
        CHECK(folder_contains_substring(log_dir, "[REDACTED]"));
    }

    // 5d. Inject a JSONL line using REAL schema keys containing \uXXXX (ASCII + CJK + UTF-16 surrogate pair emoji) and reopen!
    {
        std::ofstream ofs(log_dir / "requests.jsonl", std::ios::binary | std::ios::app);
        ofs << "{\"id\":\"req_unicode\",\"ts_ms\":1700000000000,\"protocol\":\"openai\","
               "\"endpoint\":\"/v1/chat/completions\",\"model\":\"m\",\"stream\":false,\"status\":201,"
               "\"finish_reason\":\"stop\",\"error\":\"\",\"prefix_ref\":\"\",\"prefix_len\":0,"
               "\"total_messages\":0,\"delta_messages\":[\"\\u0061\\u0062\"],\"tools_blob\":\"\",\"image_files\":[],"
               "\"resp_thinking_blob\":\"\",\"resp_content_blob\":\"\",\"resp_tools_blob\":\"\","
               "\"preview\":\"Hi \\u0041\\u4e2d\\ud83d\\ude80 \\\"status\\\":999\","
               "\"prompt_tokens\":1,\"cached_tokens\":0,\"completion_tokens\":1,"
               "\"prompt_ms\":1.0,\"predicted_ms\":1.0,\"prefill_tps\":1.0,\"decode_tps\":1.0,"
               "\"draft_proposed\":0,\"draft_accepted\":0}\n";
    }

    // Rehydrate fresh RequestLogStore from disk (UTF-8 Chinese dir!)
    {
        RequestLogStore rehyd;
        CHECK(rehyd.init(log_dir_utf8, 10ULL * 1024 * 1024, &err));
        CHECK(rehyd.stats().entry_count == 4);

        // Multi-turn prefix_ref still reconstructs identically after restart
        std::string detail2;
        CHECK(rehyd.get_detail_json("req_turn2", detail2));
        JsonParser jp{detail2, 0};
        JsonVal d2;
        CHECK(jp.parse_val(d2));
        CHECK(d2.get("messages")->arr.size() == 4);
        CHECK(d2.get("prefix_ref")->str == "req_turn1");

        // Poison entry status=200 & prefix_ref="" NOT corrupted by JSON-key substrings!
        std::string dp_str;
        CHECK(rehyd.get_detail_json("req_poison", dp_str));
        JsonParser jp_p{dp_str, 0};
        JsonVal dp;
        CHECK(jp_p.parse_val(dp));
        CHECK(static_cast<int>(dp.get("status")->num) == 200);
        CHECK(dp.get("prefix_ref")->str.empty());

        // \uXXXX escape line decoded cleanly (U+0041='A', U+4E2D='ZH', U+1F680='ROCKET')
        const std::string recent = rehyd.list_recent_json(10);
        CHECK(recent.find("Hi A\xE4\xB8\xAD\xF0\x9F\x9A\x80") != std::string::npos);
        CHECK(recent.find("\"status\":201") != std::string::npos);
    }

    // 5e. Strict cap pruning + REAL parent-evicted child re-anchoring + pinned_images_ concurrent safety!
    const fs::path cap_dir = make_temp_dir("logs_cap");
    const std::string cap_dir_utf8 = path_to_utf8_str(cap_dir);
    {
        RequestLogStore cap_store;
        constexpr uint64_t kCap = 10ULL * 1024;  // 10 KiB strict cap
        CHECK(cap_store.init(cap_dir_utf8, kCap, &err));

        // Save an in-flight image BEFORE logging its request (simulates concurrent request in flight!)
        std::vector<uint8_t> inflight_img(2048, 0x7E);
        inflight_img[0] = 0x89; inflight_img[1] = 'P'; inflight_img[2] = 'N'; inflight_img[3] = 'G';
        const std::string pinned_fname = cap_store.save_image(inflight_img.data(), inflight_img.size(), "image/png");
        CHECK(!pinned_fname.empty());

        // Turn 0 (parent) has a shared msg_0 (~1.2 KiB) + large unique response (~3.2 KiB).
        // Turn 1 (child) references Turn 0 via prefix_ref="parent_0" + small tail.
        // Turns 2 & 3 add ~4.5 KiB each -> forces parent_0 to be ACTUALLY EVICTED while child_1 survives & re-anchors!
        const std::string shared_m0 = "{\"role\":\"user\",\"content\":\"" + std::string(1200, 'S') + "\"}";
        {
            LoggedRequestInput p0{};
            p0.id = "parent_0";
            p0.protocol = "openai";
            p0.endpoint = "/v1/chat/completions";
            p0.model = "m";
            p0.http_status = 200;
            p0.finish_reason = "stop";
            p0.canonical_messages_json = {shared_m0};
            p0.response_content = std::string(3200, 'P');
            cap_store.log_request(p0);
        }
        {
            LoggedRequestInput c1{};
            c1.id = "child_1";
            c1.protocol = "openai";
            c1.endpoint = "/v1/chat/completions";
            c1.model = "m";
            c1.http_status = 200;
            c1.finish_reason = "stop";
            c1.canonical_messages_json = {shared_m0, R"({"role":"user","content":"child_tail"})"};
            c1.response_content = "child_ok";
            cap_store.log_request(c1);
            std::string dc;
            CHECK(cap_store.get_detail_json("child_1", dc));
            CHECK(dc.find("\"prefix_ref\":\"parent_0\"") != std::string::npos);
        }
        {
            LoggedRequestInput f2{};
            f2.id = "filler_2";
            f2.protocol = "openai";
            f2.endpoint = "/v1/chat/completions";
            f2.model = "m";
            f2.http_status = 200;
            f2.finish_reason = "stop";
            f2.canonical_messages_json = {"{\"role\":\"user\",\"content\":\"" + std::string(3600, 'F') + "\"}"};
            f2.response_content = "ok_2";
            cap_store.log_request(f2);
        }

        // Strict disk cap enforced!
        const uint64_t used = folder_disk_bytes(cap_dir);
        CHECK(used <= kCap);

        // parent_0 MUST have been evicted, while child_1 survived and re-anchored its shared_m0 cleanly!
        std::string dp0, dc1;
        CHECK(!cap_store.get_detail_json("parent_0", dp0));
        CHECK(cap_store.get_detail_json("child_1", dc1));
        JsonParser jpc{dc1, 0};
        JsonVal vc1;
        CHECK(jpc.parse_val(vc1));
        CHECK(vc1.get("prefix_ref")->str.empty());
        CHECK(vc1.get("messages")->arr.size() == 2);
        CHECK(vc1.get("messages")->arr[0].get("content")->str == std::string(1200, 'S'));
        CHECK(vc1.get("messages")->arr[1].get("content")->str == "child_tail");

        // Pinned in-flight image MUST still exist on disk (not prematurely deleted by GC!)
        std::vector<uint8_t> check_pin;
        std::string pmime;
        CHECK(cap_store.read_image_file(pinned_fname, check_pin, pmime));
        CHECK(check_pin.size() == inflight_img.size());
    }

    // 5f. JSONL-dominated cap enforcement MUST NOT wipe all surviving entries when requests.jsonl crosses cap!
    const fs::path jcap_dir = make_temp_dir("logs_jsonl_cap");
    const std::string jcap_dir_utf8 = path_to_utf8_str(jcap_dir);
    {
        RequestLogStore jstore;
        constexpr uint64_t kJsonlCap = 4096;
        CHECK(jstore.init(jcap_dir_utf8, kJsonlCap, &err));
        const std::string shared_msg = R"({"role":"user","content":"hi"})";
        for (int i = 0; i < 12; ++i) {
            LoggedRequestInput in{};
            in.id = "j_" + std::to_string(i);
            in.protocol = "openai";
            in.endpoint = "/v1/chat/completions";
            in.model = "ink4060-inkling-2-mini";
            in.http_status = 200;
            in.finish_reason = "stop";
            in.canonical_messages_json = {shared_msg};
            in.response_content = "ok";
            jstore.log_request(in);
            // Every single step must stay <= cap AND keep >= 5 newest entries once >= 5 have been logged!
            CHECK(folder_disk_bytes(jcap_dir) <= kJsonlCap);
            if (i >= 5) {
                CHECK(jstore.stats().entry_count >= 5);
            }
        }
        std::string dj11;
        CHECK(jstore.get_detail_json("j_11", dj11));
        CHECK(dj11.find("\"content\":\"ok\"") != std::string::npos);
    }

    std::error_code ec;
    fs::remove_all(log_dir, ec);
    fs::remove_all(cap_dir, ec);
    fs::remove_all(jcap_dir, ec);
    std::printf("[PASS] test_request_log_store_comprehensive (Unicode, prefix_ref, parent-evict re-anchor, JSONL-cap, pinned_images_, LogJsonCursor, escaped-key redaction OK)\n");
    return 0;
}

static uint32_t ipv4(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return (static_cast<uint32_t>(a) << 24) |
           (static_cast<uint32_t>(b) << 16) |
           (static_cast<uint32_t>(c) << 8) |
           static_cast<uint32_t>(d);
}

static int test_mgmt_peer_access_control() {
    // Loopback is always allowed regardless of allow_lan.
    CHECK(is_mgmt_peer_allowed(ipv4(127, 0, 0, 1), false));
    CHECK(is_mgmt_peer_allowed(ipv4(127, 0, 0, 1), true));

    // Tailscale CGNAT range 100.64.0.0/10: allowed ONLY when allow_lan == true.
    CHECK(!is_mgmt_peer_allowed(ipv4(100, 64, 0, 1), false));
    CHECK(!is_mgmt_peer_allowed(ipv4(100, 100, 100, 100), false));
    CHECK(!is_mgmt_peer_allowed(ipv4(100, 127, 255, 254), false));
    CHECK(is_mgmt_peer_allowed(ipv4(100, 64, 0, 1), true));
    CHECK(is_mgmt_peer_allowed(ipv4(100, 100, 100, 100), true));
    CHECK(is_mgmt_peer_allowed(ipv4(100, 127, 255, 254), true));
    CHECK(!is_mgmt_peer_allowed(ipv4(100, 63, 255, 255), true));
    CHECK(!is_mgmt_peer_allowed(ipv4(100, 128, 0, 1), true));

    // RFC1918 LAN and link-local: allowed ONLY when allow_lan == true.
    CHECK(!is_mgmt_peer_allowed(ipv4(10, 0, 0, 1), false));
    CHECK(!is_mgmt_peer_allowed(ipv4(172, 16, 0, 1), false));
    CHECK(!is_mgmt_peer_allowed(ipv4(172, 31, 255, 254), false));
    CHECK(!is_mgmt_peer_allowed(ipv4(192, 168, 1, 5), false));
    CHECK(!is_mgmt_peer_allowed(ipv4(169, 254, 1, 1), false));
    CHECK(is_mgmt_peer_allowed(ipv4(10, 0, 0, 1), true));
    CHECK(is_mgmt_peer_allowed(ipv4(172, 16, 0, 1), true));
    CHECK(is_mgmt_peer_allowed(ipv4(172, 31, 255, 254), true));
    CHECK(is_mgmt_peer_allowed(ipv4(192, 168, 1, 5), true));
    CHECK(is_mgmt_peer_allowed(ipv4(169, 254, 1, 1), true));
    CHECK(!is_mgmt_peer_allowed(ipv4(172, 15, 0, 1), true));
    CHECK(!is_mgmt_peer_allowed(ipv4(172, 32, 0, 1), true));
    CHECK(!is_mgmt_peer_allowed(ipv4(192, 169, 0, 1), true));

    // Public internet IPs must never be allowed on Management UI.
    CHECK(!is_mgmt_peer_allowed(ipv4(8, 8, 8, 8), false));
    CHECK(!is_mgmt_peer_allowed(ipv4(8, 8, 8, 8), true));
    CHECK(!is_mgmt_peer_allowed(ipv4(1, 1, 1, 1), true));

    std::printf("[PASS] test_mgmt_peer_access_control (loopback, RFC1918 LAN, Tailscale 100.64/10, public deny)\n");
    return 0;
}

int main() {
    if (test_vision_cpu_helpers() != 0) return 1;
    if (test_model_output_parser() != 0) return 1;
    if (test_stop_sequences_and_chunked_pipelining() != 0) return 1;
    if (test_sampling_top_k_min_p_and_penalties() != 0) return 1;
    if (test_app_settings_roundtrip() != 0) return 1;
    if (test_request_log_store_comprehensive() != 0) return 1;
    if (test_mgmt_peer_access_control() != 0) return 1;
    std::printf("\nALL VISION-CPU / PROTOCOLS / PARSER / SAMPLING / REQUEST-LOG / CONFIG TESTS PASSED!\n");
    return 0;
}
