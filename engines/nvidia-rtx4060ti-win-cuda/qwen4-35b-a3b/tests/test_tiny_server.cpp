// GPU tests of the HTTP server on the synthetic tiny model (tests/tiny_model.hpp). No production model.
//
// The test writes the tiny model to the temp directory, starts qwen4_cuda_server.exe as a child process on a free
// loopback port, sends requests, and stops the server with a console break event (the server then goes through its
// normal shutdown path and returns 0, so a line-coverage collector that follows child processes gets its data).
// One server process runs at a time.
//
//   test_tiny_server [path of qwen4_cuda_server.exe] [scenario]
//     path      default: the file beside this executable
//     scenario  smoke (default): start, status, chat requests, 4 requests at a time, clean stop
//               policy: the same request script on three servers (new serving policy, old serving policy, slot
//                       park): checkpoints (root, milestone, tail), tail replacement, late probe, shortest-first
//                       prefill, PLE lookahead, MTP tail fill, park hits, trace file, status counters
//               decode: sampling, thinking budget, stop strings, streaming, client disconnect, request queue,
//                       server without MTP, SSD prefix cache, late probe without free KV pages, checkpoint kind
//                       change, eviction of checkpoints and parked slots
//
// Text equality between two servers is checked only where the two runs have the same prefill chunk layout (the
// prefill result depends on the layout in the last bits). The other cases are printed ("layout differs").
//
// Windows only (the engine is a Windows engine); on other systems the test does nothing and passes.

#include "tiny_model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

namespace fs = std::filesystem;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("[FAIL] %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
// Check of two integer values; prints both when they differ.
#define CHECK_EQ(a, b) do { const long long va_ = static_cast<long long>(a); const long long vb_ = static_cast<long long>(b); \
    if (va_ != vb_) { std::printf("[FAIL] %s:%d %s == %s (%lld != %lld)\n", __FILE__, __LINE__, #a, #b, va_, vb_); ++g_fail; } } while (0)

// ------------------------------------------------------------------------------------------------------------------
// HTTP client
// ------------------------------------------------------------------------------------------------------------------
struct HttpReply {
    int status = 0;        // 0 = no connection or no reply
    std::string body;
};

static SOCKET connect_loopback(int port, int timeout_ms) {
    SOCKET s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) return s;
    DWORD tmo = static_cast<DWORD>(timeout_ms);
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tmo), sizeof(tmo));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tmo), sizeof(tmo));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<u_short>(port));
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
        closesocket(s);
        return INVALID_SOCKET;
    }
    return s;
}

static bool send_request(SOCKET s, const std::string& method, const std::string& path, const std::string& body) {
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (!body.empty()) {
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n" + body;
    size_t sent = 0;
    while (sent < req.size()) {
        const int n = ::send(s, req.data() + sent, static_cast<int>(req.size() - sent), 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

// One request on a new connection. The server closes the connection after the reply.
static HttpReply http(int port, const std::string& method, const std::string& path, const std::string& body,
                      int timeout_ms = 120000) {
    HttpReply r;
    SOCKET s = connect_loopback(port, timeout_ms);
    if (s == INVALID_SOCKET) return r;
    send_request(s, method, path, body);
    std::string raw;
    char buf[8192];
    while (true) {
        const int n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        // A reply with Content-Length is complete when the body has that length (the server can keep the socket open).
        const size_t he = raw.find("\r\n\r\n");
        if (he != std::string::npos) {
            size_t cl = raw.find("Content-Length:");
            if (cl == std::string::npos) cl = raw.find("content-length:");
            if (cl != std::string::npos && cl < he) {
                const size_t want = static_cast<size_t>(std::atoll(raw.c_str() + cl + 15));
                if (raw.size() >= he + 4 + want) break;
            } else if (raw.find("data: [DONE]") != std::string::npos) {
                break;
            }
        }
    }
    closesocket(s);
    if (raw.size() >= 12 && raw.compare(0, 5, "HTTP/") == 0) r.status = std::atoi(raw.c_str() + 9);
    const size_t he = raw.find("\r\n\r\n");
    if (he != std::string::npos) r.body = raw.substr(he + 4);
    return r;
}

// Reads from the socket until the text has `needle`. False: the connection ended or the time is over.
static bool recv_until(SOCKET s, const char* needle) {
    std::string raw;
    char buf[4096];
    while (raw.find(needle) == std::string::npos) {
        const int n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
    }
    return true;
}

// Closes the connection with a reset (no orderly shutdown): the next send of the server fails.
static void reset_close(SOCKET s) {
    linger lg{1, 0};
    setsockopt(s, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&lg), sizeof(lg));
    closesocket(s);
}

// ------------------------------------------------------------------------------------------------------------------
// Small JSON text helpers (the server writes compact JSON with a fixed key order)
// ------------------------------------------------------------------------------------------------------------------
static std::string json_unescape(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '\\' || i + 1 >= s.size()) { out += s[i]; continue; }
        const char c = s[++i];
        if (c == 'n') out += '\n';
        else if (c == 'r') out += '\r';
        else if (c == 't') out += '\t';
        else if (c == 'b') out += '\b';
        else if (c == 'f') out += '\f';
        else if (c == 'u' && i + 4 < s.size()) {
            const unsigned v = static_cast<unsigned>(std::strtoul(s.substr(i + 1, 4).c_str(), nullptr, 16));
            i += 4;
            if (v < 0x80) out += static_cast<char>(v);
            else if (v < 0x800) { out += static_cast<char>(0xC0 | (v >> 6)); out += static_cast<char>(0x80 | (v & 0x3F)); }
            else { out += static_cast<char>(0xE0 | (v >> 12)); out += static_cast<char>(0x80 | ((v >> 6) & 0x3F)); out += static_cast<char>(0x80 | (v & 0x3F)); }
        } else out += c;
    }
    return out;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    char tmp[8];
    for (const char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c < 0x20) { std::snprintf(tmp, sizeof(tmp), "\\u%04x", c); out += tmp; }
        else out += ch;
    }
    return out;
}

// True if the text has "key":"..."; the value (escapes resolved) goes to *out.
static bool json_find_str(const std::string& j, const std::string& key, std::string* out) {
    const std::string k = "\"" + key + "\":\"";
    const size_t p = j.find(k);
    if (p == std::string::npos) return false;
    size_t e = p + k.size();
    while (e < j.size() && j[e] != '"') e += (j[e] == '\\') ? 2 : 1;
    if (out) *out = json_unescape(j.substr(p + k.size(), e - (p + k.size())));
    return true;
}

// Value of the first "key":"..." string of a JSON text, or an empty string.
static std::string json_str(const std::string& j, const std::string& key) {
    std::string v;
    json_find_str(j, key, &v);
    return v;
}

// Value of the first "key":<integer> of a JSON text, or -1.
static long long json_int(const std::string& j, const std::string& key) {
    const std::string k = "\"" + key + "\":";
    const size_t p = j.find(k);
    if (p == std::string::npos) return -1;
    return std::atoll(j.c_str() + p + k.size());
}

static double json_num(const std::string& j, const std::string& key) {
    const std::string k = "\"" + key + "\":";
    const size_t p = j.find(k);
    if (p == std::string::npos) return -1.0;
    return std::atof(j.c_str() + p + k.size());
}

// Text of the object "name":{...} of the status JSON (these objects have no inner objects).
static std::string json_section(const std::string& j, const std::string& name) {
    const std::string k = "\"" + name + "\":{";
    const size_t p = j.find(k);
    if (p == std::string::npos) return {};
    const size_t e = j.find('}', p);
    return j.substr(p, e == std::string::npos ? std::string::npos : e - p + 1);
}

static long long st_int(const std::string& status_body, const std::string& sect, const std::string& key) {
    return json_int(json_section(status_body, sect), key);
}

// ------------------------------------------------------------------------------------------------------------------
// Requests and replies
// ------------------------------------------------------------------------------------------------------------------
struct Msg {
    std::string role;
    std::string content;
};

// Body of a chat request. `extra` is a list of JSON members without the braces (for example "\"temperature\":0").
static std::string chat_json(const std::vector<Msg>& msgs, int max_tokens, const std::string& extra = "\"temperature\":0") {
    std::string b = "{\"model\":\"tiny\",\"messages\":[";
    for (size_t i = 0; i < msgs.size(); ++i) {
        if (i) b += ",";
        b += "{\"role\":\"" + msgs[i].role + "\",\"content\":\"" + json_escape(msgs[i].content) + "\"}";
    }
    b += "],\"max_tokens\":" + std::to_string(max_tokens);
    if (!extra.empty()) b += "," + extra;
    return b + "}";
}

static std::string completion_json(const std::string& prompt, int max_tokens, const std::string& extra = "\"temperature\":0") {
    std::string b = "{\"prompt\":\"" + json_escape(prompt) + "\",\"max_tokens\":" + std::to_string(max_tokens);
    if (!extra.empty()) b += "," + extra;
    return b + "}";
}

// The smoke test body (kept from the first version of this test).
static std::string chat_body(const std::string& user, int max_tokens, bool stream) {
    return chat_json({{"system", "you are a test"}, {"user", user}}, max_tokens,
                     std::string("\"temperature\":0") + (stream ? ",\"stream\":true" : ""));
}

struct Res {
    int status = 0;
    long long id = -1;           // request id of the server (the number in "chatcmpl-<id>" / "cmpl-<id>")
    long long prompt = -1;
    long long completion = -1;
    long long cached = -1;
    bool has_reasoning = false;
    std::string content;         // chat: message content; completion: text
    std::string reasoning;
    std::string finish;
    std::string body;
};

static Res parse_reply(const HttpReply& h) {
    Res r;
    r.status = h.status;
    r.body = h.body;
    const std::string id = json_str(h.body, "id");
    const size_t dash = id.rfind('-');
    if (dash != std::string::npos) r.id = std::atoll(id.c_str() + dash + 1);
    r.prompt = json_int(h.body, "prompt_tokens");
    r.completion = json_int(h.body, "completion_tokens");
    r.cached = json_int(h.body, "cached_tokens");
    if (!json_find_str(h.body, "content", &r.content)) json_find_str(h.body, "text", &r.content);
    r.has_reasoning = json_find_str(h.body, "reasoning_content", &r.reasoning);
    r.finish = json_str(h.body, "finish_reason");
    return r;
}

static Res post_chat(int port, const std::vector<Msg>& msgs, int max_tokens, const std::string& extra = "\"temperature\":0") {
    return parse_reply(http(port, "POST", "/v1/chat/completions", chat_json(msgs, max_tokens, extra)));
}

static Res post_completion(int port, const std::string& prompt, int max_tokens, const std::string& extra = "\"temperature\":0") {
    return parse_reply(http(port, "POST", "/v1/completions", completion_json(prompt, max_tokens, extra)));
}

// A streaming reply (server-sent events) put together again.
struct StreamOut {
    int status = 0;
    int data_lines = 0;
    bool done = false;
    long long id = -1;
    long long usage_prompt = -1;
    long long usage_completion = -1;
    std::string content;
    std::string reasoning;
    std::string finish;
};

static StreamOut parse_sse(const HttpReply& h) {
    StreamOut o;
    o.status = h.status;
    size_t pos = 0;
    while (pos < h.body.size()) {
        size_t e = h.body.find('\n', pos);
        if (e == std::string::npos) e = h.body.size();
        const std::string line = h.body.substr(pos, e - pos);
        pos = e + 1;
        if (line.compare(0, 6, "data: ") != 0) continue;
        if (line.compare(6, 6, "[DONE]") == 0) { o.done = true; continue; }
        ++o.data_lines;
        if (o.id < 0) {
            const std::string id = json_str(line, "id");
            const size_t dash = id.rfind('-');
            if (dash != std::string::npos) o.id = std::atoll(id.c_str() + dash + 1);
        }
        if (line.find("\"usage\":{") != std::string::npos) {
            o.usage_prompt = json_int(line, "prompt_tokens");
            o.usage_completion = json_int(line, "completion_tokens");
            continue;
        }
        std::string v;
        if (json_find_str(line, "content", &v)) o.content += v;
        if (json_find_str(line, "reasoning_content", &v)) o.reasoning += v;
        if (json_find_str(line, "text", &v)) o.content += v;
        if (json_find_str(line, "finish_reason", &v)) o.finish = v;
    }
    return o;
}

// Deterministic lower-case text: n words of 3 letters ('a'..'v', all such words are one token after a space).
static std::string words(uint64_t seed, int n) {
    std::string s;
    s.reserve(static_cast<size_t>(n) * 4);
    uint64_t x = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    for (int i = 0; i < n; ++i) {
        if (i) s += ' ';
        for (int k = 0; k < 3; ++k) {
            x = x * 6364136223846793005ULL + 1442695040888963407ULL;
            s += static_cast<char>('a' + static_cast<int>((x >> 33) % 22));
        }
    }
    return s;
}

// Tokens that 100 words of words() add to a prompt (measured on the server by calibrate()).
static long long g_per100 = 200;
static int nwords(int tokens) { return static_cast<int>(static_cast<long long>(tokens) * 100 / g_per100); }

// ------------------------------------------------------------------------------------------------------------------
// Server child process
// ------------------------------------------------------------------------------------------------------------------
static int free_port() {
    for (int tries = 0; tries < 16; ++tries) {
        SOCKET s = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = 0;
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        int port = 0;
        if (::bind(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) {
            int len = sizeof(a);
            if (getsockname(s, reinterpret_cast<sockaddr*>(&a), &len) == 0) port = ntohs(a.sin_port);
        }
        closesocket(s);
        // Not a port that a server of this engine commonly listens on.
        if (port > 1024 && port != 18080 && port != 18089) return port;
    }
    return 0;
}

static std::string read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

using EnvList = std::vector<std::pair<std::string, std::string>>;

struct Server {
    PROCESS_INFORMATION pi{};
    HANDLE hlog = INVALID_HANDLE_VALUE;
    int port = 0;
    fs::path log_path;
    bool running = false;
    double ready_s = 0.0;

    bool alive() const { return running && WaitForSingleObject(pi.hProcess, 0) == WAIT_TIMEOUT; }

    // Starts the server on a free loopback port and waits for /health. When another process took the port between
    // the port search and the bind of the server, the start is done again with another port.
    bool start(const fs::path& exe, const fs::path& model_dir, const std::wstring& args, const EnvList& env,
               const fs::path& log) {
        log_path = log;
        for (const auto& e : env) _putenv_s(e.first.c_str(), e.second.c_str());
        _putenv_s("QWEN4_PLE_RAM_MIB", "16");
        bool ready = false;
        for (int attempt = 0; attempt < 3 && !ready; ++attempt) {
            port = free_port();
            if (port == 0) break;
            SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
            hlog = CreateFileW(log_path.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                               CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            std::wstring cmd = L"\"" + exe.wstring() + L"\" --model \"" + model_dir.wstring() +
                               L"\" --host 127.0.0.1 --port " + std::to_wstring(port) + L" " + args;
            STARTUPINFOW si{};
            si.cb = sizeof(si);
            si.dwFlags = STARTF_USESTDHANDLES;
            si.hStdOutput = hlog;
            si.hStdError = hlog;
            si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
            const auto t0 = std::chrono::steady_clock::now();
            if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi)) {
                std::printf("[FAIL] CreateProcess: %lu\n", GetLastError());
                CloseHandle(hlog);
                hlog = INVALID_HANDLE_VALUE;
                break;
            }
            running = true;
            for (int i = 0; i < 900 && alive(); ++i) {
                if (http(port, "GET", "/health", "", 2000).status == 200) { ready = true; break; }
                Sleep(100);
            }
            ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!ready) {
                const bool port_busy = read_file(log_path).find("bind() failed") != std::string::npos;
                kill();
                if (!port_busy) break;
                std::printf("[server] port %d was taken, new start\n", port);
            }
        }
        for (const auto& e : env) _putenv_s(e.first.c_str(), "");
        std::printf("[server] port %d ready=%d after %.1f s\n", port, ready ? 1 : 0, ready_s);
        return ready;
    }

    void kill() {
        if (!running) return;
        if (alive()) TerminateProcess(pi.hProcess, 99);
        WaitForSingleObject(pi.hProcess, 10000);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        CloseHandle(hlog);
        hlog = INVALID_HANDLE_VALUE;
        running = false;
    }

    // Stop with a console break event to the process group of the server. Returns the exit code.
    DWORD stop() {
        if (!running) return 999;
        if (alive()) {
            CHECK(GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pi.dwProcessId) != 0);
            const bool stopped = (WaitForSingleObject(pi.hProcess, 60000) == WAIT_OBJECT_0);
            CHECK(stopped);
            if (!stopped) {
                TerminateProcess(pi.hProcess, 99);
                WaitForSingleObject(pi.hProcess, 10000);
            }
        }
        DWORD rc = 999;
        GetExitCodeProcess(pi.hProcess, &rc);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        CloseHandle(hlog);
        hlog = INVALID_HANDLE_VALUE;
        running = false;
        std::printf("[server] exit code %lu\n", rc);
        return rc;
    }

    // Stop, then the checks of a clean exit. Returns the log text.
    std::string stop_checked() {
        const DWORD rc = stop();
        CHECK_EQ(rc, 0);
        const std::string log = read_file(log_path);
        CHECK(log.find("Shutdown complete") != std::string::npos);
        if (rc != 0) std::printf("---- server log (tail) ----\n%s\n----\n", log.substr(log.size() > 3000 ? log.size() - 3000 : 0).c_str());
        return log;
    }
};

static std::string get_status(int port) { return http(port, "GET", "/api/status", "").body; }

// Waits until the status shows no request in a slot. The status keeps the count of the last admission until the
// scheduler has made one idle loop, so a test that will wait for "one active request" calls this first.
static bool wait_no_active(int port) {
    for (int i = 0; i < 5000; ++i) {
        if (json_int(get_status(port), "active_requests") == 0) return true;
        Sleep(1);
    }
    return false;
}

// Waits until the server has at least n requests in its slots.
static bool wait_active(int port, int n) {
    for (int i = 0; i < 5000; ++i) {
        if (json_int(get_status(port), "active_requests") >= n) return true;
        Sleep(1);
    }
    return false;
}

// Waits until no request is in a slot or in the queue, then gives the status (after one more refresh period of
// the scheduler, so that all counters are those of the idle state).
static std::string wait_idle(int port) {
    for (int i = 0; i < 6000; ++i) {
        const std::string st = get_status(port);
        if (json_int(st, "active_requests") == 0 && json_int(st, "queued_requests") == 0 &&
            json_int(st, "total_requests") == json_int(st, "completed_requests") + json_int(st, "failed_requests")) {
            Sleep(250);
            return get_status(port);
        }
        Sleep(10);
    }
    std::printf("[FAIL] server did not become idle\n");
    ++g_fail;
    return get_status(port);
}

// One line of the trace file of the server (--trace-file / QWEN4_SRV_TRACE).
struct TraceLine {
    long long id = -1, slot = -1, ok = -1, prompt = -1, cached = -1, reuse = -1, gen = -1, chunks = -1;
    long long prefill_tokens = -1, ckpts = -1, parked = -1, rounds = -1;
    long long cand_lcp = -1, cand_hist = -1, cand_prompt = -1;
    double admit_at_ms = -1, prefill_done_at_ms = -1, total_ms = -1;
    std::string finish;
    std::string raw;
    size_t order = 0;   // line number in the file: the order in which the requests ended
};

// Measures g_per100 with two requests of one token. False: the value is not plausible.
static bool calibrate(int port) {
    const Res cal1 = post_chat(port, {{"user", words(901, 100)}}, 1, "\"temperature\":0");
    const Res cal2 = post_chat(port, {{"user", words(902, 200)}}, 1, "\"temperature\":0");
    CHECK_EQ(cal1.status, 200);
    CHECK_EQ(cal2.status, 200);
    const long long per100 = cal2.prompt - cal1.prompt;
    std::printf("[calibrate] tokens for 100 words: %lld\n", per100);
    CHECK(per100 >= 100 && per100 <= 400);
    if (per100 < 100 || per100 > 400) return false;
    g_per100 = per100;
    return true;
}

static std::vector<TraceLine> read_trace(const fs::path& p) {
    std::vector<TraceLine> out;
    std::ifstream f(p, std::ios::binary);
    std::string line;
    while (std::getline(f, line)) {
        if (line.size() < 2 || line[0] != '{') continue;
        TraceLine t;
        t.id = json_int(line, "id");
        t.slot = json_int(line, "slot");
        t.ok = json_int(line, "ok");
        t.finish = json_str(line, "finish");
        t.prompt = json_int(line, "prompt");
        t.cached = json_int(line, "cached");
        t.reuse = json_int(line, "reuse");
        t.gen = json_int(line, "gen");
        t.chunks = json_int(line, "chunks");
        t.prefill_tokens = json_int(line, "prefill_tokens");
        t.ckpts = json_int(line, "ckpts");
        t.parked = json_int(line, "parked");
        t.rounds = json_int(line, "rounds");
        t.cand_lcp = json_int(line, "park_cand_lcp");
        t.cand_hist = json_int(line, "park_cand_hist");
        t.cand_prompt = json_int(line, "park_cand_prompt");
        t.admit_at_ms = json_num(line, "admit_at_ms");
        t.prefill_done_at_ms = json_num(line, "prefill_done_at_ms");
        t.total_ms = json_num(line, "total_ms");
        t.raw = line;
        t.order = out.size();
        out.push_back(t);
    }
    return out;
}

static const TraceLine* trace_of(const std::vector<TraceLine>& tr, long long id) {
    for (const auto& t : tr) if (t.id == id) return &t;
    return nullptr;
}

// The trace file and the status counters are two views of the same events: their sums must agree.
static void check_trace_against_status(const std::vector<TraceLine>& tr, const std::string& st) {
    long long chunks = 0, ptoks = 0, ckpts = 0, park_hits = 0, park_reused = 0, late = 0, parked = 0;
    long long prompt = 0, cached = 0, gen = 0, n_ok = 0, n_fail = 0;
    for (const auto& t : tr) {
        chunks += t.chunks;
        ptoks += t.prefill_tokens;
        ckpts += t.ckpts;
        prompt += t.prompt;
        cached += t.cached;
        gen += t.gen;
        if (t.reuse == 2) { ++park_hits; park_reused += t.cached; }
        if (t.reuse == 3) ++late;
        if (t.parked == 1) ++parked;
        if (t.ok == 1) {
            ++n_ok;
            // A request that ended without error has its whole prompt in the slot: reused part + prefilled part.
            CHECK_EQ(t.cached + t.prefill_tokens, t.prompt);
        } else {
            ++n_fail;
        }
        CHECK(t.slot >= 0 && t.slot < 4);
        CHECK(t.total_ms >= 0.0 && t.admit_at_ms >= 0.0);
    }
    CHECK_EQ(n_ok, json_int(st, "completed_requests"));
    CHECK_EQ(n_fail, json_int(st, "failed_requests"));
    CHECK_EQ(chunks, st_int(st, "sched", "prefill_chunks"));
    CHECK_EQ(ptoks, st_int(st, "sched", "prefill_tokens"));
    CHECK_EQ(ckpts, st_int(st, "sched", "checkpoints"));
    CHECK_EQ(park_hits, st_int(st, "sched", "park_hits"));
    CHECK_EQ(park_reused, st_int(st, "sched", "park_reused_tokens"));
    CHECK_EQ(late, st_int(st, "sched", "late_probe_hits"));
    CHECK_EQ(parked, st_int(st, "sched", "park_stores"));
    CHECK_EQ(prompt, st_int(st, "perf", "total_prompt_tokens"));
    CHECK_EQ(cached, st_int(st, "perf", "total_reused_tokens"));
    CHECK_EQ(gen, st_int(st, "perf", "total_generated_tokens"));
    // The slot state after a decode round always has the tokens that the server counted.
    CHECK_EQ(st_int(st, "sched", "park_state_mismatch"), 0);
    CHECK_EQ(st_int(st, "perf", "fork_faults"), 0);
}

// ------------------------------------------------------------------------------------------------------------------
// Scenario "smoke"
// ------------------------------------------------------------------------------------------------------------------
static const char* const kUsers[4] = {"hello world, this is a test", "the quick brown fox jumps over the lazy dog",
                                      "count from one to ten and stop", "write a short poem about rain"};

static void run_smoke(const fs::path& server_exe, const fs::path& dir) {
    const fs::path model_dir = dir / "model";
    std::string err;
    qwen4::tiny::TinyModelInfo info;
    if (!qwen4::tiny::write_tiny_model(model_dir, qwen4::tiny::TinyModelOptions{}, &err, &info)) {
        std::printf("[FAIL] generator: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    Server srv;
    const bool ready = srv.start(server_exe, model_dir, L"--max-slots 4 --kv-tokens 8192 --prefix-ram-mib 64", {}, dir / "server.log");
    CHECK(ready);
    const int port = srv.port;
    if (ready) {
        // ---- status and model list ----
        HttpReply st = http(port, "GET", "/api/status", "");
        CHECK(st.status == 200);
        CHECK(json_str(st.body, "status") == "ok");
        CHECK(json_int(st.body, "max_slots") == 4);
        CHECK(json_int(st.body, "capacity_tokens") == 8192);
        HttpReply models = http(port, "GET", "/v1/models", "");
        CHECK(models.status == 200 && models.body.find("\"object\":\"list\"") != std::string::npos);

        // ---- one chat request; the same request again gives the same text (greedy) ----
        HttpReply c1 = http(port, "POST", "/v1/chat/completions", chat_body(kUsers[0], 24, false));
        std::printf("[chat] status=%d body=%.300s\n", c1.status, c1.body.c_str());
        CHECK(c1.status == 200);
        CHECK(c1.body.find("\"object\":\"chat.completion\"") != std::string::npos);
        const long long n1 = json_int(c1.body, "completion_tokens");
        CHECK(n1 >= 1 && n1 <= 24);
        CHECK(json_int(c1.body, "prompt_tokens") > 8);
        const std::string fr = json_str(c1.body, "finish_reason");
        CHECK(fr == "length" || fr == "stop");
        HttpReply c2 = http(port, "POST", "/v1/chat/completions", chat_body(kUsers[0], 24, false));
        CHECK(c2.status == 200);
        CHECK(json_str(c2.body, "content") == json_str(c1.body, "content"));
        CHECK(json_int(c2.body, "completion_tokens") == n1);

        // ---- streaming ----
        HttpReply s1 = http(port, "POST", "/v1/chat/completions", chat_body(kUsers[1], 16, true));
        CHECK(s1.status == 200);
        CHECK(s1.body.find("data: {") != std::string::npos);
        CHECK(s1.body.find("data: [DONE]") != std::string::npos);

        // ---- 4 requests at the same time, then each one alone: the same text ----
        HttpReply par[4], seq[4];
        {
            std::vector<std::thread> th;
            for (int i = 0; i < 4; ++i) {
                th.emplace_back([&, i]() { par[i] = http(port, "POST", "/v1/chat/completions", chat_body(kUsers[i], 24, false)); });
            }
            for (auto& t : th) t.join();
        }
        for (int i = 0; i < 4; ++i) {
            seq[i] = http(port, "POST", "/v1/chat/completions", chat_body(kUsers[i], 24, false));
            CHECK(par[i].status == 200);
            CHECK(seq[i].status == 200);
            const bool same = json_str(par[i].body, "content") == json_str(seq[i].body, "content");
            std::printf("[4 at a time] request %d tokens=%lld %s\n", i, json_int(par[i].body, "completion_tokens"),
                        same ? "= alone" : "DIFFERENT from alone");
            CHECK(same);
        }
        CHECK(json_str(par[0].body, "content") == json_str(c1.body, "content"));

        // ---- text completion, unknown path, bad JSON ----
        HttpReply t1 = http(port, "POST", "/v1/completions", "{\"prompt\":\"once upon a time\",\"max_tokens\":8,\"temperature\":0}");
        CHECK(t1.status == 200);
        CHECK(t1.body.find("\"object\":\"text_completion\"") != std::string::npos);
        CHECK(http(port, "GET", "/no/such/path", "").status == 404);
        CHECK(http(port, "POST", "/v1/chat/completions", "{not json").status == 400);
        CHECK(http(port, "POST", "/v1/chat/completions", "{\"messages\":[]}").status == 400);

        st = http(port, "GET", "/api/status", "");
        std::printf("[status] %.600s\n", st.body.c_str());
        CHECK(json_int(st.body, "failed_requests") == 0);
        CHECK(json_int(st.body, "completed_requests") == 12);
        CHECK(json_int(st.body, "active_requests") == 0);
    }
    srv.stop_checked();
}

// ------------------------------------------------------------------------------------------------------------------
// Scenario "policy": one request script on three servers
// ------------------------------------------------------------------------------------------------------------------
enum class Policy { kNew, kOld, kPark };

struct ScriptResult {
    std::vector<std::string> names;       // in request order
    std::map<std::string, Res> res;
    std::string status;                   // idle status at the end
    std::vector<TraceLine> trace;
    long long header_tokens = 0;          // tokens of the assistant header at the end of a chat prompt
    void add(const std::string& name, const Res& r) {
        names.push_back(name);
        res[name] = r;
    }
};

static const int kConvs = 5;
static const int kParallel = 6;

static ScriptResult run_policy_script(int port, Policy pol, const fs::path& trace_path) {
    ScriptResult out;
    const bool is_old = (pol == Policy::kOld);
    auto ok = [&](const std::string& name, const Res& r) {
        out.add(name, r);
        if (r.status != 200) std::printf("[FAIL] request %s: status %d body %.200s\n", name.c_str(), r.status, r.body.c_str());
        CHECK_EQ(r.status, 200);
    };

    // ---- tokens for each word of words(): two requests of different length (no trace check for these two) ----
    if (!calibrate(port)) return out;
    const std::string st_cal = wait_idle(port);

    // ---- G1: a cold prompt of more than 16,384 tokens between two message ends: root, milestone, tail ----
    const std::string sys_g = words(11, nwords(120));
    const std::string user_g = words(12, nwords(16384 + 600));
    const Res g1 = post_chat(port, {{"system", sys_g}, {"user", user_g}, {"assistant", "OK"}, {"user", "next " + words(13, 4)}}, 8);
    ok("g1", g1);
    CHECK_EQ(g1.cached, 0);
    CHECK(g1.prompt > 16384 + 600);
    const std::string st_g1 = wait_idle(port);
    // ---- G2: the same first two messages, then another text: starts at the milestone ----
    const Res g2 = post_chat(port, {{"system", sys_g}, {"user", user_g}, {"assistant", "NO"}, {"user", "why " + words(14, 4)}}, 8);
    ok("g2", g2);
    CHECK(g2.cached > 16384 && g2.cached < g1.prompt);

    // ---- late probe: A and B have the same long system prompt. B comes while A prefills its first chunks. ----
    const std::string sys_l = words(21, nwords(6400));
    Res late_a, late_b;
    {
        CHECK(wait_no_active(port));
        std::thread ta([&]() { late_a = post_chat(port, {{"system", sys_l}, {"user", "aa"}}, 4); });
        CHECK(wait_active(port, 1));
        late_b = post_chat(port, {{"system", sys_l}, {"user", words(22, 12)}}, 4);
        ta.join();
    }
    ok("late_a", late_a);
    ok("late_b", late_b);
    CHECK_EQ(late_a.cached, 0);
    if (is_old) {
        CHECK_EQ(late_b.cached, 0);
    } else {
        // B was admitted cold and got the root checkpoint of A before its first chunk.
        CHECK(late_b.cached > 6400 && late_b.cached < late_a.prompt);
    }
    // B again, alone: the same prefix is restored at admission. The text is the same.
    const Res late_b2 = post_chat(port, {{"system", sys_l}, {"user", words(22, 12)}}, 4);
    ok("late_b2", late_b2);
    CHECK(late_b2.cached > late_b.cached);
    CHECK(late_b2.content == late_b.content);
    CHECK_EQ(late_b2.completion, late_b.completion);

    // ---- shortest first: a short prompt comes while a long cold prompt prefills. One token each. ----
    Res srpt_long, srpt_short;
    {
        CHECK(wait_no_active(port));
        std::thread tl([&]() { srpt_long = post_chat(port, {{"system", words(31, nwords(5200))}, {"user", "bb"}}, 1); });
        CHECK(wait_active(port, 1));
        srpt_short = post_chat(port, {{"user", words(32, nwords(80))}}, 1);
        tl.join();
    }
    ok("srpt_long", srpt_long);
    ok("srpt_short", srpt_short);

    // ---- conversations of three turns; each turn has the reply of the turn before ----
    for (int c = 0; c < kConvs; ++c) {
        const std::string cs = std::to_string(c);
        std::vector<Msg> m = {{"system", words(100 + static_cast<uint64_t>(c), nwords(90))},
                              {"user", words(200 + static_cast<uint64_t>(c), 6)}};
        const Res t1 = post_chat(port, m, 48);
        ok("c" + cs + "t1", t1);
        m.push_back({"assistant", t1.content});
        m.push_back({"user", words(300 + static_cast<uint64_t>(c), 5)});
        const Res t2 = post_chat(port, m, 48);
        ok("c" + cs + "t2", t2);
        m.push_back({"assistant", t2.content});
        m.push_back({"user", words(400 + static_cast<uint64_t>(c), 5)});
        const Res t3 = post_chat(port, m, 48);
        ok("c" + cs + "t3", t3);
        std::printf("[policy] conv %d: t1 p=%lld g=%lld %s '%s' | t2 cached=%lld g=%lld | t3 cached=%lld g=%lld\n", c,
                    t1.prompt, t1.completion, t1.finish.c_str(), t1.content.c_str(), t2.cached, t2.completion,
                    t3.cached, t3.completion);
        CHECK_EQ(t1.cached, 0);
        CHECK(t2.cached >= t1.prompt - 16 && t3.cached >= t2.prompt - 16);
    }
    // ---- fork: conversation 0 goes on from its first reply with another user text ----
    {
        const Res& t1 = out.res["c0t1"];
        const Res fork = post_chat(port, {{"system", words(100, nwords(90))}, {"user", words(200, 6)},
                                          {"assistant", t1.content}, {"user", words(555, 5)}}, 48);
        ok("fork", fork);
        CHECK(fork.cached >= 32 && fork.cached < fork.prompt);
    }

    // ---- more requests than slots at the same time, then each one alone: the same text ----
    {
        Res par[kParallel];
        std::vector<std::vector<Msg>> pm;
        for (int i = 0; i < kParallel; ++i) {
            pm.push_back({{"system", words(600 + static_cast<uint64_t>(i), nwords(70))}, {"user", words(700 + static_cast<uint64_t>(i), 8)}});
        }
        std::vector<std::thread> th;
        for (int i = 0; i < kParallel; ++i) th.emplace_back([&, i]() { par[i] = post_chat(port, pm[static_cast<size_t>(i)], 32); });
        for (auto& t : th) t.join();
        for (int i = 0; i < kParallel; ++i) {
            ok("par" + std::to_string(i), par[i]);
            const Res alone = post_chat(port, pm[static_cast<size_t>(i)], 32);
            ok("seq" + std::to_string(i), alone);
            CHECK(alone.content == par[i].content);
            CHECK_EQ(alone.completion, par[i].completion);
            CHECK(alone.finish == par[i].finish);
            CHECK(alone.cached > 0);
        }
        // Streaming form of one of them: the parts give the same text; the usage part has the token counts.
        const HttpReply sh = http(port, "POST", "/v1/chat/completions",
                                  chat_json(pm[0], 32, "\"temperature\":0,\"stream\":true,\"stream_options\":{\"include_usage\":true}"));
        const StreamOut so = parse_sse(sh);
        CHECK_EQ(so.status, 200);
        CHECK(so.done);
        CHECK(so.content == par[0].content);
        CHECK(so.finish == par[0].finish);
        CHECK_EQ(so.usage_prompt, par[0].prompt);
        CHECK_EQ(so.usage_completion, par[0].completion);
    }

    out.status = wait_idle(port);
    out.trace = read_trace(trace_path);
    const std::string& st = out.status;
    const auto& tr = out.trace;
    std::printf("[policy] status sched: %s\n[policy] status perf: %s\n[policy] prefix: %s\n", json_section(st, "sched").c_str(),
                json_section(st, "perf").c_str(), json_section(st, "prefix_cache").c_str());

    // ---- status: the switches of this server ----
    CHECK_EQ(st_int(st, "sched", "park_slots"), pol == Policy::kPark ? 1 : 0);
    CHECK_EQ(st_int(st, "sched", "prefill_srpt"), is_old ? 0 : 1);
    CHECK_EQ(st_int(st, "sched", "ckpt_policy"), is_old ? 0 : 1);
    CHECK_EQ(st_int(st, "sched", "late_probe"), is_old ? 0 : 1);
    CHECK_EQ(json_int(st, "failed_requests"), 0);
    CHECK_EQ(json_int(st, "completed_requests"), static_cast<long long>(out.names.size()) + 3);  // + 2 calibration, 1 streaming
    CHECK_EQ(tr.size(), out.names.size() + 3);
    check_trace_against_status(tr, st);

    auto T = [&](const std::string& name) -> const TraceLine* {
        const TraceLine* t = trace_of(tr, out.res[name].id);
        if (!t) { std::printf("[FAIL] no trace line for %s\n", name.c_str()); ++g_fail; }
        return t;
    };
    // The reply and the trace line of each request have the same counts.
    for (const auto& name : out.names) {
        const Res& r = out.res[name];
        if (const TraceLine* t = T(name)) {
            CHECK_EQ(t->prompt, r.prompt);
            CHECK_EQ(t->cached, r.cached);
            CHECK_EQ(t->gen, r.completion);
            CHECK(t->finish == r.finish);
            CHECK_EQ(t->ok, 1);
        }
    }
    const TraceLine* tg1 = T("g1");
    const TraceLine* tg2 = T("g2");
    const TraceLine* tla = T("late_a");
    const TraceLine* tlb = T("late_b");
    const TraceLine* tsl = T("srpt_long");
    const TraceLine* tss = T("srpt_short");
    if (!tg1 || !tg2 || !tla || !tlb || !tsl || !tss) return out;

    // ---- checkpoints of the long prompt ----
    CHECK_EQ(tg1->reuse, 0);
    CHECK_EQ(tg1->ckpts, 3);                    // root, milestone, tail (old rule: first, milestone, last)
    CHECK_EQ(tg2->reuse, 1);
    CHECK_EQ(tg2->ckpts, is_old ? 2 : 1);       // new rule: a warm turn makes one checkpoint
    // ---- PLE lookahead and MTP tail fill, from the status right after G1 (the third request of the server) ----
    {
        const long long la_hits = st_int(st_g1, "perf", "ple_lookahead_hits") - st_int(st_cal, "perf", "ple_lookahead_hits");
        const long long la_miss = st_int(st_g1, "perf", "ple_lookahead_misses") - st_int(st_cal, "perf", "ple_lookahead_misses");
        const long long skipped = st_int(st_g1, "perf", "mtp_fill_skipped_tokens");
        std::printf("[policy] after g1: chunks=%lld lookahead hits=%lld misses=%lld mtp skipped=%lld\n", tg1->chunks, la_hits, la_miss, skipped);
        CHECK(tg1->chunks >= (pol == Policy::kPark ? 9 : 17));
        if (is_old) {
            // QWEN4_PLE_LOOKAHEAD=0 and QWEN4_MTP_FILL_ALL=1: no lookahead read, each prompt token gets its MTP KV.
            CHECK_EQ(la_hits, 0);
            CHECK_EQ(la_miss, 0);
            CHECK_EQ(skipped, 0);
        } else {
            // Each chunk of a prompt that prefills alone, but the first one, uses the lookahead read of the chunk
            // before. The last chunk is the assistant header (7 tokens): the runner makes no lookahead read for 8
            // tokens or less.
            CHECK_EQ(la_hits, tg1->chunks - 2);
            CHECK_EQ(la_miss, 0);
            CHECK(skipped > 8000);
        }
    }

    // ---- late probe ----
    CHECK_EQ(tla->reuse, 0);
    CHECK_EQ(tlb->reuse, is_old ? 0 : 3);
    CHECK_EQ(st_int(st, "sched", "late_probe_hits"), is_old ? 0 : 1);
    std::printf("[policy] late_a: %s\n[policy] late_b: %s\n", tla->raw.c_str(), tlb->raw.c_str());

    // ---- shortest first ----
    CHECK_EQ(tsl->reuse, 0);
    CHECK_EQ(tss->reuse, 0);
    CHECK_EQ(tsl->parked, 0);                   // a request that ends in its prefill is never parked
    CHECK_EQ(tss->parked, 0);
    std::printf("[policy] shortest first: long ended as number %zu, short as number %zu; srpt_picks=%lld aged_picks=%lld\n",
                tsl->order, tss->order, st_int(st, "sched", "srpt_picks"), st_int(st, "sched", "aged_picks"));
    if (is_old) {
        CHECK(tsl->order < tss->order);         // old rule: the lowest slot gets all its chunks first
        CHECK_EQ(st_int(st, "sched", "srpt_picks"), 0);
    } else {
        CHECK(tss->order < tsl->order);         // the short prompt does not wait for the long one
        if (pol == Policy::kNew) CHECK(st_int(st, "sched", "srpt_picks") >= 1);
    }
    CHECK_EQ(st_int(st, "sched", "aged_picks"), 0);   // no slot waited 5 s

    // ---- turns of the conversations ----
    long long park_hits_seen = 0;
    if (pol != Policy::kPark) {
        out.header_tokens = out.res["c0t1"].prompt - out.res["c0t2"].cached;
        CHECK(out.header_tokens >= 3 && out.header_tokens <= 12);
    }
    for (int c = 0; c < kConvs; ++c) {
        const std::string cs = std::to_string(c);
        const Res& t1 = out.res["c" + cs + "t1"];
        const Res& t2 = out.res["c" + cs + "t2"];
        const Res& t3 = out.res["c" + cs + "t3"];
        const TraceLine* x1 = T("c" + cs + "t1");
        const TraceLine* x2 = T("c" + cs + "t2");
        const TraceLine* x3 = T("c" + cs + "t3");
        if (!x1 || !x2 || !x3) continue;
        CHECK_EQ(x1->reuse, 0);
        CHECK_EQ(x1->ckpts, 2);                 // root (end of the system prompt) and tail
        const Res* prev = &t1;
        const Res* cur = &t2;
        for (const TraceLine* x : {x2, x3}) {
            if (x->reuse == 2) {
                // Park hit: the slot has the prompt of the turn before and all its reply tokens. It can also have
                // <|im_end|> and the line end after it, when the last decode round accepted them as draft tokens.
                ++park_hits_seen;
                CHECK(pol == Policy::kPark);
                CHECK(cur->cached >= prev->prompt + prev->completion && cur->cached <= prev->prompt + prev->completion + 2);
                CHECK_EQ(x->cand_lcp, cur->cached);
                CHECK_EQ(x->cand_hist, cur->cached);
                CHECK_EQ(x->cand_prompt, prev->prompt);
            } else {
                // Tail checkpoint of the turn before: its prompt without the assistant header.
                CHECK_EQ(x->reuse, 1);
                if (pol != Policy::kPark) CHECK_EQ(cur->cached, prev->prompt - out.header_tokens);
            }
            if (pol != Policy::kPark) CHECK_EQ(x->ckpts, is_old ? 2 : 1);
            prev = &t2;
            cur = &t3;
        }
    }
    const long long tail_repl = st_int(st, "sched", "prefix_tail_replacements");
    if (pol == Policy::kNew) {
        // Each second and third turn replaced the tail checkpoint of the turn before. Nothing else is a tail turn.
        CHECK_EQ(tail_repl, 2 * kConvs);
        CHECK_EQ(st_int(st, "sched", "park_hits"), 0);
        CHECK_EQ(st_int(st, "sched", "park_stores"), 0);
        CHECK_EQ(st_int(st, "sched", "parked_slots"), 0);
        CHECK_EQ(st_int(st, "sched", "prefix_ram_evictions"), 0);
    } else if (is_old) {
        CHECK_EQ(tail_repl, 0);                 // the old rule keeps all checkpoints
        CHECK_EQ(st_int(st, "sched", "park_stores"), 0);
    } else {
        CHECK(tail_repl >= 1);
        CHECK(park_hits_seen >= 1);
        CHECK_EQ(st_int(st, "sched", "park_hits"), park_hits_seen);
        CHECK(st_int(st, "sched", "park_stores") >= park_hits_seen);
        CHECK(st_int(st, "sched", "parked_slots") >= 1 && st_int(st, "sched", "parked_slots") <= 4);
        // All 4 slots get parked, so later requests take the slot with the oldest park.
        CHECK(st_int(st, "sched", "park_evictions") >= 1);
    }
    if (pol != Policy::kPark) {
        // Without park each request takes the lowest idle slot.
        for (const auto& name : out.names) {
            if (name.compare(0, 3, "par") == 0 || name == "late_b" || name == "srpt_short") continue;
            if (const TraceLine* t = T(name)) CHECK_EQ(t->slot, 0);
        }
        CHECK_EQ(tlb->slot, 1);
        CHECK_EQ(tss->slot, 1);
    }
    std::printf("[policy] single-graph drops=%lld suffix copies=%lld park hits=%lld\n", st_int(st, "sched", "single_graph_invalidations"),
                st_int(st, "sched", "suffix_sync_copies"), park_hits_seen);
    CHECK_EQ(st_int(st, "sched", "suffix_sync_copies"), 0);
    CHECK_EQ(out.header_tokens, pol == Policy::kPark ? 0 : 7);
    return out;
}

// Compares the script result of a server with the reference server. `exact` names have the same prefill chunk
// layout on both servers (see the head comment): text and token counts must be equal.
static void compare_scripts(const char* what, ScriptResult& ref, ScriptResult& other, const std::set<std::string>& layout_differs) {
    int same = 0, differ = 0;
    CHECK_EQ(ref.names.size(), other.names.size());
    for (const auto& name : ref.names) {
        if (!other.res.count(name)) continue;
        const Res& a = ref.res[name];
        const Res& b = other.res[name];
        const bool eq = (a.content == b.content && a.completion == b.completion && a.finish == b.finish);
        // A conversation turn has the reply of the turn before in its prompt: when that reply differs, the turn is
        // another request and cannot be compared.
        bool soft = false;
        for (const auto& p : layout_differs) if (name.find(p) != std::string::npos) soft = true;
        if (!soft) CHECK_EQ(a.prompt, b.prompt);
        if (eq) {
            ++same;
        } else if (soft) {
            ++differ;
            std::printf("[%s] %s: text differs (layout differs): '%s' / '%s'\n", what, name.c_str(), a.content.c_str(), b.content.c_str());
        } else {
            std::printf("[FAIL] [%s] %s: text differs: '%s' (%lld, %s) / '%s' (%lld, %s)\n", what, name.c_str(), a.content.c_str(),
                        a.completion, a.finish.c_str(), b.content.c_str(), b.completion, b.finish.c_str());
            ++g_fail;
        }
    }
    std::printf("[%s] %d requests with the same text, %d with another text (layout differs)\n", what, same, differ);
}

static void run_policy(const fs::path& server_exe, const fs::path& dir) {
    // Model for this scenario: the letters 'A'..'L' and <|im_end|> get the large output scale. So a turn ends
    // after some tokens ("stop"), and the reply text gives the same tokens when it comes back in the next prompt
    // (a single-byte token has no merge), which a park hit needs.
    const fs::path model_dir = dir / "model";
    qwen4::tiny::TinyModelOptions opt;
    const int im_end = opt.vocab_size - 276 + 2;
    opt.favoured_tokens = 0;
    for (int ch = 'A'; ch <= 'L'; ++ch) opt.extra_favoured_ids.push_back(ch);
    opt.extra_favoured_ids.push_back(im_end);
    std::string err;
    qwen4::tiny::TinyModelInfo info;
    if (!qwen4::tiny::write_tiny_model(model_dir, opt, &err, &info)) {
        std::printf("[FAIL] generator: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    CHECK_EQ(info.im_end_id, im_end);

    const std::wstring common = L"--max-slots 4 --kv-tokens 40960 --prefix-ram-mib 384 ";
    const EnvList chunk_env = {{"QWEN4_PREFILL_CHUNK", "128"}};
    ScriptResult r_new, r_old, r_park;

    // ---- server 1: the new serving policy, each switch given as an argument, trace file as an argument ----
    {
        const fs::path trace = dir / "trace_new.jsonl";
        Server srv;
        const bool ready = srv.start(server_exe, model_dir,
            common + L"--park-slots 0 --prefill-srpt 1 --ckpt-policy 1 --late-probe 1 --prefill-wide 0 --trace-file \"" + trace.wstring() + L"\"",
            chunk_env, dir / "server_new.log");
        CHECK(ready);
        if (ready) r_new = run_policy_script(srv.port, Policy::kNew, trace);
        const std::string log = srv.stop_checked();
        CHECK(log.find("Serving policy: park_slots=0 prefill_srpt=1 ckpt_policy=1 late_probe=1 trace=") != std::string::npos);
        CHECK(log.find("[PF-TRACE]") == std::string::npos);
    }
    // ---- server 2: the old behaviour of each switch; trace file, MTP fill, lookahead from the environment ----
    {
        const fs::path trace = dir / "trace_old.jsonl";
        EnvList env = chunk_env;
        env.push_back({"QWEN4_SRV_TRACE", trace.string()});
        env.push_back({"QWEN4_MTP_FILL_ALL", "1"});
        env.push_back({"QWEN4_PLE_LOOKAHEAD", "0"});
        env.push_back({"QWEN4_PREFILL_TRACE", "1"});
        Server srv;
        const bool ready = srv.start(server_exe, model_dir, common + L"--park-slots 0 --prefill-srpt 0 --ckpt-policy 0 --late-probe 0",
                                     env, dir / "server_old.log");
        CHECK(ready);
        if (ready) r_old = run_policy_script(srv.port, Policy::kOld, trace);
        const std::string log = srv.stop_checked();
        CHECK(log.find("Serving policy: park_slots=0 prefill_srpt=0 ckpt_policy=0 late_probe=0 trace=") != std::string::npos);
        // QWEN4_PREFILL_TRACE: one line for each chunk of the runner (128 tokens here).
        CHECK(log.find("[PF-TRACE] pos=0 T=128 ms=") != std::string::npos);
    }
    // ---- server 3: slot park, wide prefill chunks while no slot decodes ----
    {
        const fs::path trace = dir / "trace_park.jsonl";
        Server srv;
        const bool ready = srv.start(server_exe, model_dir, common + L"--park-slots 1 --prefill-wide 1 --trace-file \"" + trace.wstring() + L"\"",
                                     chunk_env, dir / "server_park.log");
        CHECK(ready);
        if (ready) r_park = run_policy_script(srv.port, Policy::kPark, trace);
        const std::string log = srv.stop_checked();
        CHECK(log.find("Serving policy: park_slots=1 prefill_srpt=1 ckpt_policy=1 late_probe=1 trace=") != std::string::npos);
    }

    if (!r_new.names.empty() && !r_old.names.empty()) {
        // Old rule: a warm turn makes its checkpoints at other positions, so its chunk layout differs.
        compare_scripts("new / old", r_new, r_old, {"g2", "t2", "t3", "fork"});
        // The old rule keeps the tail of turn 1, the new rule has replaced it: the fork starts at the root.
        CHECK(r_old.res["fork"].cached > r_new.res["fork"].cached);
        CHECK_EQ(r_old.res["g2"].cached, r_new.res["g2"].cached);
        CHECK_EQ(r_old.header_tokens, r_new.header_tokens);
        // Late probe gives B the same state that the cold prefill of B gives.
        CHECK(r_old.res["late_b"].content == r_new.res["late_b"].content);
    }
    if (!r_new.names.empty() && !r_park.names.empty()) {
        // Park hit: the state comes from decode steps and not from a prefill of the reply tokens.
        compare_scripts("new / park", r_new, r_park, {"t2", "t3"});
        CHECK_EQ(r_park.res["g2"].cached, r_new.res["g2"].cached);
        CHECK_EQ(r_park.res["late_b"].cached, r_new.res["late_b"].cached);
        // Without park the single-stream requests stay in slot 0. With park they are in different slots, so the
        // runner drops its single-stream graphs more often.
        const long long drops_new = st_int(r_new.status, "sched", "single_graph_invalidations");
        const long long drops_park = st_int(r_park.status, "sched", "single_graph_invalidations");
        CHECK(drops_new <= 8);
        CHECK(drops_park > drops_new);
    }

    // ---- server 4: slot park with a RAM budget of one checkpoint: a park hit whose older tail is gone ----
    // Turn 1 of a conversation parks its slot; the slot keeps the identity of its tail checkpoint. Another request
    // then pushes that checkpoint out of the RAM tier. Turn 2 is a park hit and stores a new tail: there is no
    // older tail to replace. The conversation is one that had a park hit for turn 2 on server 3.
    int conv = -1;
    for (int c = 0; c < kConvs && conv < 0; ++c) {
        const TraceLine* t = trace_of(r_park.trace, r_park.res["c" + std::to_string(c) + "t2"].id);
        if (t && t->reuse == 2) conv = c;
    }
    CHECK(conv >= 0);
    if (conv >= 0) {
        const std::string cs = std::to_string(conv);
        const fs::path trace = dir / "trace_small.jsonl";
        Server srv;
        const bool ready = srv.start(server_exe, model_dir,
            L"--max-slots 2 --kv-tokens 8192 --prefix-ram-mib 8 --park-slots 1 --trace-file \"" + trace.wstring() + L"\"",
            chunk_env, dir / "server_small.log");
        CHECK(ready);
        if (ready) {
            const int port = srv.port;
            std::vector<Msg> m = {{"system", words(100 + static_cast<uint64_t>(conv), nwords(90))},
                                  {"user", words(200 + static_cast<uint64_t>(conv), 6)}};
            const Res t1 = post_chat(port, m, 48);
            CHECK_EQ(t1.status, 200);
            CHECK(t1.content == r_park.res["c" + cs + "t1"].content);
            const Res other = post_chat(port, {{"system", words(950, nwords(90))}, {"user", words(951, 6)}}, 1);
            CHECK_EQ(other.status, 200);
            std::string st = wait_idle(port);
            CHECK_EQ(st_int(st, "prefix_cache", "entries"), 1);          // the tail of the other request
            CHECK_EQ(st_int(st, "sched", "prefix_ram_evictions"), 3);    // root 1, tail 1, root 2
            CHECK_EQ(st_int(st, "sched", "parked_slots"), 1);            // the other request ended in its prefill
            m.push_back({"assistant", t1.content});
            m.push_back({"user", words(300 + static_cast<uint64_t>(conv), 5)});
            const Res t2 = post_chat(port, m, 48);
            CHECK_EQ(t2.status, 200);
            CHECK_EQ(t2.cached, r_park.res["c" + cs + "t2"].cached);
            st = wait_idle(port);
            CHECK_EQ(st_int(st, "sched", "park_hits"), 1);
            CHECK_EQ(st_int(st, "sched", "park_reused_tokens"), t2.cached);
            CHECK_EQ(st_int(st, "sched", "prefix_tail_replacements"), 0);   // the tail of turn 1 was not there
            CHECK_EQ(st_int(st, "sched", "prefix_ram_evictions"), 4);
            CHECK_EQ(st_int(st, "prefix_cache", "entries"), 1);
            const std::vector<TraceLine> tr = read_trace(trace);
            check_trace_against_status(tr, st);
            if (const TraceLine* x = trace_of(tr, t2.id)) {
                CHECK_EQ(x->reuse, 2);
                CHECK_EQ(x->ckpts, 1);
            } else {
                CHECK(false);
            }
            if (t2.content != r_park.res["c" + cs + "t2"].content) {
                std::printf("[park, one checkpoint] turn 2 text differs: '%s' / '%s'\n", t2.content.c_str(), r_park.res["c" + cs + "t2"].content.c_str());
            }
        }
        srv.stop_checked();
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Scenario "decode"
// ------------------------------------------------------------------------------------------------------------------
struct DecodeRefs {
    Res greedy[4];
    Res thinking;
    std::string stop_text;      // a part of greedy[0].content
    std::string stop_expect;    // greedy[0].content before that part
    bool valid = false;
};

static const char* const kThinkExtra = "\"temperature\":0,\"enable_thinking\":true,\"max_thinking_tokens\":6";

// Requests that both decode servers (with MTP, without MTP) answer with the same text.
static void run_decode_common(int port, DecodeRefs& refs, const DecodeRefs* expect) {
    for (int i = 0; i < 4; ++i) {
        refs.greedy[i] = post_chat(port, {{"system", "you are a test"}, {"user", kUsers[i]}}, 24);
        CHECK_EQ(refs.greedy[i].status, 200);
        CHECK_EQ(refs.greedy[i].completion, 24);
        CHECK(refs.greedy[i].finish == "length");
        if (expect) CHECK(refs.greedy[i].content == expect->greedy[i].content);
    }
    // ---- thinking with a budget of 6 tokens: the server puts </think> after them, with one-token decode steps ----
    refs.thinking = post_chat(port, {{"user", kUsers[2]}}, 16, kThinkExtra);
    CHECK_EQ(refs.thinking.status, 200);
    CHECK(refs.thinking.has_reasoning && !refs.thinking.reasoning.empty());
    CHECK(!refs.thinking.content.empty());
    CHECK_EQ(refs.thinking.completion, 16);
    CHECK(refs.thinking.body.find("</think>") == std::string::npos);
    if (expect) {
        CHECK(refs.thinking.content == expect->thinking.content);
        CHECK(refs.thinking.reasoning == expect->thinking.reasoning);
    }
    // ---- stop strings: the text ends before the first one ----
    const std::string& full = refs.greedy[0].content;
    for (size_t p = 6; p + 3 < full.size() && refs.stop_text.empty(); ++p) {
        bool plain = true;
        for (size_t k = 0; k < 3; ++k) plain = plain && (full[p + k] >= 'a' && full[p + k] <= 'z');
        if (plain && full.find(full.substr(p, 3)) >= 4) refs.stop_text = full.substr(p, 3);
    }
    CHECK(!refs.stop_text.empty());
    if (!refs.stop_text.empty()) {
        refs.stop_expect = full.substr(0, full.find(refs.stop_text));
        const Res s1 = post_chat(port, {{"system", "you are a test"}, {"user", kUsers[0]}}, 24,
                                 "\"temperature\":0,\"stop\":[\"" + refs.stop_text + "\",\"no such text\",\"\"]");
        CHECK_EQ(s1.status, 200);
        CHECK(s1.finish == "stop");
        CHECK(s1.content == refs.stop_expect);
        const Res s2 = post_chat(port, {{"system", "you are a test"}, {"user", kUsers[0]}}, 24,
                                 "\"temperature\":0,\"stop\":\"" + refs.stop_text + "\"");
        CHECK(s2.finish == "stop");
        CHECK(s2.content == refs.stop_expect);
    }
    // ---- sampling: temperature and penalties; two at the same time ----
    const std::string samp = "\"temperature\":0.8,\"top_p\":0.9,\"top_k\":40,\"min_p\":0.01,\"seed\":7,"
                             "\"repetition_penalty\":1.1,\"presence_penalty\":0.1,\"frequency_penalty\":0.1";
    Res sa, sb, sc;
    {
        std::thread t1([&]() { sa = post_chat(port, {{"user", kUsers[1]}}, 20, samp); });
        std::thread t2([&]() { sb = post_chat(port, {{"user", kUsers[3]}}, 20, "\"temperature\":1.0"); });
        t1.join();
        t2.join();
    }
    sc = post_chat(port, {{"user", kUsers[1]}}, 12, "\"temperature\":0,\"repetition_penalty\":1.3");
    for (const Res* r : {&sa, &sb, &sc}) {
        CHECK_EQ(r->status, 200);
        CHECK(r->completion >= 1 && r->completion <= 20);
        CHECK(r->finish == "length" || r->finish == "stop");
        CHECK(r->finish != "length" || r->completion == (r == &sc ? 12 : 20));
    }
    // Thinking budget with sampling, beside a greedy one: the greedy one has the same text as alone.
    Res th_s, th_g;
    {
        std::thread t1([&]() { th_s = post_chat(port, {{"user", kUsers[0]}}, 12, "\"temperature\":0.7,\"enable_thinking\":true,\"max_thinking_tokens\":5"); });
        std::thread t2([&]() { th_g = post_chat(port, {{"user", kUsers[2]}}, 16, kThinkExtra); });
        t1.join();
        t2.join();
    }
    CHECK_EQ(th_s.status, 200);
    CHECK(th_s.has_reasoning);
    CHECK(th_g.content == refs.thinking.content);
    CHECK(th_g.reasoning == refs.thinking.reasoning);
    refs.valid = true;
}

// Server with MTP: environment switches, park, RAM budget of one checkpoint, age limit 0 for shortest-first.
static void run_decode_mtp(const fs::path& server_exe, const fs::path& model_dir, const fs::path& dir, DecodeRefs& refs) {
    const fs::path trace = dir / "trace_mtp.jsonl";
    const EnvList env = {{"QWEN4_PREFILL_CHUNK", "128"}, {"QWEN4_SRV_TRACE", trace.string()}, {"QWEN4_SRV_PARK", "1"},
                         {"QWEN4_SRV_SRPT", "1"}, {"QWEN4_SRV_CKPT_POLICY", "1"}, {"QWEN4_SRV_LATE_PROBE", "0"},
                         {"QWEN4_SRV_PREFILL_AGE_MS", "0"}};
    Server srv;
    const bool ready = srv.start(server_exe, model_dir, L"--max-slots 2 --kv-tokens 8192 --prefix-ram-mib 8", env, dir / "server_mtp.log");
    CHECK(ready);
    if (!ready) { srv.stop(); return; }
    const int port = srv.port;
    calibrate(port);
    run_decode_common(port, refs, nullptr);

    // ---- a greedy and a sampled request in the same decode rounds: the greedy text does not change ----
    {
        Res g, s;
        std::thread t1([&]() { g = post_chat(port, {{"system", "you are a test"}, {"user", kUsers[1]}}, 24); });
        std::thread t2([&]() { s = post_chat(port, {{"user", kUsers[2]}}, 24, "\"temperature\":0.9"); });
        t1.join();
        t2.join();
        CHECK_EQ(s.status, 200);
        CHECK(g.content == refs.greedy[1].content);
    }
    // ---- streaming: thinking parts and text parts give the text of the plain reply ----
    {
        const StreamOut so = parse_sse(http(port, "POST", "/v1/chat/completions",
                                            chat_json({{"user", kUsers[2]}}, 16, std::string(kThinkExtra) + ",\"stream\":true")));
        CHECK_EQ(so.status, 200);
        CHECK(so.done);
        CHECK(so.reasoning == refs.thinking.reasoning);
        CHECK(so.content == refs.thinking.content);
        CHECK(so.finish == "length");
    }
    // ---- text completion: plain, prompt as a list, streaming ----
    const std::string raw_prompt = "once upon a time there was " + words(41, 20);
    const Res tc = post_completion(port, raw_prompt, 12);
    CHECK_EQ(tc.status, 200);
    CHECK_EQ(tc.completion, 12);
    CHECK(tc.body.find("\"object\":\"text_completion\"") != std::string::npos);
    {
        const Res tl = parse_reply(http(port, "POST", "/v1/completions",
                                        "{\"prompt\":[\"" + raw_prompt + "\"],\"max_tokens\":12,\"temperature\":0}"));
        CHECK(tl.content == tc.content);
        const StreamOut so = parse_sse(http(port, "POST", "/v1/completions", completion_json(raw_prompt, 12, "\"temperature\":0,\"stream\":true")));
        CHECK(so.done);
        CHECK(so.content == tc.content);
    }
    // ---- tools in the request: the tool text is in the prompt ----
    {
        const Res plain = post_chat(port, {{"user", kUsers[3]}}, 4);
        const Res tools = parse_reply(http(port, "POST", "/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"" + std::string(kUsers[3]) + "\"}],\"max_tokens\":4,\"temperature\":0,"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_rain\",\"parameters\":{\"type\":\"object\","
            "\"properties\":{\"city\":{\"type\":\"string\"}}}}}]}"));
        CHECK_EQ(tools.status, 200);
        CHECK(tools.prompt > plain.prompt + 40);
    }
    // ---- requests that the server refuses, and the small GET / OPTIONS paths ----
    CHECK_EQ(http(port, "POST", "/v1/completions", "{\"max_tokens\":4}").status, 400);
    CHECK_EQ(http(port, "POST", "/v1/completions", "{\"prompt\":\"\"}").status, 400);
    CHECK_EQ(http(port, "POST", "/v1/chat/completions", "{\"messages\":\"text\"}").status, 400);
    CHECK_EQ(http(port, "POST", "/v1/chat/completions", "[1,2]").status, 400);
    CHECK_EQ(http(port, "POST", "/v1/chat/completions", "{\"messages\":[").status, 400);
    CHECK_EQ(http(port, "POST", "/v1/other", "{}").status, 404);
    CHECK_EQ(http(port, "GET", "/v1/chat/completions", "").status, 404);
    CHECK_EQ(http(port, "OPTIONS", "/v1/chat/completions", "").status, 204);
    CHECK_EQ(http(port, "GET", "/", "").status, 200);

    // ---- 5 requests on 2 slots: 3 wait in the queue; each text is the text of the request alone ----
    {
        Res par[5];
        std::vector<std::thread> th;
        for (int i = 0; i < 5; ++i) {
            th.emplace_back([&, i]() { par[i] = post_chat(port, {{"system", "you are a test"}, {"user", kUsers[i % 4]}}, 24); });
        }
        for (auto& t : th) t.join();
        for (int i = 0; i < 5; ++i) {
            CHECK_EQ(par[i].status, 200);
            CHECK(par[i].content == refs.greedy[i % 4].content);
        }
    }
    std::string st = wait_idle(port);
    CHECK_EQ(json_int(st, "failed_requests"), 0);
    const long long aged_before = st_int(st, "sched", "aged_picks");

    // ---- age limit of shortest-first (0 ms on this server): the long prompt gets a chunk before the short one ----
    {
        Res lg, sh;
        CHECK(wait_no_active(port));
        std::thread tl([&]() { lg = post_chat(port, {{"system", words(51, nwords(5200))}, {"user", "cc"}}, 1); });
        CHECK(wait_active(port, 1));
        sh = post_chat(port, {{"user", words(52, 40)}}, 1);
        tl.join();
        CHECK_EQ(lg.status, 200);
        CHECK_EQ(sh.status, 200);
        st = wait_idle(port);
        std::printf("[decode] aged_picks %lld -> %lld, srpt_picks=%lld\n", aged_before, st_int(st, "sched", "aged_picks"), st_int(st, "sched", "srpt_picks"));
        CHECK(st_int(st, "sched", "aged_picks") > aged_before);
    }
    const long long stores_before = st_int(st, "sched", "park_stores");
    const long long done_before = json_int(st, "completed_requests");

    // ---- the client goes away during decode: the request ends, the slot is free again ----
    {
        SOCKET s = connect_loopback(port, 60000);
        CHECK(s != INVALID_SOCKET);
        CHECK(send_request(s, "POST", "/v1/chat/completions", chat_json({{"user", "tell me a very long story"}}, 3000, "\"temperature\":0,\"stream\":true")));
        CHECK(recv_until(s, "data: {"));
        reset_close(s);
        st = wait_idle(port);
        // The server finds the loss at a send. The scheduler ends the request in one of two places: before a tick
        // (counted as failed) or when the next text piece cannot go out (counted as completed).
        CHECK_EQ(json_int(st, "completed_requests") + json_int(st, "failed_requests"), done_before + 1);
    }
    // ---- the client goes away while its long prompt prefills ----
    {
        CHECK(wait_no_active(port));
        SOCKET s = connect_loopback(port, 60000);
        CHECK(s != INVALID_SOCKET);
        CHECK(send_request(s, "POST", "/v1/chat/completions",
                           chat_json({{"system", words(61, nwords(5200))}, {"user", "dd"}}, 2000, "\"temperature\":0,\"stream\":true")));
        CHECK(wait_active(port, 1));
        reset_close(s);
        st = wait_idle(port);
        CHECK_EQ(json_int(st, "completed_requests") + json_int(st, "failed_requests"), done_before + 2);
    }
    // The server still answers, with the same text as before.
    {
        const Res again = post_chat(port, {{"system", "you are a test"}, {"user", kUsers[0]}}, 24);
        CHECK(again.content == refs.greedy[0].content);
    }
    st = wait_idle(port);
    const std::vector<TraceLine> tr = read_trace(trace);
    std::printf("[decode] status sched: %s\n[decode] prefix: %s\n", json_section(st, "sched").c_str(), json_section(st, "prefix_cache").c_str());
    check_trace_against_status(tr, st);
    CHECK(tr.size() >= 4);
    if (tr.size() >= 4) {
        const TraceLine& d = tr[tr.size() - 3];
        const TraceLine& p = tr[tr.size() - 2];
        std::printf("[decode] disconnect in decode: id=%lld ok=%lld gen=%lld parked=%lld | in prefill: id=%lld ok=%lld gen=%lld prompt=%lld prefill=%lld parked=%lld\n",
                    d.id, d.ok, d.gen, d.parked, p.id, p.ok, p.gen, p.prompt, p.prefill_tokens, p.parked);
        CHECK(d.gen >= 1 && d.gen < 3000);
        CHECK(d.finish == "stop");               // not "length": the request did not make its 3,000 tokens
        // The state of a request that the client left is kept: its tokens are valid.
        CHECK_EQ(d.parked, 1);
        CHECK(p.gen < 2000);
        CHECK(p.prompt > 5000);
        CHECK_EQ(p.cached + p.prefill_tokens, p.prompt);   // the prefill is not stopped; the first send finds the loss
    }
    CHECK(st_int(st, "sched", "park_stores") > stores_before);
    CHECK_EQ(st_int(st, "sched", "park_slots"), 1);       // QWEN4_SRV_PARK
    CHECK_EQ(st_int(st, "sched", "late_probe"), 0);       // QWEN4_SRV_LATE_PROBE
    CHECK_EQ(st_int(st, "sched", "late_probe_hits"), 0);
    // RAM budget of 8 MiB: one checkpoint; each new one drops the oldest.
    CHECK(st_int(st, "prefix_cache", "entries") <= 1);
    CHECK(st_int(st, "sched", "prefix_ram_evictions") >= 4);
    // Requests of 1, 2 and more streams decoded.
    const std::string sched = json_section(st, "sched");
    CHECK(sched.find("\"decode_rounds_by_ways\":[0,") == std::string::npos);
    const std::string log = srv.stop_checked();
    CHECK(log.find("Serving policy: park_slots=1 prefill_srpt=1 ckpt_policy=1 late_probe=0 trace=") != std::string::npos);
}

// Server without MTP: SSD prefix cache with no RAM tier, old prefill order, a trace file that cannot be opened.
static void run_decode_nomtp(const fs::path& server_exe, const fs::path& model_dir, const fs::path& dir, const DecodeRefs& expect) {
    const fs::path ssd = dir / "ssd";
    const fs::path bad_trace = dir / "no_such_directory" / "trace.jsonl";
    Server srv;
    const bool ready = srv.start(server_exe, model_dir,
        L"--no-mtp --max-slots 2 --kv-tokens 16384 --prefix-ram-mib 0 --prefill-srpt 0 --ssd-cache-dir \"" + ssd.wstring() +
        L"\" --ssd-cache-mib 1024 --trace-file \"" + bad_trace.wstring() + L"\"",
        {{"QWEN4_PREFILL_CHUNK", "128"}}, dir / "server_nomtp.log");
    CHECK(ready);
    if (!ready) { srv.stop(); return; }
    const int port = srv.port;
    std::string st = get_status(port);
    CHECK(json_section(st, "ssd_cache").find("\"enabled\":true") != std::string::npos);

    // ---- late probe that cannot restore: no free KV pages ----
    // A (about 13,000 tokens, 3 reply tokens) prefills first (old order: lowest slot). Its root checkpoint (the
    // system prompt, about 4,000 tokens) goes to the SSD only (no RAM tier). B has the same system prompt and comes
    // while A prefills, so it is admitted cold. Before the first chunk of B the late probe finds the root on the SSD,
    // but A still holds most KV pages: the load is not possible, and B starts again from an empty slot. A ends
    // one decode round later, so B has the pages for its own prefill.
    {
        const std::string sys = words(71, nwords(4000));
        Res a, b;
        CHECK(wait_no_active(port));
        std::thread ta([&]() { a = post_chat(port, {{"system", sys}, {"user", words(72, nwords(8800))}}, 3); });
        CHECK(wait_active(port, 1));
        b = post_chat(port, {{"system", sys}, {"user", words(73, 10)}}, 4);
        ta.join();
        CHECK_EQ(a.status, 200);
        CHECK_EQ(b.status, 200);
        CHECK_EQ(a.cached, 0);
        CHECK_EQ(b.cached, 0);
        CHECK_EQ(a.completion, 3);
        st = wait_idle(port);
        std::printf("[nomtp] after A/B: prompt A=%lld B=%lld | prefix %s | ssd %s\n", a.prompt, b.prompt,
                    json_section(st, "prefix_cache").c_str(), json_section(st, "ssd_cache").c_str());
        // Misses: admission of A, admission of B, late probe of B.
        CHECK_EQ(st_int(st, "prefix_cache", "misses"), 3);
        CHECK_EQ(st_int(st, "prefix_cache", "hits"), 0);
        CHECK_EQ(st_int(st, "sched", "late_probe_hits"), 0);
        CHECK_EQ(st_int(st, "ssd_cache", "hits"), 0);
        // B again: now the pages are free, and the SSD file of the tail of B gives the state. The same text.
        for (int i = 0; i < 200 && st_int(st, "ssd_cache", "pending_writes") > 0; ++i) { Sleep(20); st = get_status(port); }
        const Res b2 = post_chat(port, {{"system", sys}, {"user", words(73, 10)}}, 4);
        CHECK_EQ(b2.status, 200);
        CHECK(b2.cached > 3900 && b2.cached < b.prompt);
        CHECK(b2.content == b.content);
        st = wait_idle(port);
        CHECK_EQ(st_int(st, "ssd_cache", "hits"), 1);
        CHECK_EQ(st_int(st, "ssd_cache", "reused_tokens"), b2.cached);
        CHECK(st_int(st, "ssd_cache", "writes") >= 3);
        CHECK_EQ(st_int(st, "prefix_cache", "entries"), 0);   // no RAM tier
    }

    DecodeRefs refs;
    run_decode_common(port, refs, expect.valid ? &expect : nullptr);
    st = wait_idle(port);
    std::printf("[nomtp] status sched: %s\n[nomtp] ssd: %s\n", json_section(st, "sched").c_str(), json_section(st, "ssd_cache").c_str());
    CHECK_EQ(json_int(st, "failed_requests"), 0);
    CHECK_EQ(st_int(st, "sched", "prefill_srpt"), 0);
    CHECK_EQ(st_int(st, "sched", "srpt_picks"), 0);
    CHECK_EQ(st_int(st, "sched", "park_state_mismatch"), 0);
    // Without MTP each decode round gives one token for each stream.
    {
        const std::string sched = json_section(st, "sched");
        const size_t pr = sched.find("\"decode_rounds_by_ways\":[");
        const size_t pt = sched.find("\"decode_tokens_by_ways\":[");
        CHECK(pr != std::string::npos && pt != std::string::npos);
        if (pr != std::string::npos && pt != std::string::npos) {
            const long long r1 = std::atoll(sched.c_str() + pr + 25);
            const long long t1 = std::atoll(sched.c_str() + pt + 25);
            CHECK(r1 > 0);
            CHECK_EQ(t1, r1);
        }
    }
    const std::string log = srv.stop_checked();
    CHECK(log.find("[WARN] cannot open trace file") != std::string::npos);
    CHECK(log.find("[SSD-CACHE] Ready") != std::string::npos);
    CHECK(!fs::exists(bad_trace));
    // The SSD tier has its files in a directory of this model.
    size_t ssd_files = 0;
    std::error_code ec;
    for (const auto& e : fs::recursive_directory_iterator(ssd, ec)) if (e.is_regular_file()) ++ssd_files;
    CHECK(ssd_files >= 3);
}

// Small server with slot park: checkpoint kind change, eviction of checkpoints and of parked slots.
static void run_decode_evict(const fs::path& server_exe, const fs::path& model_dir, const fs::path& dir) {
    const fs::path trace = dir / "trace_evict.jsonl";
    Server srv;
    const bool ready = srv.start(server_exe, model_dir,
        L"--max-slots 2 --kv-tokens 8192 --prefix-ram-mib 64 --park-slots 1 --late-probe 0 --trace-file \"" + trace.wstring() + L"\"",
        {{"QWEN4_PREFILL_CHUNK", "128"}}, dir / "server_evict.log");
    CHECK(ready);
    if (!ready) { srv.stop(); return; }
    const int port = srv.port;

    // ---- one checkpoint position, first a tail, then a root ----
    // A is a text completion: its tail checkpoint is before its last token. Its text is the text of a chat prompt
    // (the server makes the same tokens from it). B is that chat prompt with more messages; it has no system
    // prompt, so the end of its first user message is its root. B comes while A prefills (no late probe on this
    // server), so B prefills the same tokens and stores a root at the position where A stored a tail: the entry
    // becomes a root. C starts from that entry and stores its own tail: a root is not replaced.
    const std::string u1 = "Q" + words(81, nwords(2050));
    const std::string chat_head = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n" + u1 + "<|im_end|>\n";
    Res a, b;
    {
        CHECK(wait_no_active(port));
        std::thread ta([&]() { a = post_completion(port, chat_head + "<|im_start|>", 1); });
        CHECK(wait_active(port, 1));
        b = post_chat(port, {{"user", u1}, {"assistant", "X"}, {"user", words(82, 30)}}, 1);
        ta.join();
    }
    CHECK_EQ(a.status, 200);
    CHECK_EQ(b.status, 200);
    CHECK_EQ(a.cached, 0);
    CHECK_EQ(b.cached, 0);
    CHECK(a.prompt > 2050);
    std::string st = wait_idle(port);
    CHECK_EQ(st_int(st, "sched", "checkpoints"), 3);       // A: tail. B: root, tail.
    CHECK_EQ(st_int(st, "prefix_cache", "entries"), 2);    // two of them are the same entry
    const Res c = post_completion(port, chat_head + "<|im_start|>user\n" + words(83, 140), 1);
    CHECK_EQ(c.status, 200);
    CHECK_EQ(c.cached, a.prompt - 1);
    st = wait_idle(port);
    CHECK_EQ(st_int(st, "sched", "prefix_tail_replacements"), 0);
    CHECK_EQ(st_int(st, "prefix_cache", "entries"), 3);
    const Res d = post_chat(port, {{"user", u1}, {"assistant", "Y"}, {"user", words(84, 30)}}, 1);
    CHECK_EQ(d.cached, a.prompt - 1);                      // the entry is still there, and the chat prompt has its tokens
    // A raw prompt that goes on from the tail of C replaces that tail.
    const Res c2 = post_completion(port, chat_head + "<|im_start|>user\n" + words(83, 140) + " " + words(85, 140), 1);
    CHECK_EQ(c2.cached, c.prompt - 1);
    st = wait_idle(port);
    CHECK_EQ(st_int(st, "sched", "prefix_tail_replacements"), 1);
    CHECK_EQ(st_int(st, "sched", "park_stores"), 0);       // all requests so far ended in their prefill
    // A state of less than 16 tokens is not parked (this request ends in decode, with 2 prompt tokens or so).
    const Res tiny_req = post_completion(port, "hi", 3);
    CHECK_EQ(tiny_req.completion, 3);
    CHECK(tiny_req.prompt + tiny_req.completion < 16);
    st = wait_idle(port);
    CHECK_EQ(st_int(st, "sched", "park_stores"), 0);
    CHECK_EQ(st_int(st, "sched", "parked_slots"), 0);

    // ---- eviction in the order of last use: checkpoints and parked slots ----
    // P1 parks slot 0. P2 makes two checkpoints and parks slot 1. E asks
    // for the whole KV pool (prompt + max_tokens): it takes slot 0 (the oldest park), and the page request drops
    // all checkpoints (older than the park of P2) and then the parked slot 1.
    const Res p1 = post_chat(port, {{"user", "hi there"}}, 4);
    const Res p2 = post_chat(port, {{"system", words(87, 60)}, {"user", words(88, 10)}}, 4);
    CHECK_EQ(p1.completion, 4);
    CHECK_EQ(p2.completion, 4);
    st = wait_idle(port);
    const long long entries_before = st_int(st, "prefix_cache", "entries");
    CHECK(entries_before >= 6);                            // P, tails of B, D, C2, root and tail of P2 (P1: 0 or 1)
    CHECK_EQ(st_int(st, "sched", "parked_slots"), 2);
    CHECK_EQ(st_int(st, "sched", "park_stores"), 2);
    CHECK_EQ(st_int(st, "sched", "park_evictions"), 0);
    CHECK_EQ(st_int(st, "sched", "prefix_ram_evictions"), 0);
    {
        SOCKET s = connect_loopback(port, 60000);
        CHECK(s != INVALID_SOCKET);
        CHECK(send_request(s, "POST", "/v1/chat/completions",
                           chat_json({{"user", words(89, 40)}}, 7900, "\"temperature\":0,\"stream\":true")));
        CHECK(recv_until(s, "data: {"));
        reset_close(s);
    }
    st = wait_idle(port);
    std::printf("[evict] status sched: %s\n[evict] prefix: %s\n[evict] kv: %s\n", json_section(st, "sched").c_str(),
                json_section(st, "prefix_cache").c_str(), json_section(st, "kv_pool").c_str());
    CHECK_EQ(st_int(st, "sched", "prefix_ram_evictions"), entries_before);
    CHECK_EQ(st_int(st, "sched", "park_evictions"), 2);
    CHECK_EQ(st_int(st, "prefix_cache", "entries"), 1);    // the root of E
    CHECK_EQ(st_int(st, "sched", "parked_slots"), 1);      // E (the client left during decode)
    CHECK_EQ(st_int(st, "sched", "park_stores"), 3);
    const std::vector<TraceLine> tr = read_trace(trace);
    check_trace_against_status(tr, st);
    if (const TraceLine* tb = trace_of(tr, b.id)) {
        CHECK_EQ(tb->reuse, 0);
        CHECK_EQ(tb->ckpts, 2);
    } else {
        CHECK(false);
    }
    if (const TraceLine* tp2 = trace_of(tr, p2.id)) {
        // P2 saw the parked slot of P1 as the nearest state (the first tokens of each chat prompt are the same).
        CHECK_EQ(tp2->parked, 1);
        CHECK(tp2->cand_hist > 0);
    } else {
        CHECK(false);
    }
    srv.stop_checked();
}

static void run_decode(const fs::path& server_exe, const fs::path& dir) {
    const fs::path model_dir = dir / "model";
    std::string err;
    if (!qwen4::tiny::write_tiny_model(model_dir, qwen4::tiny::TinyModelOptions{}, &err, nullptr)) {
        std::printf("[FAIL] generator: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    DecodeRefs refs;
    run_decode_mtp(server_exe, model_dir, dir, refs);
    run_decode_nomtp(server_exe, model_dir, dir, refs);
    run_decode_evict(server_exe, model_dir, dir);
}

int main(int argc, char** argv) {
    fs::path server_exe;
    if (argc >= 2) {
        server_exe = argv[1];
    } else {
        wchar_t self[MAX_PATH];
        GetModuleFileNameW(nullptr, self, MAX_PATH);
        server_exe = fs::path(self).parent_path() / "qwen4_cuda_server.exe";
    }
    const std::string scenario = (argc >= 3) ? argv[2] : "smoke";
    if (scenario != "smoke" && scenario != "policy" && scenario != "decode") {
        std::printf("[FAIL] unknown scenario: %s\n", scenario.c_str());
        return 1;
    }
    if (!fs::exists(server_exe)) {
        std::printf("[FAIL] server executable not found: %s\n", server_exe.string().c_str());
        return 1;
    }
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::printf("[FAIL] WSAStartup\n");
        return 1;
    }
    // The break event goes to a process group of the console of this process. Without a console (service, some
    // remote shells) make one; the call fails without effect when a console is there.
    AllocConsole();

    const fs::path dir = fs::temp_directory_path() /
        ("qwen4_tiny_server_" + scenario + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto t0 = std::chrono::steady_clock::now();
    if (scenario == "smoke") run_smoke(server_exe, dir);
    else if (scenario == "policy") run_policy(server_exe, dir);
    else run_decode(server_exe, dir);
    std::printf("[%s] %.1f s\n", scenario.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    std::error_code ec;
    fs::remove_all(dir, ec);
    CHECK(!fs::exists(dir));
    WSACleanup();
    if (g_fail) {
        std::printf("test_tiny_server (%s): FAILED (%d checks)\n", scenario.c_str(), g_fail);
        return 1;
    }
    std::printf("test_tiny_server: all checks passed\n");
    return 0;
}

#else

int main() {
    std::printf("test_tiny_server: skipped (Windows only)\n");
    return 0;
}

#endif
