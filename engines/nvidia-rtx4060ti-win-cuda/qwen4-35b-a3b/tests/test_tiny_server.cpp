// GPU smoke test of the HTTP server on the synthetic tiny model (tests/tiny_model.hpp). No production model.
//
// The test writes the tiny model to the temp directory, starts qwen4_cuda_server.exe as a child process on a free
// loopback port, sends requests, and stops the server with a console break event (the server then goes through its
// normal shutdown path and returns 0, so a line-coverage collector that follows child processes gets its data).
//
//   test_tiny_server [path of qwen4_cuda_server.exe]     default: the file beside this executable
//
// Windows only (the engine is a Windows engine); on other systems the test does nothing and passes.

#include "tiny_model.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("[FAIL] %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

struct HttpReply {
    int status = 0;        // 0 = no connection or no reply
    std::string body;
};

// One request on a new connection. The server closes the connection after the reply.
static HttpReply http(int port, const std::string& method, const std::string& path, const std::string& body,
                      int timeout_ms = 120000) {
    HttpReply r;
    SOCKET s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) return r;
    DWORD tmo = static_cast<DWORD>(timeout_ms);
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tmo), sizeof(tmo));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tmo), sizeof(tmo));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<u_short>(port));
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
        closesocket(s);
        return r;
    }
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (!body.empty()) {
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n" + body;
    size_t sent = 0;
    while (sent < req.size()) {
        const int n = ::send(s, req.data() + sent, static_cast<int>(req.size() - sent), 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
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

// Value of the first "key":"..." string of a JSON text (escapes are kept as they are).
static std::string json_str(const std::string& j, const std::string& key) {
    const std::string k = "\"" + key + "\":\"";
    const size_t p = j.find(k);
    if (p == std::string::npos) return {};
    size_t e = p + k.size();
    while (e < j.size() && j[e] != '"') e += (j[e] == '\\') ? 2 : 1;
    return j.substr(p + k.size(), e - (p + k.size()));
}

// Value of the first "key":<integer> of a JSON text, or -1.
static long long json_int(const std::string& j, const std::string& key) {
    const std::string k = "\"" + key + "\":";
    const size_t p = j.find(k);
    if (p == std::string::npos) return -1;
    return std::atoll(j.c_str() + p + k.size());
}

static std::string chat_body(const std::string& user, int max_tokens, bool stream) {
    return std::string("{\"model\":\"tiny\",\"messages\":[{\"role\":\"system\",\"content\":\"you are a test\"},"
                       "{\"role\":\"user\",\"content\":\"") + user + "\"}],\"max_tokens\":" +
           std::to_string(max_tokens) + ",\"temperature\":0" + (stream ? ",\"stream\":true" : "") + "}";
}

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
        if (port > 1024) return port;
    }
    return 0;
}

static std::string read_file_tail(const std::filesystem::path& p, size_t max_bytes) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return all.size() > max_bytes ? all.substr(all.size() - max_bytes) : all;
}

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    fs::path server_exe;
    if (argc >= 2) {
        server_exe = argv[1];
    } else {
        wchar_t self[MAX_PATH];
        GetModuleFileNameW(nullptr, self, MAX_PATH);
        server_exe = fs::path(self).parent_path() / "qwen4_cuda_server.exe";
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
        ("qwen4_tiny_server_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const fs::path model_dir = dir / "model";
    const fs::path log_path = dir / "server.log";
    qwen4::tiny::TinyModelInfo info;
    std::string err;
    if (!qwen4::tiny::write_tiny_model(model_dir, qwen4::tiny::TinyModelOptions{}, &err, &info)) {
        std::printf("[FAIL] generator: %s\n", err.c_str());
        return 1;
    }
    const int port = free_port();
    if (port == 0) {
        std::printf("[FAIL] no free port\n");
        return 1;
    }

    // ---- start the server ----
    _putenv_s("QWEN4_PLE_RAM_MIB", "16");
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE hlog = CreateFileW(log_path.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                              CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    std::wstring cmd = L"\"" + server_exe.wstring() + L"\" --model \"" + model_dir.wstring() +
                       L"\" --host 127.0.0.1 --port " + std::to_wstring(port) +
                       L" --max-slots 4 --kv-tokens 8192 --prefix-ram-mib 64";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = hlog;
    si.hStdError = hlog;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    const auto t_start = std::chrono::steady_clock::now();
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi)) {
        std::printf("[FAIL] CreateProcess: %lu\n", GetLastError());
        return 1;
    }
    auto alive = [&]() { return WaitForSingleObject(pi.hProcess, 0) == WAIT_TIMEOUT; };

    bool ready = false;
    for (int i = 0; i < 600 && alive(); ++i) {
        if (http(port, "GET", "/health", "", 2000).status == 200) { ready = true; break; }
        Sleep(100);
    }
    std::printf("[server] port %d ready=%d after %.1f s\n", port, ready ? 1 : 0,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
    CHECK(ready);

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
        const std::string users[4] = {"hello world, this is a test", "the quick brown fox jumps over the lazy dog",
                                      "count from one to ten and stop", "write a short poem about rain"};
        HttpReply c1 = http(port, "POST", "/v1/chat/completions", chat_body(users[0], 24, false));
        std::printf("[chat] status=%d body=%.300s\n", c1.status, c1.body.c_str());
        CHECK(c1.status == 200);
        CHECK(c1.body.find("\"object\":\"chat.completion\"") != std::string::npos);
        const long long n1 = json_int(c1.body, "completion_tokens");
        CHECK(n1 >= 1 && n1 <= 24);
        CHECK(json_int(c1.body, "prompt_tokens") > 8);
        const std::string fr = json_str(c1.body, "finish_reason");
        CHECK(fr == "length" || fr == "stop");
        HttpReply c2 = http(port, "POST", "/v1/chat/completions", chat_body(users[0], 24, false));
        CHECK(c2.status == 200);
        CHECK(json_str(c2.body, "content") == json_str(c1.body, "content"));
        CHECK(json_int(c2.body, "completion_tokens") == n1);

        // ---- streaming ----
        HttpReply s1 = http(port, "POST", "/v1/chat/completions", chat_body(users[1], 16, true));
        CHECK(s1.status == 200);
        CHECK(s1.body.find("data: {") != std::string::npos);
        CHECK(s1.body.find("data: [DONE]") != std::string::npos);

        // ---- 4 requests at the same time, then each one alone: the same text ----
        HttpReply par[4], seq[4];
        {
            std::vector<std::thread> th;
            for (int i = 0; i < 4; ++i) {
                th.emplace_back([&, i]() { par[i] = http(port, "POST", "/v1/chat/completions", chat_body(users[i], 24, false)); });
            }
            for (auto& t : th) t.join();
        }
        for (int i = 0; i < 4; ++i) {
            seq[i] = http(port, "POST", "/v1/chat/completions", chat_body(users[i], 24, false));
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

    // ---- stop: console break event to the process group of the server ----
    bool stopped = false;
    if (alive()) {
        CHECK(GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pi.dwProcessId) != 0);
        stopped = (WaitForSingleObject(pi.hProcess, 60000) == WAIT_OBJECT_0);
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
    const std::string log_tail = read_file_tail(log_path, 3000);
    std::printf("[server] exit code %lu\n", rc);
    CHECK(rc == 0);
    CHECK(log_tail.find("Shutdown complete") != std::string::npos);
    if (g_fail) std::printf("---- server log (tail) ----\n%s\n----\n", log_tail.c_str());

    std::error_code ec;
    fs::remove_all(dir, ec);
    CHECK(!fs::exists(dir));
    WSACleanup();
    if (g_fail) {
        std::printf("test_tiny_server: FAILED (%d checks)\n", g_fail);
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
