#include "server/http_server.hpp"
#include "server/web_ui.hpp"
#include "engine/ink4060_ops.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <unordered_map>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using SockType = SOCKET;
constexpr SockType kInvalidSock = INVALID_SOCKET;
static void close_sock(SockType s) {
    if (s != INVALID_SOCKET) closesocket(s);
}
static bool sock_would_block() {
    int e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINTR || e == WSAETIMEDOUT;
}
#else
#include <arpa/inet.h>
#include <cerrno>
#include <ifaddrs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
using SockType = int;
constexpr SockType kInvalidSock = -1;
static void close_sock(SockType s) {
    if (s >= 0) ::close(s);
}
static bool sock_would_block() {
    return errno == EWOULDBLOCK || errno == EAGAIN || errno == EINTR;
}
#endif

namespace ink4060 {

namespace {

namespace fs = std::filesystem;

#if defined(INK4060_BACKEND_METAL)
// On Apple Silicon unified memory, Batched Plain strictly beats multi-way DSpark for ways >= 2
// (zero calibration tax, zero tap-ingest drag). Set INK4060_MULTI_DSPARK=1 (or INK4060_MULTI_NS>0)
// to re-enable multi-way DSpark + MetalCohortPolicy; 1-way always uses full DSpark + ContextCopy.
static bool metal_multi_dspark_enabled() {
    static const bool s_enabled = [] {
        const char* e = std::getenv("INK4060_MULTI_DSPARK");
        if (e && e[0] == '1' && e[1] == '\0') return true;
        const char* ns = std::getenv("INK4060_MULTI_NS");
        if (ns && std::atoi(ns) > 0) return true;
        return false;
    }();
    return s_enabled;
}
#endif

// =============================================================================
// Socket & HTTP Framing Helpers (HTTP/1.1 Keep-Alive + Chunked SSE)
// =============================================================================
bool send_all(SockType s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#if defined(_WIN32)
        int n = send(s, data + sent, static_cast<int>(std::min<size_t>(len - sent, 1 << 20)), 0);
#else
        ssize_t n = ::send(s, data + sent, len - sent, 0);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_sse_chunk(SockType s, bool chunked, const std::string& payload) {
    if (payload.empty()) return true;
    if (!chunked) {
        return send_all(s, payload.data(), payload.size());
    }
    // One send() per chunk (size line + payload + CRLF) instead of three small ones.
    char hdr[32];
    int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    if (hlen <= 0) return false;
    std::string frame;
    frame.reserve(static_cast<size_t>(hlen) + payload.size() + 2);
    frame.append(hdr, static_cast<size_t>(hlen));
    frame.append(payload);
    frame.append("\r\n", 2);
    return send_all(s, frame.data(), frame.size());
}

bool send_sse_end(SockType s, bool chunked) {
    if (!chunked) return true;
    return send_all(s, "0\r\n\r\n", 5);
}

bool send_http_raw(SockType s, int code, const char* status, const char* content_type,
                   const void* data, size_t len, bool keep_alive) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << len << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n";
    if (keep_alive) oss << "Keep-Alive: timeout=30\r\n";
    oss << "\r\n";
    std::string hdr = oss.str();
    if (!send_all(s, hdr.data(), hdr.size())) return false;
    if (len > 0) return send_all(s, static_cast<const char*>(data), len);
    return true;
}

bool send_http_json(SockType s, int code, const char* status, const std::string& body, bool keep_alive = true) {
    return send_http_raw(s, code, status, "application/json; charset=utf-8", body.data(), body.size(), keep_alive);
}

bool send_http_text(SockType s, int code, const char* status, const std::string& body, bool keep_alive = true) {
    return send_http_raw(s, code, status, "text/plain; charset=utf-8", body.data(), body.size(), keep_alive);
}

bool send_http_html(SockType s, int code, const char* status, const char* html, size_t len, bool keep_alive = true) {
    return send_http_raw(s, code, status, "text/html; charset=utf-8", html, len, keep_alive);
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string trim_ascii(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

void set_sock_recv_timeout_ms(SockType s, int ms) {
#if defined(_WIN32)
    DWORD tv = static_cast<DWORD>(ms);
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
    struct timeval tv{};
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
}

bool is_client_socket_disconnected(SockType s) {
#if defined(_WIN32)
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(s, &rfds);
    struct timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 0;
    int sel = select(0, &rfds, nullptr, nullptr, &tv);
    if (sel <= 0) return false;
#else
    struct pollfd pfd{};
    pfd.fd = s;
    pfd.events = POLLIN | POLLERR | POLLHUP;
    int pr = ::poll(&pfd, 1, 0);
    if (pr <= 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
#endif
    char peek_byte = 0;
#if defined(_WIN32)
    int n = recv(s, &peek_byte, 1, MSG_PEEK);
#else
    ssize_t n = ::recv(s, &peek_byte, 1, MSG_PEEK);
#endif
    if (n == 0) return true;   // Clean TCP FIN from client
    if (n < 0) return !sock_would_block();  // Hard socket error / RST
    return false;              // Data available (e.g. pipelined request) -> NOT disconnected
}

bool read_http_request_keepalive(SockType s,
                                 std::string& rx_buf,
                                 std::string& method,
                                 std::string& path,
                                 std::string& query,
                                 std::string& version,
                                 std::unordered_map<std::string, std::string>& headers,
                                 std::string& body,
                                 bool& keep_alive) {
    constexpr size_t kMaxHttpBodyBytes = 64ULL * 1024ULL * 1024ULL;
    method.clear();
    path.clear();
    query.clear();
    version.clear();
    headers.clear();
    body.clear();
    keep_alive = true;

    char buf[8192];
    size_t hdr_end = rx_buf.find("\r\n\r\n");
    while (hdr_end == std::string::npos) {
#if defined(_WIN32)
        int n = recv(s, buf, sizeof(buf), 0);
#else
        ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
        if (n <= 0) return false;
        rx_buf.append(buf, static_cast<size_t>(n));
        hdr_end = rx_buf.find("\r\n\r\n");
        if (rx_buf.size() > 1024ULL * 1024ULL && hdr_end == std::string::npos) return false;
    }

    const std::string hdrs = rx_buf.substr(0, hdr_end);
    rx_buf.erase(0, hdr_end + 4);

    size_t line_end = hdrs.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        iss >> method >> path >> version;
        if (method.empty() || path.empty()) return false;
        size_t q = path.find('?');
        if (q != std::string::npos) {
            query = path.substr(q + 1);
            path = path.substr(0, q);
        }
    }

    size_t content_len = 0;
    bool has_content_len = false;
    bool is_chunked = false;
    bool expect_100 = false;
    size_t cur = (line_end == std::string::npos) ? hdrs.size() : (line_end + 2);
    while (cur < hdrs.size()) {
        size_t nxt = hdrs.find("\r\n", cur);
        std::string line = hdrs.substr(cur, (nxt == std::string::npos) ? std::string::npos : (nxt - cur));
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = to_lower_ascii(trim_ascii(line.substr(0, col)));
            std::string v = trim_ascii(line.substr(col + 1));
            std::string vl = to_lower_ascii(v);
            headers[k] = v;
            if (k == "content-length") {
                content_len = static_cast<size_t>(std::strtoull(vl.c_str(), nullptr, 10));
                has_content_len = true;
            } else if (k == "transfer-encoding" && vl.find("chunked") != std::string::npos) {
                is_chunked = true;
            } else if (k == "expect" && vl.find("100-continue") != std::string::npos) {
                expect_100 = true;
            }
        }
        if (nxt == std::string::npos) break;
        cur = nxt + 2;
    }

    const bool is_http10 = (version == "HTTP/1.0");
    keep_alive = !is_http10;
    if (auto it = headers.find("connection"); it != headers.end()) {
        std::string cv = to_lower_ascii(it->second);
        if (cv.find("close") != std::string::npos) keep_alive = false;
        else if (cv.find("keep-alive") != std::string::npos) keep_alive = true;
    }

    if (expect_100) {
        const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
        if (!send_all(s, cont, std::strlen(cont))) return false;
    }

    if (is_chunked) {
        size_t consumed = 0;
        while (!decode_chunked_body_consumed(rx_buf, body, kMaxHttpBodyBytes, &consumed)) {
            if (rx_buf.size() > kMaxHttpBodyBytes + 1024ULL * 1024ULL) return false;
#if defined(_WIN32)
            int n = recv(s, buf, sizeof(buf), 0);
#else
            ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
            if (n <= 0) return false;
            rx_buf.append(buf, static_cast<size_t>(n));
        }
        rx_buf.erase(0, consumed);
        return true;
    }

    if (has_content_len && content_len > kMaxHttpBodyBytes) return false;
    while (rx_buf.size() < content_len) {
#if defined(_WIN32)
        int n = recv(s, buf, sizeof(buf), 0);
#else
        ssize_t n = ::recv(s, buf, sizeof(buf), 0);
#endif
        if (n <= 0) return false;
        rx_buf.append(buf, static_cast<size_t>(n));
        if (rx_buf.size() > kMaxHttpBodyBytes + sizeof(buf)) return false;
    }
    if (content_len > 0) {
        body.assign(rx_buf.data(), content_len);
        rx_buf.erase(0, content_len);
    }
    return true;
}

std::vector<std::string> detect_lan_ipv4_addrs() {
    std::vector<std::string> out;
#if defined(_WIN32)
    char host[256] = {};
    if (gethostname(host, sizeof(host) - 1) != 0) return out;
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(host, nullptr, &hints, &res) != 0 || !res) return out;
    for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
        auto* sin = reinterpret_cast<sockaddr_in*>(p->ai_addr);
        char ipbuf[64] = {};
        if (inet_ntop(AF_INET, &sin->sin_addr, ipbuf, sizeof(ipbuf))) {
            std::string ip(ipbuf);
            if (ip.rfind("127.", 0) != 0 && ip != "0.0.0.0") {
                if (std::find(out.begin(), out.end(), ip) == out.end()) {
                    out.push_back(std::move(ip));
                }
            }
        }
    }
    freeaddrinfo(res);
#else
    struct ifaddrs* ifa_list = nullptr;
    if (getifaddrs(&ifa_list) == 0 && ifa_list) {
        for (struct ifaddrs* ifa = ifa_list; ifa != nullptr; ifa = ifa->ifa_next) {
            if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
            auto* sin = reinterpret_cast<sockaddr_in*>(ifa->ifa_addr);
            char ipbuf[64] = {};
            if (inet_ntop(AF_INET, &sin->sin_addr, ipbuf, sizeof(ipbuf))) {
                std::string ip(ipbuf);
                if (ip.rfind("127.", 0) != 0 && ip != "0.0.0.0" && ip.rfind("169.254.", 0) != 0) {
                    if (std::find(out.begin(), out.end(), ip) == out.end()) {
                        out.push_back(std::move(ip));
                    }
                }
            }
        }
        freeifaddrs(ifa_list);
    }
#endif
    return out;
}

void query_gpu_vram_mib(double& used_mib, double& total_mib) {
    size_t free_b = 0, total_b = 0;
    if (ops::query_device_memory(free_b, total_b)) {
        constexpr double MiB = 1024.0 * 1024.0;
        total_mib = total_b / MiB;
        used_mib = (total_b >= free_b ? (total_b - free_b) : 0ULL) / MiB;
    } else {
        used_mib = total_mib = 0.0;
    }
}

void query_gpu_telemetry(ServerMetricsSnapshot& snap) {
#if defined(_WIN32)
    struct NvmlUtil { unsigned int gpu; unsigned int memory; };
    using fn_init_t = int (*)();
    using fn_get_handle_t = int (*)(unsigned int, void**);
    using fn_get_temp_t = int (*)(void*, int, unsigned int*);
    using fn_get_util_t = int (*)(void*, NvmlUtil*);
    using fn_get_pwr_t = int (*)(void*, unsigned int*);
    using fn_get_clk_t = int (*)(void*, int, unsigned int*);

    static bool s_tried = false;
    static void* s_dev = nullptr;
    static fn_get_temp_t s_get_temp = nullptr;
    static fn_get_util_t s_get_util = nullptr;
    static fn_get_pwr_t s_get_pwr = nullptr;
    static fn_get_pwr_t s_get_plim = nullptr;
    static fn_get_clk_t s_get_clk = nullptr;

    if (!s_tried) {
        s_tried = true;
        HMODULE h = LoadLibraryA("nvml.dll");
        if (!h) h = LoadLibraryA("C:\\Windows\\System32\\nvml.dll");
        if (h) {
            auto init_fn = reinterpret_cast<fn_init_t>(GetProcAddress(h, "nvmlInit_v2"));
            if (!init_fn) init_fn = reinterpret_cast<fn_init_t>(GetProcAddress(h, "nvmlInit"));
            auto h_fn = reinterpret_cast<fn_get_handle_t>(GetProcAddress(h, "nvmlDeviceGetHandleByIndex_v2"));
            if (!h_fn) h_fn = reinterpret_cast<fn_get_handle_t>(GetProcAddress(h, "nvmlDeviceGetHandleByIndex"));
            if (init_fn && h_fn && init_fn() == 0) {
                h_fn(0, &s_dev);
                s_get_temp = reinterpret_cast<fn_get_temp_t>(GetProcAddress(h, "nvmlDeviceGetTemperature"));
                s_get_util = reinterpret_cast<fn_get_util_t>(GetProcAddress(h, "nvmlDeviceGetUtilizationRates"));
                s_get_pwr = reinterpret_cast<fn_get_pwr_t>(GetProcAddress(h, "nvmlDeviceGetPowerUsage"));
                s_get_plim = reinterpret_cast<fn_get_pwr_t>(GetProcAddress(h, "nvmlDeviceGetEnforcedPowerLimit"));
                if (!s_get_plim) s_get_plim = reinterpret_cast<fn_get_pwr_t>(GetProcAddress(h, "nvmlDeviceGetPowerManagementLimit"));
                s_get_clk = reinterpret_cast<fn_get_clk_t>(GetProcAddress(h, "nvmlDeviceGetClockInfo"));
            }
        }
    }
    if (s_dev) {
        unsigned int v = 0;
        if (s_get_temp && s_get_temp(s_dev, 0, &v) == 0) snap.gpu_temp_c = static_cast<int>(v);
        NvmlUtil u{0, 0};
        if (s_get_util && s_get_util(s_dev, &u) == 0) {
            snap.gpu_util_pct = static_cast<int>(u.gpu);
            snap.mem_util_pct = static_cast<int>(u.memory);
        }
        if (s_get_pwr && s_get_pwr(s_dev, &v) == 0) snap.gpu_power_w = v / 1000.0;
        if (s_get_plim && s_get_plim(s_dev, &v) == 0) snap.gpu_power_limit_w = v / 1000.0;
        if (s_get_clk) {
            if (s_get_clk(s_dev, 1, &v) == 0 || s_get_clk(s_dev, 0, &v) == 0) snap.gpu_clock_sm_mhz = static_cast<int>(v);
            if (s_get_clk(s_dev, 2, &v) == 0) snap.gpu_clock_mem_mhz = static_cast<int>(v);
        }
    }
#else
    (void)snap;
#endif
}

// Decode a data:image/...;base64,... URI into raw bytes + media_type + RgbImage
bool decode_data_uri_image(const std::string& url_str,
                           RgbImage& out_rgb,
                           std::vector<uint8_t>& out_raw_bytes,
                           std::string& out_media_type,
                           std::string* err) {
    out_raw_bytes.clear();
    out_media_type.clear();
    if (url_str.rfind("data:", 0) != 0) {
        if (err) *err = "HTTP image_url must be a data:image/...;base64,... URI";
        return false;
    }
    const size_t comma = url_str.find(',');
    if (comma == std::string::npos) {
        if (err) *err = "Malformed data URI: missing comma";
        return false;
    }
    const std::string meta = url_str.substr(5, comma - 5);
    const size_t semi = meta.find(';');
    out_media_type = (semi == std::string::npos) ? meta : meta.substr(0, semi);
    if (meta.find("base64") == std::string::npos) {
        if (err) *err = "Only base64 data URIs are supported for images";
        return false;
    }
    const std::string b64 = url_str.substr(comma + 1);
    if (!VisionEncoder::decode_base64(b64, out_raw_bytes, err)) return false;
    return VisionEncoder::decode_image_bytes(out_raw_bytes.data(), out_raw_bytes.size(), out_rgb, err);
}

std::string map_thinking_budget_to_effort(int budget_tokens) {
    if (budget_tokens <= 0) return "none";
    if (budget_tokens <= 1024) return "minimal";
    if (budget_tokens <= 4096) return "low";
    if (budget_tokens <= 12288) return "medium";
    if (budget_tokens <= 32768) return "high";
    return "xhigh";
}

// Build canonical JSON for a ChatMessage (for RequestLogStore prefix dedup!)
std::string canonical_log_msg_json(const ChatMessage& m, const std::vector<std::string>& part_img_files,
                                   const std::vector<std::pair<int, int>>& part_img_dims) {
    std::ostringstream oss;
    oss << "{\"role\":\"" << HttpServer::json_escape(m.role) << "\"";
    if (!m.name.empty()) oss << ",\"name\":\"" << HttpServer::json_escape(m.name) << "\"";
    if (!m.tool_call_id.empty()) oss << ",\"tool_call_id\":\"" << HttpServer::json_escape(m.tool_call_id) << "\"";
    if (!m.reasoning_content.empty()) oss << ",\"reasoning_content\":\"" << HttpServer::json_escape(m.reasoning_content) << "\"";
    if (!m.parts.empty()) {
        oss << ",\"content\":[";
        size_t img_cursor = 0;
        for (size_t i = 0; i < m.parts.size(); ++i) {
            if (i) oss << ",";
            const auto& p = m.parts[i];
            if (p.type == "image" || p.type == "input_image" || p.type == "image_url") {
                const std::string fn = (img_cursor < part_img_files.size()) ? part_img_files[img_cursor] : "";
                const int w = (img_cursor < part_img_dims.size()) ? part_img_dims[img_cursor].first : 0;
                const int h = (img_cursor < part_img_dims.size()) ? part_img_dims[img_cursor].second : 0;
                ++img_cursor;
                oss << "{\"type\":\"image_ref\",\"file\":\"" << HttpServer::json_escape(fn)
                    << "\",\"width\":" << w << ",\"height\":" << h << "}";
            } else {
                oss << "{\"type\":\"text\",\"text\":\"" << HttpServer::json_escape(p.text) << "\"}";
            }
        }
        oss << "]";
    } else {
        oss << ",\"content\":\"" << HttpServer::json_escape(m.content) << "\"";
    }
    if (!m.tool_calls.empty()) {
        oss << ",\"tool_calls\":[";
        for (size_t i = 0; i < m.tool_calls.size(); ++i) {
            if (i) oss << ",";
            const auto& tc = m.tool_calls[i];
            oss << "{\"id\":\"" << HttpServer::json_escape(tc.id) << "\",\"name\":\""
                << HttpServer::json_escape(tc.name) << "\",\"arguments\":"
                << (tc.arguments_json.empty() ? "{}" : tc.arguments_json) << "}";
        }
        oss << "]";
    }
    oss << "}";
    return oss.str();
}

SockType create_bound_listener(const std::string& host, int port, std::string* err) {
    SockType ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == kInvalidSock) {
        if (err) *err = "socket() failed";
        return kInvalidSock;
    }
    int opt = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (host == "0.0.0.0" || host.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            close_sock(ls);
            if (err) *err = "Invalid bind host: " + host;
            return kInvalidSock;
        }
    }

    if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_sock(ls);
        if (err) *err = "bind() failed on " + host + ":" + std::to_string(port);
        return kInvalidSock;
    }
    if (listen(ls, 128) != 0) {
        close_sock(ls);
        if (err) *err = "listen() failed";
        return kInvalidSock;
    }
    return ls;
}

}  // namespace

// =============================================================================
// Auto-VRAM Total Context Pool Sizing
// =============================================================================
AutoContextBudget compute_auto_context_budget(
    const InklingConfig& cfg,
    bool enable_dspark,
    int resident_local_slots,
    int max_prefill_chunk,
    int explicit_max_total_tokens,
    size_t explicit_kv_mib,
    size_t wddm_headroom_mib,
    bool use_k4v4,
    size_t host_kv_mib,
    bool global_k3v3,
    int dspark_kv_window,
    int dspark_window_seqs,
    bool use_local_bf16) {
    AutoContextBudget res{};
    size_t free_b = 0, total_b = 0;
    if (!ops::query_device_memory(free_b, total_b)) {
        free_b = 2048ULL * 1024ULL * 1024ULL;
        total_b = 16384ULL * 1024ULL * 1024ULL;
    }
    res.free_vram_before_pool_bytes = free_b;
    res.total_vram_bytes = total_b;

    const KvLayout layout = KvLayout::from_config(cfg, use_k4v4, global_k3v3, use_local_bf16);
    const size_t per_local_slot = layout.local_ring_full_bytes() + 2ULL * layout.conv_state_bytes;
    const size_t local_slots_bytes = static_cast<size_t>(std::max(1, resident_local_slots)) * per_local_slot;

    const size_t runner_scratch_est =
        16ULL * 1024ULL * 1024ULL +
        static_cast<size_t>(std::max(1, max_prefill_chunk)) * 124ULL * 1024ULL +
        (enable_dspark ? (18ULL * 1024ULL * 1024ULL + static_cast<size_t>(std::max(1, max_prefill_chunk)) * 18ULL * 1024ULL) : 0ULL);

    // Note: drafter->init() releases ~18.6 MiB of init-only drafter weights right after folding Markov LM head,
    // and DSpark scratch uses a disjoint ingest/draft union (~15 MiB total), so net permanent DSpark fixed overhead
    // above pre-init free_b is ~50 MiB + 8 MiB per resident local slot + 4 KiB per prefill chunk token.
    const size_t dspark_fixed_est =
        enable_dspark ? (50ULL * 1024ULL * 1024ULL +
                         static_cast<size_t>(std::max(1, resident_local_slots)) * 8ULL * 1024ULL * 1024ULL +
                         static_cast<size_t>(std::max(1, max_prefill_chunk)) * 4ULL * 1024ULL) : 0ULL;
    const size_t eff_headroom_mib =
        (wddm_headroom_mib == 512)
            ? (ops::is_unified_memory() ? 2048ULL : 215ULL)
            : wddm_headroom_mib;
    const size_t wddm_headroom = eff_headroom_mib * 1024ULL * 1024ULL;

    res.reserved_headroom_bytes = local_slots_bytes + runner_scratch_est + dspark_fixed_est + wddm_headroom;

    const size_t target_blk_bytes = layout.global_block_bytes();
    const size_t dspark_one_blk_bytes = static_cast<size_t>(kDsparkBlockTokens) *
                                        static_cast<size_t>(cfg.mtp.num_key_value_heads) * 144ULL;
    // Full-context DSpark: one layer-1 block per target block. Windowed DSpark: a fixed pool.
    const bool dspark_windowed = enable_dspark && dspark_kv_window > 0;
    const size_t dspark_blk_bytes = (enable_dspark && !dspark_windowed) ? dspark_one_blk_bytes : 0ULL;
    const size_t dspark_window_bytes =
        dspark_windowed ? static_cast<size_t>(dspark_window_seq_blocks(dspark_kv_window, std::max(8, max_prefill_chunk))) *
                              static_cast<size_t>(std::max(1, dspark_window_seqs)) * dspark_one_blk_bytes
                        : 0ULL;
    const size_t combined_blk_bytes = target_blk_bytes + dspark_blk_bytes;

    size_t avail_for_kv = (free_b > res.reserved_headroom_bytes) ? (free_b - res.reserved_headroom_bytes) : (64ULL * 1024ULL * 1024ULL);
    // On Apple Silicon unified memory, greedily pre-allocating & zeroing 100% of
    // recommendedMaxWorkingSetSize (~36 GiB on 48 GiB M4 Pro) faults pages into RAM and triggers swap.
    // Use 6 GiB auto-KV cap on >=32 GiB Macs (~700K k4v4 tokens out-of-the-box while preserving >=18 GiB
    // OS headroom) and 3 GiB cap on smaller unified-memory Macs. Users can still override via --kv-mib.
    if (ops::is_unified_memory() && explicit_kv_mib == 0) {
        const size_t unified_cap_bytes =
            (total_b >= 22ULL * 1024ULL * 1024ULL * 1024ULL)
                ? (6144ULL * 1024ULL * 1024ULL)
                : (3072ULL * 1024ULL * 1024ULL);
        if (avail_for_kv > unified_cap_bytes) {
            avail_for_kv = unified_cap_bytes;
        }
    }
    avail_for_kv = (avail_for_kv > dspark_window_bytes + 64ULL * combined_blk_bytes)
                       ? (avail_for_kv - dspark_window_bytes)
                       : 64ULL * combined_blk_bytes;
    size_t host_blocks = (host_kv_mib > 0) ? ((host_kv_mib * 1024ULL * 1024ULL) / target_blk_bytes) : 0ULL;

    if (enable_dspark && host_blocks > 0) {
        const size_t dspark_for_host = host_blocks * dspark_blk_bytes;
        if (avail_for_kv > dspark_for_host + 64ULL * combined_blk_bytes) {
            avail_for_kv -= dspark_for_host;
        } else {
            const size_t max_dspark_host_blks = (avail_for_kv > 64ULL * combined_blk_bytes)
                                                    ? ((avail_for_kv - 64ULL * combined_blk_bytes) / dspark_blk_bytes)
                                                    : 0ULL;
            host_blocks = std::min(host_blocks, max_dspark_host_blks);
            avail_for_kv -= host_blocks * dspark_blk_bytes;
        }
    }

    size_t max_safe_vram_blocks = std::max<size_t>(64, avail_for_kv / combined_blk_bytes);
    size_t chosen_vram_blocks = max_safe_vram_blocks;
    size_t chosen_host_blocks = host_blocks;

    if (explicit_max_total_tokens > 0) {
        size_t req_blocks = static_cast<size_t>((explicit_max_total_tokens + kKvBlockTokens - 1) / kKvBlockTokens);
        if (req_blocks <= max_safe_vram_blocks) {
            chosen_vram_blocks = req_blocks;
            chosen_host_blocks = 0;
        } else {
            chosen_vram_blocks = max_safe_vram_blocks;
            chosen_host_blocks = std::min(host_blocks, req_blocks - chosen_vram_blocks);
        }
    } else if (explicit_kv_mib > 0) {
        size_t req_blocks = (explicit_kv_mib * 1024ULL * 1024ULL) / target_blk_bytes;
        chosen_vram_blocks = std::min(req_blocks, max_safe_vram_blocks);
    }
    chosen_vram_blocks = std::max<size_t>(64, chosen_vram_blocks);

    const size_t total_blocks = chosen_vram_blocks + chosen_host_blocks;
    res.max_total_context_tokens = static_cast<int>(total_blocks * kKvBlockTokens);
    res.target_kv_vram_bytes = chosen_vram_blocks * target_blk_bytes;
    res.host_kv_bytes = chosen_host_blocks * target_blk_bytes;
    res.dspark_kv_vram_bytes = dspark_windowed ? dspark_window_bytes : total_blocks * dspark_blk_bytes;
    return res;
}

static std::string sched_profile_json(const SchedProfileStats& p) {
    std::ostringstream o;
    o << "{\"iterations\":" << p.iterations;
    for (int w = 2; w <= 4; ++w) {
        const double n = static_cast<double>(std::max<uint64_t>(1, p.fused_rounds[w]));
        o << ",\"fused" << w << "_rounds\":" << p.fused_rounds[w]
          << ",\"fused" << w << "_gpu_ms_avg\":" << p.fused_gpu_ms[w] / n
          << ",\"fused" << w << "_post_ms_avg\":" << p.fused_post_ms[w] / n
          << ",\"fused" << w << "_iter_ms_avg\":" << p.fused_iter_ms[w] / n
          << ",\"fused" << w << "_gpu_ms_sum\":" << p.fused_gpu_ms[w]
          << ",\"fused" << w << "_post_ms_sum\":" << p.fused_post_ms[w]
          << ",\"fused" << w << "_iter_ms_sum\":" << p.fused_iter_ms[w];
    }
    o << ",\"fused4_iter_hist_edges_ms\":[90,110,130,150,200,300,500],\"fused4_iter_hist\":[";
    for (int b = 0; b < SchedProfileStats::kHistBins; ++b) o << (b ? "," : "") << p.fused_iter_hist[b];
    o << "],\"fused4_iter_max_ms\":" << p.fused_iter_max_ms
      << ",\"single_decode_steps\":" << p.single_decode_steps
      << ",\"single_decode_ms_sum\":" << p.single_decode_ms
      << ",\"prefill_steps\":" << p.prefill_steps
      << ",\"prefill_ms_sum\":" << p.prefill_ms
      << ",\"prefill_steps_interleaved\":" << p.prefill_steps_interleaved
      << ",\"rr_iters_multi\":" << p.rr_iters_multi
      << ",\"rr_reason_prefill\":" << p.rr_reason_prefill
      << ",\"rr_reason_ineligible\":" << p.rr_reason_ineligible
      << ",\"rr_reason_blocks\":" << p.rr_reason_blocks
      << ",\"rr_reason_width\":" << p.rr_reason_width
      << ",\"admit_ms_sum\":" << p.admit_ms
      << ",\"finish_ms_sum\":" << p.finish_ms
      << ",\"finishes\":" << p.finishes
      << ",\"graph_captures\":" << p.graph_captures
      << ",\"graph_capture_ms_sum\":" << p.graph_capture_ms << "}";
    return o.str();
}

// =============================================================================
// Continuous Dynamic Total-Context-Pool Scheduler (ZERO fixed --parallel cap!)
// =============================================================================
ContinuousScheduler::ContinuousScheduler(ModelRunner& runner,
                                         DSparkDrafter* drafter,
                                         DynamicKvPool& pool,
                                         PrefixCache& pcache,
                                         const BpeTokenizer& tok,
                                         const InklingConfig& cfg,
                                         const ServerConfig& scfg,
                                         VisionEncoder* vision)
    : runner_(runner), drafter_(drafter), vision_(vision), pool_(pool), pcache_(pcache),
      tok_(tok), cfg_(cfg), scfg_(scfg),
      max_active_requests_(std::max(0, scfg.max_active_requests)) {
    const size_t pool_cap = pool_.stats().max_tokens_capacity();
    max_context_tokens_ = (scfg_.max_total_context_tokens > 0)
                              ? std::min<size_t>(static_cast<size_t>(scfg_.max_total_context_tokens), pool_cap)
                              : pool_cap;
    max_pool_blocks_ = max_context_tokens_ / kKvBlockTokens;
    runner_.set_prefix_cache(&pcache_);
    if (const char* e = std::getenv("INK4060_SCHED_LEGACY"); e && std::string(e) == "1") {
        sched_legacy_ = true;
        std::printf("[SCHED] INK4060_SCHED_LEGACY=1: legacy fused-path rules\n");
    }
    if (const char* e = std::getenv("INK4060_ROUND_PROFILE"); e && std::string(e) == "1" && drafter_) {
        rprof_ = std::make_unique<RoundProfiler>();
        runner_.set_round_profiler(rprof_.get());
        drafter_->set_round_profiler(rprof_.get());
        std::printf("[SCHED] INK4060_ROUND_PROFILE=1: per-round profile (adds one event sync per round)\n");
    }
    if (const char* e = std::getenv("INK4060_SCHED_TRACE"); e && *e) {
        sched_trace_ = std::fopen(e, "w");
        if (sched_trace_) {
            std::fprintf(sched_trace_, "t_ms kind ways gpu_ms post_ms prefill_ms single_ms finish_ms admit_ms iter_ms emitted active prefilling captures ctx_tokens\n");
            std::printf("[SCHED] per-iteration trace -> %s\n", e);
        }
    }
}

ContinuousScheduler::~ContinuousScheduler() {
    stop();
    if (rprof_) {
        runner_.set_round_profiler(nullptr);
        if (drafter_) drafter_->set_round_profiler(nullptr);
    }
    if (sched_trace_) {
        std::fclose(sched_trace_);
        sched_trace_ = nullptr;
    }
}

void ContinuousScheduler::start() {
    if (running_.exchange(true)) return;
    worker_ = std::thread(&ContinuousScheduler::worker_loop, this);
}

void ContinuousScheduler::stop() {
    if (!running_.exchange(false)) return;
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void ContinuousScheduler::set_max_active_requests(int n) {
    max_active_requests_.store(std::max(0, n));
    cv_.notify_all();
}

uint64_t ContinuousScheduler::enqueue(std::shared_ptr<InferenceRequest> req) {
    if (req->id == 0) req->id = next_req_id_.fetch_add(1);
    const uint64_t id = req->id;
    {
        std::lock_guard<std::mutex> lk(mu_);
        pending_.push_back(std::move(req));
    }
    {
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        ++total_requests_;
    }
    cv_.notify_one();
    return id;
}

ServerMetricsSnapshot ContinuousScheduler::metrics() const {
    ServerMetricsSnapshot snap{};
    {
        std::lock_guard<std::mutex> lk(mu_);
        snap.queued_requests = pending_.size();
    }
    {
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        snap.total_requests = total_requests_;
        snap.completed_requests = completed_requests_;
        snap.failed_requests = failed_requests_;
        snap.active_requests = active_requests_;
        snap.active_context_tokens = active_context_tokens_;
        snap.max_context_tokens = max_context_tokens_;
        snap.total_prompt_tokens = total_prompt_tokens_;
        snap.total_reused_tokens = total_reused_tokens_;
        snap.total_generated_tokens = total_generated_tokens_;
        snap.total_images_encoded = total_images_encoded_;
        snap.vision_available = (vision_ != nullptr && vision_->is_available());
        snap.last_prefill_tps = last_prefill_tps_;
        snap.last_decode_tps = last_decode_tps_;
        snap.last_stream_decode_tps = last_stream_decode_tps_;
        snap.last_decode_ways = last_decode_ways_;
        snap.dspark_stats = dspark_stats_;
        snap.sched = sched_;
    }
    snap.sched.graph_captures = DecodeCudaGraph::total_captures();
    snap.sched.graph_capture_ms = DecodeCudaGraph::total_capture_ms();
    snap.kv_stats = pool_.stats();
    snap.prefix_stats = pcache_.stats();
    query_gpu_vram_mib(snap.vram_used_mib, snap.vram_total_mib);
    query_gpu_telemetry(snap);
    return snap;
}

size_t ContinuousScheduler::reserved_blocks_for_job(const ActiveJob& j) const {
    const size_t base_toks = std::max<size_t>(
        static_cast<size_t>(j.seq.num_tokens),
        std::max<size_t>(j.req->prompt_ids.size(), j.all_tokens.size()));
    const size_t rem_gen = (j.req->max_tokens > j.timings.completion_tokens)
                               ? static_cast<size_t>(j.req->max_tokens - j.timings.completion_tokens)
                               : 0ULL;
    const size_t cushion = std::min<size_t>(rem_gen, 256ULL) + 8ULL;
    const size_t blks = (base_toks + cushion + kKvBlockTokens - 1) / kKvBlockTokens;
    return std::min(blks, max_pool_blocks_);
}

size_t ContinuousScheduler::reserved_blocks_for_request(const InferenceRequest& req) const {
    const size_t prompt_len = req.prompt_ids.size();
    const size_t cushion = std::min<size_t>(static_cast<size_t>(std::max(0, req.max_tokens)), 256ULL) + 8ULL;
    const size_t blks = (prompt_len + cushion + kKvBlockTokens - 1) / kKvBlockTokens;
    return std::min(blks, max_pool_blocks_);
}

void ContinuousScheduler::try_admit_locked(std::vector<std::unique_ptr<ActiveJob>>& active,
                                           std::deque<std::unique_ptr<ActiveJob>>& paused) {
    auto active_reserved_blocks = [&]() -> size_t {
        size_t sum = 0;
        for (const auto& j : active) sum += reserved_blocks_for_job(*j);
        return sum;
    };

    const int max_act_cfg = max_active_requests_.load();
    const size_t max_active = (max_act_cfg > 0) ? static_cast<size_t>(max_act_cfg) : SIZE_MAX;

    // 1. Resume preempted in-flight jobs (dropping any whose client disconnected)
    while (!paused.empty()) {
        if (paused.front()->req->cancelled.load()) {
            auto drop = std::move(paused.front());
            paused.pop_front();
            finish_job(*drop, "error", "client_disconnected");
            continue;
        }
        if (active.size() >= max_active) return;
        const auto& pj = paused.front();
        const size_t need_blks = reserved_blocks_for_job(*pj);
        const size_t cur_blks = active_reserved_blocks();
        if (!active.empty() && cur_blks + need_blks > max_pool_blocks_) {
            return;
        }
        auto job = std::move(paused.front());
        paused.pop_front();

        job->seq.virtual_slot_id = pool_.acquire_virtual_slot();
        const size_t target_len = job->resuming_prefill
                                      ? (job->all_tokens.size() > 1 ? job->all_tokens.size() - 1 : 0)
                                      : job->req->prompt_ids.size();
        const auto& key_src = job->resuming_prefill ? job->all_cache_keys
                                                    : (job->req->cache_key_ids.empty() ? job->req->prompt_ids : job->req->cache_key_ids);
        PrefixAcquireResult acq{};
        if (target_len > 1 && key_src.size() >= target_len - 1) {
            std::vector<int32_t> probe(key_src.begin(), key_src.begin() + static_cast<ptrdiff_t>(target_len - 1));
            acq = pcache_.acquire_prefix(probe, job->seq);
        }
        job->prefill_cursor = acq.reused_tokens;
        if (job->use_dspark && drafter_) {
            drain_pending_async_ingest();
            bool restored_dspark = false;
            if (acq.reused_tokens > 0 && key_src.size() >= static_cast<size_t>(acq.reused_tokens)) {
                const uint64_t ph = DSparkDrafter::hash_prefix_tokens(key_src.data(), static_cast<size_t>(acq.reused_tokens));
                restored_dspark = drafter_->restore_prefix_checkpoint(ph, job->dseq, acq.reused_tokens);
            }
            if (!restored_dspark) {
                const size_t dneed = drafter_->seq_blocks_needed(static_cast<size_t>(target_len) + 256);
                if (drafter_->free_global_blocks() >= dneed) {
                    drafter_->reset_seq(job->dseq, job->prefill_cursor);
                } else {
                    drafter_->release_seq(job->dseq);
                    job->use_dspark = false;
                }
            }
        }
        active.push_back(std::move(job));
    }

    // 2. Admit newly pending requests
    while (!pending_.empty()) {
        auto req = pending_.front();
        if (req->cancelled.load()) {
            pending_.pop_front();
            if (req->on_event) {
                RequestTimings empty{};
                req->on_event("", true, "error", empty, "client_disconnected");
            }
            continue;
        }
        if (active.size() >= max_active) break;
        const size_t prompt_len = req->prompt_ids.size();
        if (prompt_len == 0 || prompt_len + 16 > max_context_tokens_) {
            pending_.pop_front();
            if (req->on_event) {
                RequestTimings empty{};
                req->on_event("", true, "error", empty,
                              "Prompt length exceeds total dynamic context pool capacity");
            }
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            ++failed_requests_;
            continue;
        }

        const size_t cur_blks = active_reserved_blocks();
        const size_t req_blks = reserved_blocks_for_request(*req);
        if (!active.empty() && cur_blks + req_blks > max_pool_blocks_) {
            break;
        }

        pending_.pop_front();

        auto job = std::make_unique<ActiveJob>();
        job->req = req;
        job->seq.seq_id = req->id;
        job->seq.virtual_slot_id = pool_.acquire_virtual_slot();
        job->use_dspark = req->use_dspark && (drafter_ != nullptr) && drafter_->is_ready();
#if defined(INK4060_BACKEND_METAL)
        if (job->use_dspark && !metal_multi_dspark_enabled() && (!active.empty() || !pending_.empty())) {
            job->use_dspark = false;
        }
#endif
        job->timings.prompt_tokens = static_cast<int>(prompt_len);
        job->timings.used_dspark = job->use_dspark;
        job->all_tokens = req->prompt_ids;
        job->all_cache_keys = req->cache_key_ids.empty() ? req->prompt_ids : req->cache_key_ids;
        if (req->sampling.has_penalties()) {
            // Seed frequency counts from trailing prompt window (excluding special control tokens!)
            const size_t start_k = (req->prompt_ids.size() > 4096) ? (req->prompt_ids.size() - 4096) : 0;
            for (size_t k = start_k; k < req->prompt_ids.size(); ++k) {
                if (!tok_.is_special_token(req->prompt_ids[k])) {
                    ++job->token_counts[req->prompt_ids[k]];
                }
            }
        }
        for (const auto& st : req->stop_strings) {
            job->max_stop_len = std::max(job->max_stop_len, st.size());
        }
        job->prefill_t0 = std::chrono::steady_clock::now();

        PrefixAcquireResult acq{};
        if (prompt_len > 1) {
            std::vector<int32_t> probe(job->all_cache_keys.begin(), job->all_cache_keys.begin() + static_cast<ptrdiff_t>(prompt_len - 1));
            acq = pcache_.acquire_prefix(probe, job->seq);
        }
        job->prefill_cursor = acq.reused_tokens;
        job->last_decode_ckpt_tokens = acq.reused_tokens;
        job->timings.reused_tokens = acq.reused_tokens;
        if (job->use_dspark) {
            drain_pending_async_ingest();
            bool restored_dspark = false;
            if (acq.reused_tokens > 0 && job->all_cache_keys.size() >= static_cast<size_t>(acq.reused_tokens)) {
                const uint64_t ph = DSparkDrafter::hash_prefix_tokens(job->all_cache_keys.data(), static_cast<size_t>(acq.reused_tokens));
                restored_dspark = drafter_->restore_prefix_checkpoint(ph, job->dseq, acq.reused_tokens);
            }
            if (!restored_dspark) {
                const size_t dneed = drafter_->seq_blocks_needed((prompt_len > static_cast<size_t>(acq.reused_tokens)
                                           ? prompt_len - static_cast<size_t>(acq.reused_tokens)
                                           : 16ULL) + 64ULL);
                if (drafter_->free_global_blocks() >= dneed) {
                    drafter_->reset_seq(job->dseq, job->prefill_cursor);
                } else {
                    job->use_dspark = false;
                    job->timings.used_dspark = false;
                }
            }
        }

        {
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            total_prompt_tokens_ += prompt_len;
            total_reused_tokens_ += static_cast<uint64_t>(acq.reused_tokens);
        }
        active.push_back(std::move(job));
    }
}

bool ContinuousScheduler::ensure_vram_headroom(std::vector<std::unique_ptr<ActiveJob>>& active,
                                               std::deque<std::unique_ptr<ActiveJob>>& paused,
                                               size_t& active_idx,
                                               size_t need_blocks) {
    if (need_blocks == 0) return true;
    auto free_blks = [&]() { return pool_.stats().free_blocks(); };
    if (free_blks() >= need_blocks) return true;

    pcache_.evict_vram_to_ram(need_blocks - free_blks(), nullptr);
    if (free_blks() >= need_blocks) return true;

    while (free_blks() < need_blocks && active.size() > 1) {
        drain_pending_async_ingest();
        size_t victim_idx = (active.size() - 1 != active_idx) ? (active.size() - 1) : (active.size() - 2);
        auto victim = std::move(active[victim_idx]);
        active.erase(active.begin() + static_cast<ptrdiff_t>(victim_idx));
        if (victim_idx < active_idx) --active_idx;

        if (victim->seq.num_tokens >= kKvBlockTokens &&
            (victim->seq.num_tokens % kKvBlockTokens) == 0 &&
            victim->all_cache_keys.size() >= static_cast<size_t>(victim->seq.num_tokens)) {
            std::vector<int32_t> aligned_slice(victim->all_cache_keys.begin(),
                                               victim->all_cache_keys.begin() + victim->seq.num_tokens);
            pcache_.insert_checkpoint(aligned_slice, victim->seq);
            if (victim->use_dspark && drafter_ && victim->dseq.has_f_rnn &&
                victim->dseq.ctx_origin == 0 && victim->dseq.abs_len() == victim->seq.num_tokens) {
                std::unordered_set<uint64_t> prot_packs;
                uint64_t prot_ckpt = 0;
                pcache_.collect_prefix_ssd_protection(aligned_slice, prot_packs, prot_ckpt);
                const uint64_t ph = DSparkDrafter::hash_prefix_tokens(aligned_slice.data(), aligned_slice.size());
                (void)drafter_->save_prefix_checkpoint(ph, victim->dseq, 512ULL * 1024 * 1024, victim->seq.num_tokens,
                                                       &prot_packs, prot_ckpt);
                pcache_.reconcile_ssd_evictions();
            }
        }
        if (victim->use_dspark && drafter_) {
            drafter_->release_seq(victim->dseq);
        }
        victim->seq.release_all(pool_);
        victim->resuming_prefill = victim->prefill_done;
        victim->prefill_cursor = 0;
        paused.push_front(std::move(victim));

        if (free_blks() < need_blocks) {
            pcache_.evict_vram_to_ram(need_blocks - free_blks(), nullptr);
        }
    }
    return free_blks() >= need_blocks;
}

bool ContinuousScheduler::emit_delta_with_stop_and_utf8(ActiveJob& job,
                                                        bool& finished,
                                                        std::string& finish_reason,
                                                        std::string& err) {
    if (!job.pending_utf8.empty()) {
        std::string valid = HttpServer::extract_valid_utf8_prefix(job.pending_utf8);
        job.generated_text += valid;
    }

    if (!job.req->stop_strings.empty() && job.generated_text.size() > job.emitted_text_len) {
        size_t earliest = std::string::npos;
        std::string matched_st;
        if (find_stop_sequence_match(job.generated_text, job.emitted_text_len,
                                     job.req->stop_strings, earliest, matched_st)) {
            job.generated_text.resize(earliest);
            job.pending_utf8.clear();
            job.timings.matched_stop_sequence = matched_st;
            finished = true;
            finish_reason = "stop";
        }
    }

    size_t emit_end = job.generated_text.size();
    if (finished) {
        if (!job.pending_utf8.empty()) {
            job.generated_text += "\xEF\xBF\xBD";
            job.pending_utf8.clear();
            emit_end = job.generated_text.size();
        }
    } else if (job.max_stop_len > 1 && emit_end > job.emitted_text_len) {
        const size_t hold = job.max_stop_len - 1;
        size_t target = (emit_end > hold) ? (emit_end - hold) : 0;
        if (target < job.emitted_text_len) target = job.emitted_text_len;
        while (target > job.emitted_text_len &&
               (static_cast<unsigned char>(job.generated_text[target]) & 0xC0u) == 0x80u) {
            --target;
        }
        emit_end = target;
    }

    if (emit_end > job.emitted_text_len && job.req->on_event) {
        std::string delta = job.generated_text.substr(job.emitted_text_len, emit_end - job.emitted_text_len);
        job.emitted_text_len = emit_end;
        if (!job.req->on_event(delta, false, "", job.timings, "")) {
            err = "client_disconnected";
            return false;
        }
    }
    return true;
}

void ContinuousScheduler::reprobe_prefix_cache_if_zero(ActiveJob& job) {
    if (job.resuming_prefill || job.prefill_cursor != 0) return;
    const int total_p = static_cast<int>(job.req->prompt_ids.size());
    if (total_p <= 1 || job.all_cache_keys.size() < static_cast<size_t>(total_p)) return;
    std::vector<int32_t> probe(job.all_cache_keys.begin(),
                               job.all_cache_keys.begin() + static_cast<ptrdiff_t>(total_p - 1));
    const PrefixAcquireResult acq = pcache_.acquire_prefix(probe, job.seq);
    if (acq.reused_tokens <= 0) return;
    job.prefill_cursor = acq.reused_tokens;
    job.last_decode_ckpt_tokens = std::max(job.last_decode_ckpt_tokens, acq.reused_tokens);
    job.timings.reused_tokens = acq.reused_tokens;
    if (job.req->system_prefix_aligned > 0 && job.prefill_cursor >= job.req->system_prefix_aligned) {
        job.sys_ckpt_saved = true;
    }
    if (job.shared_ckpt_target > 0 && job.prefill_cursor >= job.shared_ckpt_target) {
        job.shared_ckpt_saved = true;
    }
    if (job.use_dspark && drafter_) {
        bool restored_dspark = false;
        if (job.all_cache_keys.size() >= static_cast<size_t>(acq.reused_tokens)) {
            const uint64_t ph = DSparkDrafter::hash_prefix_tokens(
                job.all_cache_keys.data(), static_cast<size_t>(acq.reused_tokens));
            restored_dspark = drafter_->restore_prefix_checkpoint(ph, job.dseq, acq.reused_tokens);
        }
        if (!restored_dspark) {
            const size_t rem_p = (total_p > acq.reused_tokens)
                                     ? static_cast<size_t>(total_p - acq.reused_tokens) : 16ULL;
            const size_t dneed = drafter_->seq_blocks_needed(rem_p + 64ULL);
            if (drafter_->free_global_blocks() >= dneed) {
                drafter_->reset_seq(job.dseq, job.prefill_cursor);
            } else {
                drafter_->release_seq(job.dseq);
                job.use_dspark = false;
                job.timings.used_dspark = false;
            }
        }
    }
    std::lock_guard<std::mutex> mlk(metrics_mu_);
    total_reused_tokens_ += static_cast<uint64_t>(acq.reused_tokens);
}

bool ContinuousScheduler::step_prefill(ActiveJob& job, std::string& err) {
    if (job.req->cancelled.load()) {
        err = "client_disconnected";
        return false;
    }
    // Drain any in-flight async DSpark ingest (from step_decode_plain_multi / step_decode)
    // before prefill/reprobe touches shared DSpark staging or d_f_rnn_multi_[0].
    drain_pending_async_ingest();

    if (!job.req->images.empty()) {
        if (job.encoded_image_flags.size() != job.req->images.size()) {
            job.encoded_image_flags.assign(job.req->images.size(), 0);
        }
        const int max_img_toks = max_image_tokens();
        for (size_t idx = 0; idx < job.req->images.size(); ++idx) {
            if (job.encoded_image_flags[idx]) continue;
            const auto& pimg = job.req->images[idx];
            if (pimg.start_pos + pimg.expected_tokens <= job.prefill_cursor) continue;
            if (!vision_ || !vision_->is_available()) {
                err = "Model does not have vision weights loaded";
                return false;
            }
            EncodedImage enc{};
            if (!vision_->encode_image(pimg.rgb, enc,
                                       runner_.scratch_slab(), runner_.scratch_vram_bytes(),
                                       max_img_toks, &err)) {
                return false;
            }
            if (enc.num_tokens != pimg.expected_tokens) {
                err = "VisionEncoder token count mismatch (" + std::to_string(enc.num_tokens) +
                      " vs expected " + std::to_string(pimg.expected_tokens) + ")";
                return false;
            }
            ImageEmbedSpan span{};
            span.start_pos = pimg.start_pos;
            span.num_tokens = enc.num_tokens;
            span.bf16_embeds = std::move(enc.bf16_embeds);
            span.content_hash = enc.content_hash;
            job.image_embeds.push_back(std::move(span));
            job.encoded_image_flags[idx] = 1;
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            ++total_images_encoded_;
        }
    }
    const std::vector<ImageEmbedSpan>* img_ptr = job.image_embeds.empty() ? nullptr : &job.image_embeds;

    if (job.resuming_prefill) {
        const auto& toks = job.all_tokens;
        const int target_total = (toks.size() > 1) ? static_cast<int>(toks.size() - 1) : 0;
        if (job.prefill_cursor >= target_total) {
            job.resuming_prefill = false;
            return true;
        }
        const int target_end = std::min(target_total, job.prefill_cursor + scfg_.prefill_chunk_tokens);
        const int chunk = target_end - job.prefill_cursor;
        const bool is_last_resume = (target_end == target_total);

        bool ok = false;
        if (job.use_dspark && drafter_) {
            const size_t dneed = static_cast<size_t>((chunk + kDsparkBlockTokens - 1) / kDsparkBlockTokens) + 1ULL;
            if (drafter_->free_global_blocks() < dneed) {
                drafter_->release_seq(job.dseq);
                job.use_dspark = false;
            }
        }
        if (job.use_dspark && drafter_) {
            auto tap_cb = [&](const bf16_t* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
                const bool is_last_sub = (pos0 + cnt == target_end);
                return drafter_->ingest_context_taps(job.dseq, d_taps, pos0, cnt, is_last_sub, cerr);
            };
            ok = runner_.prefill_with_taps(job.seq, toks.data() + job.prefill_cursor, chunk,
                                           false, tap_cb, nullptr, nullptr, &err, img_ptr);
        } else {
            ok = runner_.prefill(job.seq, toks.data() + job.prefill_cursor, chunk,
                                 false, nullptr, nullptr, &err, img_ptr);
        }
        if (!ok) return false;
        job.prefill_cursor = target_end;
        if (is_last_resume) job.resuming_prefill = false;
        return true;
    }

    const auto& pids = job.req->prompt_ids;
    const int total_p = static_cast<int>(pids.size());

    // Singleflight / leader-first re-probe: if another concurrent request finished prefilling
    // a shared prefix while this job was waiting at cursor 0, adopt the new checkpoint immediately!
    reprobe_prefix_cache_if_zero(job);

    if (job.prefill_cursor >= total_p) {
        job.seq.release_all(pool_);
        job.seq.virtual_slot_id = pool_.acquire_virtual_slot();
        job.prefill_cursor = 0;
        job.timings.reused_tokens = 0;
        if (job.use_dspark && drafter_) drafter_->reset_seq(job.dseq, 0);
        if (!job.req->images.empty()) {
            const int max_img_toks = max_image_tokens();
            for (size_t idx = 0; idx < job.req->images.size(); ++idx) {
                if (job.encoded_image_flags[idx]) continue;
                const auto& pimg = job.req->images[idx];
                if (!vision_ || !vision_->is_available()) {
                    err = "Model does not have vision weights loaded";
                    return false;
                }
                EncodedImage enc{};
                if (!vision_->encode_image(pimg.rgb, enc,
                                           runner_.scratch_slab(), runner_.scratch_vram_bytes(),
                                           max_img_toks, &err)) {
                    return false;
                }
                if (enc.num_tokens != pimg.expected_tokens) {
                    err = "VisionEncoder token count mismatch";
                    return false;
                }
                ImageEmbedSpan span{};
                span.start_pos = pimg.start_pos;
                span.num_tokens = enc.num_tokens;
                span.bf16_embeds = std::move(enc.bf16_embeds);
                span.content_hash = enc.content_hash;
                job.image_embeds.push_back(std::move(span));
                job.encoded_image_flags[idx] = 1;
                std::lock_guard<std::mutex> mlk(metrics_mu_);
                ++total_images_encoded_;
            }
            img_ptr = job.image_embeds.empty() ? nullptr : &job.image_embeds;
        }
    }

    const int orig_cursor = job.prefill_cursor;
    // Only skip the prompt_aligned split on a TRUE warm cache-hit tail (never on the final chunk of a cold prefill!).
    const bool warm_small_tail = (job.timings.reused_tokens > 0 &&
                                  orig_cursor == job.timings.reused_tokens &&
                                  (total_p - orig_cursor) <= 256);
    while (true) {
        int target_end = std::min(total_p, job.prefill_cursor + scfg_.prefill_chunk_tokens);
        bool do_ckpt = false;
        const int prompt_aligned = ((total_p - 1) / kKvBlockTokens) * kKvBlockTokens;
        if (!job.shared_ckpt_saved && job.shared_ckpt_target >= kKvBlockTokens &&
            job.shared_ckpt_target < total_p &&
            job.prefill_cursor < job.shared_ckpt_target &&
            target_end >= job.shared_ckpt_target) {
            target_end = job.shared_ckpt_target;
            do_ckpt = true;
            job.shared_ckpt_saved = true;
            if (job.shared_ckpt_target >= job.req->system_prefix_aligned) {
                job.sys_ckpt_saved = true;
            }
        } else if (!job.sys_ckpt_saved && job.req->system_prefix_aligned >= kKvBlockTokens &&
                   job.req->system_prefix_aligned < total_p &&
                   job.prefill_cursor < job.req->system_prefix_aligned &&
                   target_end >= job.req->system_prefix_aligned) {
            target_end = job.req->system_prefix_aligned;
            do_ckpt = true;
            job.sys_ckpt_saved = true;
        } else if (!warm_small_tail &&
                   prompt_aligned >= kKvBlockTokens &&
                   prompt_aligned < total_p &&
                   job.prefill_cursor < prompt_aligned &&
                   target_end >= prompt_aligned) {
            target_end = prompt_aligned;
            do_ckpt = true;
        }

        const int chunk = target_end - job.prefill_cursor;
        const bool is_final_chunk = (target_end == total_p);
        std::vector<float> logits;
        const bool need_logits = is_final_chunk && job.req->sampling.needs_host_sampling();

        if (job.use_dspark && drafter_) {
            const size_t dneed = static_cast<size_t>((chunk + kDsparkBlockTokens - 1) / kDsparkBlockTokens) + 1ULL;
            if (drafter_->free_global_blocks() < dneed) {
                drafter_->release_seq(job.dseq);
                job.use_dspark = false;
                job.timings.used_dspark = false;
            }
        }

        bool ok = false;
        if (job.use_dspark) {
            auto tap_cb = [&](const bf16_t* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
                // Always update f_rnn at chunk end (~0.01ms) so even mid-prefill cancel preserves DSpark checkpoint!
                const bool need_f_rnn = (pos0 + cnt == target_end);
                return drafter_->ingest_context_taps(job.dseq, d_taps, pos0, cnt, need_f_rnn, cerr);
            };
            ok = runner_.prefill_with_taps(job.seq, pids.data() + job.prefill_cursor, chunk,
                                           is_final_chunk, tap_cb, &job.next_token,
                                           need_logits ? &logits : nullptr, &err, img_ptr);
        } else {
            ok = runner_.prefill(job.seq, pids.data() + job.prefill_cursor, chunk,
                                 is_final_chunk, &job.next_token,
                                 need_logits ? &logits : nullptr, &err, img_ptr);
        }
        if (!ok) return false;

        job.prefill_cursor = target_end;

        if (do_ckpt && job.all_cache_keys.size() >= static_cast<size_t>(target_end)) {
            std::vector<int32_t> ckpt_slice(job.all_cache_keys.begin(), job.all_cache_keys.begin() + target_end);
            pcache_.insert_checkpoint(ckpt_slice, job.seq);
            job.last_decode_ckpt_tokens = std::max(job.last_decode_ckpt_tokens, target_end);
            if (job.use_dspark && drafter_ && job.dseq.has_f_rnn &&
                job.dseq.ctx_origin == 0 && job.dseq.abs_len() == target_end) {
                std::unordered_set<uint64_t> prot_packs;
                uint64_t prot_ckpt = 0;
                pcache_.collect_prefix_ssd_protection(ckpt_slice, prot_packs, prot_ckpt);
                const uint64_t ph = DSparkDrafter::hash_prefix_tokens(ckpt_slice.data(), ckpt_slice.size());
                (void)drafter_->save_prefix_checkpoint(ph, job.dseq, 512ULL * 1024 * 1024, target_end,
                                                       &prot_packs, prot_ckpt);
                pcache_.reconcile_ssd_evictions();
            }
        }

        if (is_final_chunk) {
            if (need_logits) {
                job.next_token = ModelRunner::sample_logits_host(
                    logits.data(), cfg_.unpadded_vocab_size, job.req->sampling, 0,
                    job.req->sampling.has_penalties() ? &job.token_counts : nullptr);
            }
            job.timings.prompt_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - job.prefill_t0).count();
            const int eval_p = std::max(0, job.timings.prompt_tokens - job.timings.reused_tokens);
            if (job.timings.prompt_ms > 0.0 && eval_p > 0) {
                std::lock_guard<std::mutex> mlk(metrics_mu_);
                last_prefill_tps_ = eval_p * 1000.0 / job.timings.prompt_ms;
            }
            job.prefill_done = true;

            if (job.next_token != cfg_.eos_token_id && job.req->max_tokens > 0) {
                job.all_tokens.push_back(job.next_token);
                job.all_cache_keys.push_back(job.next_token);
                if (job.req->sampling.has_penalties() && !tok_.is_special_token(job.next_token)) {
                    ++job.token_counts[job.next_token];
                }
                ++job.timings.completion_tokens;
                job.pending_utf8 += tok_.decode_token(job.next_token, false);
                job.decode_t0 = std::chrono::steady_clock::now();
                job.decode_started = true;
                bool first_fin = (job.timings.completion_tokens >= job.req->max_tokens);
                std::string first_reason = first_fin ? "length" : "";
                if (!emit_delta_with_stop_and_utf8(job, first_fin, first_reason, err)) {
                    return false;
                }
                if (first_fin && first_reason == "stop") {
                    job.next_token = cfg_.eos_token_id;
                }
                std::lock_guard<std::mutex> mlk(metrics_mu_);
                ++total_generated_tokens_;
            }
            return true;
        }

        // If a checkpoint split stopped only 1..15 tokens before prompt end and the full prompt tail
        // fits within this prefill chunk's reserved headroom, finish the trailing sub-chunk immediately
        // instead of stalling behind other streams' prefill chunks.
        if (do_ckpt && !job.req->cancelled.load() &&
            (total_p - job.prefill_cursor) > 0 &&
            (total_p - job.prefill_cursor) < kKvBlockTokens &&
            (total_p - orig_cursor) <= scfg_.prefill_chunk_tokens) {
            continue;
        }
        return true;
    }
}

bool ContinuousScheduler::step_prefill_multi(std::vector<ActiveJob*>& batch_jobs,
                                             std::vector<bool>& fins,
                                             std::vector<std::string>& rsns,
                                             std::vector<std::string>& errs) {
    constexpr int kMaxS = ModelRunner::kMaxPlainMultiStreams;
    const int n_streams = static_cast<int>(batch_jobs.size());
    if (n_streams <= 0 || n_streams > kMaxS) return false;
    drain_pending_async_ingest();
    fins.assign(static_cast<size_t>(n_streams), false);
    rsns.assign(static_cast<size_t>(n_streams), "stop");
    errs.assign(static_cast<size_t>(n_streams), "");

    int pos0s[kMaxS] = {};
    int counts[kMaxS] = {};
    int32_t next_toks[kMaxS];
    for (int i = 0; i < kMaxS; ++i) next_toks[i] = -1;
    DSparkSeqState* dseqs[kMaxS] = {};
    ModelRunner::PrefillStreamSlice slices[kMaxS]{};
    bool any_dspark = false;
    size_t free_dblks = drafter_ ? drafter_->free_global_blocks() : 0;

    for (int s = 0; s < n_streams; ++s) {
        ActiveJob& jb = *batch_jobs[static_cast<size_t>(s)];
        const int total_p = static_cast<int>(jb.req->prompt_ids.size());
        const int cnt = total_p - jb.prefill_cursor;
        pos0s[s] = jb.prefill_cursor;
        counts[s] = cnt;
        if (jb.use_dspark && drafter_) {
#if defined(INK4060_BACKEND_METAL)
            if (n_streams >= 2 && !metal_multi_dspark_enabled()) {
                drafter_->release_seq(jb.dseq);
                jb.use_dspark = false;
                jb.timings.used_dspark = false;
            } else
#endif
            {
                const size_t dneed = static_cast<size_t>((cnt + kDsparkBlockTokens - 1) / kDsparkBlockTokens) + 1ULL;
                if (free_dblks >= dneed) {
                    free_dblks -= dneed;
                    dseqs[s] = &jb.dseq;
                    any_dspark = true;
                } else {
                    drafter_->release_seq(jb.dseq);
                    jb.use_dspark = false;
                    jb.timings.used_dspark = false;
                }
            }
        }
        slices[s].seq = &jb.seq;
        slices[s].tokens = jb.req->prompt_ids.data() + jb.prefill_cursor;
        slices[s].count = cnt;
        slices[s].sp = jb.req->sampling;
        slices[s].out_next_token = &next_toks[s];
        slices[s].out_logits = nullptr;
        slices[s].token_counts = jb.req->sampling.has_penalties() ? &jb.token_counts : nullptr;
    }

    std::string multi_err;
    bool taps_collected = false;
    if (!runner_.prefill_multi(slices, n_streams, any_dspark, &multi_err, &taps_collected)) {
        for (int s = 0; s < n_streams; ++s) errs[static_cast<size_t>(s)] = multi_err;
        return false;
    }
    if (any_dspark && drafter_) {
        std::string ing_err;
        if (!taps_collected ||
            !drafter_->ingest_multi_taps_variable(runner_, dseqs, pos0s, counts, n_streams, &ing_err, /*sync_after=*/true)) {
            for (int s = 0; s < n_streams; ++s) {
                ActiveJob& jb = *batch_jobs[static_cast<size_t>(s)];
                if (jb.use_dspark) {
                    drafter_->release_seq(jb.dseq);
                    jb.use_dspark = false;
                    jb.timings.used_dspark = false;
                }
            }
        }
    }

    const auto now_tp = std::chrono::steady_clock::now();
    bool all_ok = true;
    for (int s = 0; s < n_streams; ++s) {
        ActiveJob& jb = *batch_jobs[static_cast<size_t>(s)];
        const int total_p = static_cast<int>(jb.req->prompt_ids.size());
        jb.prefill_cursor = total_p;
        jb.prefill_done = true;
        jb.next_token = next_toks[s];
        jb.timings.prompt_ms = std::chrono::duration<double, std::milli>(now_tp - jb.prefill_t0).count();
        const int eval_p = std::max(0, jb.timings.prompt_tokens - jb.timings.reused_tokens);
        if (jb.timings.prompt_ms > 0.0 && eval_p > 0) {
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            last_prefill_tps_ = eval_p * 1000.0 / jb.timings.prompt_ms;
        }
        bool fin_s = false;
        std::string& rsn_s = rsns[static_cast<size_t>(s)];
        std::string& err_s = errs[static_cast<size_t>(s)];
        if (jb.next_token == cfg_.eos_token_id || jb.req->max_tokens <= 0) {
            fin_s = true;
            rsn_s = (jb.next_token == cfg_.eos_token_id) ? "stop" : "length";
        } else {
            jb.all_tokens.push_back(jb.next_token);
            jb.all_cache_keys.push_back(jb.next_token);
            if (jb.req->sampling.has_penalties() && !tok_.is_special_token(jb.next_token)) {
                ++jb.token_counts[jb.next_token];
            }
            ++jb.timings.completion_tokens;
            jb.pending_utf8 += tok_.decode_token(jb.next_token, false);
            jb.decode_t0 = now_tp;
            jb.decode_started = true;
            fin_s = (jb.timings.completion_tokens >= jb.req->max_tokens);
            rsn_s = fin_s ? "length" : "";
            if (!emit_delta_with_stop_and_utf8(jb, fin_s, rsn_s, err_s)) {
                all_ok = false;
            }
            if (fin_s && rsn_s == "stop") {
                jb.next_token = cfg_.eos_token_id;
            }
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            ++total_generated_tokens_;
        }
        fins[static_cast<size_t>(s)] = fin_s;
    }
    return all_ok;
}

void ContinuousScheduler::maybe_save_decode_checkpoint(ActiveJob& job) {
#if defined(INK4060_BACKEND_METAL)
    // On Metal with bf16swa (164 MiB/checkpoint), frequent 64-token mid-decode checkpoints stall
    // the GPU with synchronous memcpy + SSD write-through. Save checkpoints cleanly at prefill
    // completion, finish_job, preemption, and only every 512 decoded tokens on single-stream runs.
    constexpr int kDecodeCkptMinStep = 512;
#else
    constexpr int kDecodeCkptMinStep = 64;
#endif
    const int n = job.seq.num_tokens;
    if (n < kKvBlockTokens || (n % kKvBlockTokens) != 0) return;
    if (n < job.last_decode_ckpt_tokens + kDecodeCkptMinStep) return;
    // Strict invariant: only save when all_cache_keys[0..n-1] matches live KV/SWA/ShortConv at exact pos n.
    if (job.all_cache_keys.size() < static_cast<size_t>(n)) return;
    if (job.all_cache_keys.size() > static_cast<size_t>(n) + 1) return;

    std::vector<int32_t> aligned_slice(job.all_cache_keys.begin(), job.all_cache_keys.begin() + n);
    pcache_.insert_checkpoint(aligned_slice, job.seq);
    if (job.use_dspark && drafter_ && job.dseq.has_f_rnn &&
        job.dseq.ctx_origin == 0 && job.dseq.abs_len() == n) {
        drain_pending_async_ingest();
        std::unordered_set<uint64_t> prot_packs;
        uint64_t prot_ckpt = 0;
        pcache_.collect_prefix_ssd_protection(aligned_slice, prot_packs, prot_ckpt);
        const uint64_t ph = DSparkDrafter::hash_prefix_tokens(aligned_slice.data(), aligned_slice.size());
        (void)drafter_->save_prefix_checkpoint(ph, job.dseq, 512ULL * 1024 * 1024, n,
                                               &prot_packs, prot_ckpt);
        pcache_.reconcile_ssd_evictions();
    }
    job.last_decode_ckpt_tokens = n;
}

bool ContinuousScheduler::step_decode(ActiveJob& job, bool& finished, std::string& finish_reason, std::string& err) {
    if (job.req->cancelled.load()) {
        err = "client_disconnected";
        return false;
    }
    finished = false;
    if (job.next_token == cfg_.eos_token_id) {
        finished = true;
        finish_reason = "stop";
        return emit_delta_with_stop_and_utf8(job, finished, finish_reason, err);
    }
    if (job.timings.completion_tokens >= job.req->max_tokens) {
        finished = true;
        finish_reason = "length";
        return emit_delta_with_stop_and_utf8(job, finished, finish_reason, err);
    }
    if (job.seq.num_tokens + 8 >= static_cast<int>(max_context_tokens_)) {
        finished = true;
        finish_reason = "length";
        return emit_delta_with_stop_and_utf8(job, finished, finish_reason, err);
    }

    std::vector<int32_t> newly_emitted;
    const int rem_budget = job.req->max_tokens - job.timings.completion_tokens;
    if (job.use_dspark && drafter_) {
        const size_t cur_rel = static_cast<size_t>(std::max(0, job.seq.num_tokens - job.dseq.ctx_start));
        const size_t need_tot = (cur_rel + 8 + kDsparkBlockTokens - 1) / kDsparkBlockTokens;
        if (need_tot > job.dseq.global_blocks.size() &&
            drafter_->free_global_blocks() < (need_tot - job.dseq.global_blocks.size())) {
            drain_pending_async_ingest();
            drafter_->release_seq(job.dseq);
            job.use_dspark = false;
        }
    }
    // When token penalties are active, use exact per-token decode_step so frequency counts update strictly per token!
    const bool can_dspark = job.use_dspark && !job.req->sampling.has_penalties() &&
                            job.dseq.has_f_rnn && (job.dseq.ctx_origin <= 256) &&
                            (rem_budget >= 2) &&
                            (job.seq.num_tokens + 8 < static_cast<int>(max_context_tokens_));

    static const bool s_adapt_plain_1w = [] {
        const char* e = std::getenv("INK4060_ADAPT_PLAIN");
#if defined(INK4060_BACKEND_METAL)
        if (!e || e[0] == '\0') return true;
#else
        if (!e || e[0] == '\0') return false;
#endif
        return e[0] == '1' && e[1] == '\0';
    }();
    const bool use_plain_skip_1w = s_adapt_plain_1w && can_dspark &&
                                   (job.seq.num_tokens < 1024) && (job.dseq.plain_skip_rounds > 0);
    if (can_dspark && !use_plain_skip_1w) {
        // 1-way sync-bubble elimination: if the ONLY pending async ingest is THIS exact job's 1-way
        // speculative_step (zero PendingD2H), let DSparkDrafter::draft_block decide whether to enqueue
        // in FIFO order behind it without a 3rd stream_sync; otherwise drain unconditionally.
        if (pending_async_ingest_ && pending_async_ingest_owner_ != &job) {
            drain_pending_async_ingest();
        }
        if (job.seq.num_tokens >= 1024) job.dseq.plain_skip_rounds = 0;
        DSparkStats step_st{};
        if (!drafter_->speculative_step(runner_, job.seq, job.dseq, job.next_token,
                                        job.req->sampling, newly_emitted, &step_st, &err,
                                        0, &job.all_tokens)) {
            return false;
        }
        // speculative_step leaves 1-slot ingest_context_taps(..., sync_after=false) in flight (no PendingD2H).
        pending_async_ingest_ = true;
        pending_async_ingest_owner_ = &job;
        if (s_adapt_plain_1w && job.seq.num_tokens < 1024) {
            if (job.dseq.ema_accepted < 0.70f && step_st.total_accepted_drafts == 0) {
                job.dseq.plain_skip_rounds = 8;
            } else {
                job.dseq.plain_skip_rounds = 0;
            }
        }
        job.timings.draft_proposed += step_st.total_drafted;
        job.timings.draft_accepted += step_st.total_accepted_drafts;
        {
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            dspark_stats_.total_rounds += step_st.total_rounds;
            dspark_stats_.total_drafted += step_st.total_drafted;
            dspark_stats_.total_accepted_drafts += step_st.total_accepted_drafts;
            dspark_stats_.total_emitted += step_st.total_emitted;
        }
    } else {
        drain_pending_async_ingest();
        const int pos0_plain = job.seq.num_tokens;
        int32_t nxt = -1;
        if (!runner_.decode_step(job.seq, job.next_token, job.req->sampling, &nxt, nullptr, &err,
                                 job.req->sampling.has_penalties() ? &job.token_counts : nullptr,
                                 /*collect_taps=*/use_plain_skip_1w)) {
            return false;
        }
        if (use_plain_skip_1w) {
            --job.dseq.plain_skip_rounds;
            std::string ing_err;
            if (!runner_.d_tap_buf() ||
                !drafter_->ingest_context_taps(job.dseq, runner_.d_tap_buf(), pos0_plain, 1, true,
                                               &ing_err, /*sync_after=*/false)) {
                (void)ops::stream_sync(runner_.stream());
                pending_async_ingest_ = false;
                pending_async_ingest_owner_ = nullptr;
                drafter_->release_seq(job.dseq);
                job.use_dspark = false;
            } else {
                pending_async_ingest_ = true;
                pending_async_ingest_owner_ = nullptr;
            }
        }
        newly_emitted.push_back(nxt);
    }

    for (int32_t tok_id : newly_emitted) {
        job.next_token = tok_id;
        if (tok_id == cfg_.eos_token_id) {
            finished = true;
            finish_reason = "stop";
            break;
        }
        if (job.timings.completion_tokens >= job.req->max_tokens) {
            finished = true;
            finish_reason = "length";
            break;
        }
        job.all_tokens.push_back(tok_id);
        job.all_cache_keys.push_back(tok_id);
        if (job.req->sampling.has_penalties() && !tok_.is_special_token(tok_id)) {
            ++job.token_counts[tok_id];
        }
        ++job.timings.completion_tokens;
        job.pending_utf8 += tok_.decode_token(tok_id, false);
        {
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            ++total_generated_tokens_;
        }
        if (job.timings.completion_tokens >= job.req->max_tokens) {
            finished = true;
            finish_reason = "length";
            break;
        }
    }

    if (job.decode_started) {
        job.timings.predicted_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - job.decode_t0).count();
        if (job.max_concurrent_ways <= 1 && job.timings.predicted_ms > 5.0 && job.timings.completion_tokens > 1) {
            const double st_tps = (job.timings.completion_tokens - 1) * 1000.0 / job.timings.predicted_ms;
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            last_stream_decode_tps_ = st_tps;
            last_decode_tps_ = st_tps;
            last_decode_ways_ = 1;
        }
    }
    if (!emit_delta_with_stop_and_utf8(job, finished, finish_reason, err)) {
        return false;
    }
    if (!finished) {
        maybe_save_decode_checkpoint(job);
    }
    return true;
}

bool ContinuousScheduler::can_dspark_decode_job(ActiveJob& job) const {
    if (!job.prefill_done || job.resuming_prefill) return false;
    if (job.req->cancelled.load()) return false;
    if (job.next_token == cfg_.eos_token_id) return false;
    const int rem_budget = job.req->max_tokens - job.timings.completion_tokens;
    if (rem_budget < 2) return false;
    if (job.seq.num_tokens + 8 >= static_cast<int>(max_context_tokens_)) return false;
    if (!job.use_dspark || !drafter_ || job.req->sampling.has_penalties() || !job.dseq.has_f_rnn || job.dseq.ctx_origin > 256) {
        return false;
    }
    const size_t cur_rel = static_cast<size_t>(std::max(0, job.seq.num_tokens - job.dseq.ctx_start));
    const size_t need_tot = (cur_rel + 8 + kDsparkBlockTokens - 1) / kDsparkBlockTokens;
    if (need_tot > job.dseq.global_blocks.size() &&
        drafter_->free_global_blocks() < (need_tot - job.dseq.global_blocks.size()) + 2) {
        return false;
    }
    return true;
}

bool ContinuousScheduler::can_plain_decode_job(const ActiveJob& job) const {
    if (!job.prefill_done || job.resuming_prefill) return false;
    if (job.req->cancelled.load()) return false;
    if (job.next_token == cfg_.eos_token_id) return false;
    if (job.timings.completion_tokens >= job.req->max_tokens) return false;
    if (job.seq.num_tokens + 1 >= static_cast<int>(max_context_tokens_)) return false;
    // Never run plain multi-decode on a job that is still actively using DSpark (would desync dseq).
    const int rem_budget = job.req->max_tokens - job.timings.completion_tokens;
    const bool active_dspark = job.use_dspark && (drafter_ != nullptr) &&
                               !job.req->sampling.has_penalties() && job.dseq.has_f_rnn &&
                               (job.dseq.ctx_origin <= 256) && (rem_budget >= 2) &&
                               (job.seq.num_tokens + 8 < static_cast<int>(max_context_tokens_));
    if (active_dspark) return false;
    return true;
}

bool ContinuousScheduler::step_decode_multi(std::vector<ActiveJob*>& batch_jobs,
                                            std::vector<bool>& fins,
                                            std::vector<std::string>& rsns,
                                            std::vector<std::string>& errs,
                                            int max_ns_override) {
    const int n_streams = static_cast<int>(batch_jobs.size());
    if (n_streams <= 0 || n_streams > 4) return false;
    drain_pending_async_ingest();
    fins.assign(static_cast<size_t>(n_streams), false);
    rsns.assign(static_cast<size_t>(n_streams), "stop");
    errs.assign(static_cast<size_t>(n_streams), "");

    std::vector<int32_t> newly[4];
    DSparkStats sts[4]{};
    DSparkDrafter::SpeculativeStreamItem items[4]{};
    for (int s = 0; s < n_streams; ++s) {
        ActiveJob& jb = *batch_jobs[static_cast<size_t>(s)];
        jb.max_concurrent_ways = std::max(jb.max_concurrent_ways, n_streams);
        items[s].seq = &jb.seq;
        items[s].dseq = &jb.dseq;
        items[s].anchor = jb.next_token;
        items[s].sp = jb.req->sampling;
        items[s].out_emitted = &newly[s];
        items[s].stats = &sts[s];
        items[s].history = &jb.all_tokens;
    }

    const auto round_t0 = std::chrono::steady_clock::now();
    std::string multi_err;
    if (!drafter_->speculative_step_multi(runner_, items, n_streams, &multi_err, max_ns_override)) {
        for (int s = 0; s < n_streams; ++s) errs[static_cast<size_t>(s)] = multi_err;
        return false;
    }
    const auto round_t1 = std::chrono::steady_clock::now();
    const double round_ms = std::chrono::duration<double, std::milli>(round_t1 - round_t0).count();
    last_multi_gpu_ms_ = round_ms;

    uint64_t sum_rounds = 0, sum_drafted = 0, sum_accepted = 0, sum_emitted = 0, sum_ng_d = 0, sum_ng_a = 0;
    for (int s = 0; s < n_streams; ++s) {
        ActiveJob& jb = *batch_jobs[static_cast<size_t>(s)];
        jb.timings.draft_proposed += sts[s].total_drafted;
        jb.timings.draft_accepted += sts[s].total_accepted_drafts;
        sum_rounds += sts[s].total_rounds;
        sum_drafted += sts[s].total_drafted;
        sum_accepted += sts[s].total_accepted_drafts;
        sum_emitted += sts[s].total_emitted;
        sum_ng_d += sts[s].ngram_drafted;
        sum_ng_a += sts[s].ngram_accepted;
    }
    {
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        dspark_stats_.total_rounds += sum_rounds;
        dspark_stats_.total_drafted += sum_drafted;
        dspark_stats_.total_accepted_drafts += sum_accepted;
        dspark_stats_.total_emitted += sum_emitted;
        dspark_stats_.ngram_drafted += sum_ng_d;
        dspark_stats_.ngram_accepted += sum_ng_a;
    }

    auto commit_emitted = [&](ActiveJob& job, const std::vector<int32_t>& newly_toks,
                              bool& finished, std::string& finish_reason, std::string& err) -> bool {
        for (int32_t tok_id : newly_toks) {
            job.next_token = tok_id;
            if (tok_id == cfg_.eos_token_id) {
                finished = true;
                finish_reason = "stop";
                break;
            }
            if (job.timings.completion_tokens >= job.req->max_tokens) {
                finished = true;
                finish_reason = "length";
                break;
            }
            job.all_tokens.push_back(tok_id);
            job.all_cache_keys.push_back(tok_id);
            ++job.timings.completion_tokens;
            job.pending_utf8 += tok_.decode_token(tok_id, false);
            {
                std::lock_guard<std::mutex> mlk(metrics_mu_);
                ++total_generated_tokens_;
            }
            if (job.timings.completion_tokens >= job.req->max_tokens) {
                finished = true;
                finish_reason = "length";
                break;
            }
        }
        if (job.decode_started) {
            job.timings.predicted_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - job.decode_t0).count();
        }
        return emit_delta_with_stop_and_utf8(job, finished, finish_reason, err);
    };

    bool all_ok = true;
    double sum_stream_tps = 0.0;
    int valid_streams = 0;
    for (int s = 0; s < n_streams; ++s) {
        ActiveJob& jb = *batch_jobs[static_cast<size_t>(s)];
        bool fin_s = false;
        const bool ok_s = commit_emitted(jb, newly[s], fin_s,
                                         rsns[static_cast<size_t>(s)], errs[static_cast<size_t>(s)]);
        fins[static_cast<size_t>(s)] = fin_s;
        if (!ok_s) all_ok = false;
#if defined(INK4060_BACKEND_METAL)
        // Skip inline mid-decode checkpoints during active multi-way bursts (checkpoints are still
        // persisted at prefill completion, finish_job, and preemption without stalling all 8 streams).
        else if (!fin_s && n_streams <= 1) maybe_save_decode_checkpoint(jb);
#else
        else if (!fin_s) maybe_save_decode_checkpoint(jb);
#endif
        if (jb.timings.predicted_ms > 5.0 && jb.timings.completion_tokens > 1) {
            sum_stream_tps += (jb.timings.completion_tokens - 1) * 1000.0 / jb.timings.predicted_ms;
            ++valid_streams;
        }
    }

    if (valid_streams > 0) {
        const double avg_stream_tps = sum_stream_tps / valid_streams;
        const double total_tps = avg_stream_tps * n_streams;
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        int max_batch_w = n_streams;
        for (int s = 0; s < n_streams; ++s) {
            max_batch_w = std::max(max_batch_w, batch_jobs[static_cast<size_t>(s)]->max_concurrent_ways);
        }
        if (n_streams >= max_batch_w) {
            last_stream_decode_tps_ = avg_stream_tps;
            last_decode_tps_ = total_tps;
            last_decode_ways_ = n_streams;
        }
    } else if (round_ms > 0.5 && sum_emitted > 0) {
        const double inst_tot_tps = static_cast<double>(sum_emitted) * 1000.0 / round_ms;
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        last_decode_tps_ = inst_tot_tps;
        last_stream_decode_tps_ = inst_tot_tps / n_streams;
        last_decode_ways_ = n_streams;
    }
    last_multi_emitted_ = sum_emitted;
    last_multi_post_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - round_t1).count();
    return all_ok;
}

bool ContinuousScheduler::step_decode_plain_multi(std::vector<ActiveJob*>& batch_jobs,
                                                  std::vector<bool>& fins,
                                                  std::vector<std::string>& rsns,
                                                  std::vector<std::string>& errs,
                                                  bool keep_dspark_synced,
                                                  bool sync_ingest) {
    constexpr int kMaxS = ModelRunner::kMaxPlainMultiStreams;
    const int n_streams = static_cast<int>(batch_jobs.size());
    if (n_streams <= 0 || n_streams > kMaxS) return false;
    fins.assign(static_cast<size_t>(n_streams), false);
    rsns.assign(static_cast<size_t>(n_streams), "stop");
    errs.assign(static_cast<size_t>(n_streams), "");

    int32_t next_toks[kMaxS];
    for (int i = 0; i < kMaxS; ++i) next_toks[i] = -1;
    int pos0s[kMaxS] = {};
    DSparkSeqState* dseqs[kMaxS] = {};
    ModelRunner::PlainDecodeStreamItem items[kMaxS]{};
    for (int s = 0; s < n_streams; ++s) {
        ActiveJob& jb = *batch_jobs[static_cast<size_t>(s)];
        jb.max_concurrent_ways = std::max(jb.max_concurrent_ways, n_streams);
        pos0s[s] = jb.seq.num_tokens;
        dseqs[s] = (keep_dspark_synced && jb.use_dspark) ? &jb.dseq : nullptr;
        items[s].seq = &jb.seq;
        items[s].token_id = jb.next_token;
        items[s].sp = jb.req->sampling;
        items[s].out_next_token = &next_toks[s];
        items[s].out_logits = nullptr;
        items[s].token_counts = jb.req->sampling.has_penalties() ? &jb.token_counts : nullptr;
    }

    const auto round_t0 = std::chrono::steady_clock::now();
    std::string multi_err;
    bool taps_collected = false;
    if (!runner_.decode_step_multi(items, n_streams, &multi_err,
                                   /*collect_taps=*/keep_dspark_synced && drafter_ != nullptr,
                                   &taps_collected)) {
        // Keep pending_async_ingest_ intact on pre-sync failure so finish_job still drains safely (#124).
        for (int s = 0; s < n_streams; ++s) errs[static_cast<size_t>(s)] = multi_err;
        return false;
    }
    // decode_step_multi completed a full stream_sync(), draining any previous async ingest.
    pending_async_ingest_ = false;
    pending_async_ingest_owner_ = nullptr;
    bool need_sync_ingest = sync_ingest;
    if (keep_dspark_synced && !need_sync_ingest) {
        for (int s = 0; s < n_streams; ++s) {
            const ActiveJob& jb = *batch_jobs[static_cast<size_t>(s)];
            if (next_toks[s] == cfg_.eos_token_id ||
                jb.timings.completion_tokens + 1 >= jb.req->max_tokens) {
                need_sync_ingest = true;
                break;
            }
        }
    }
    if (keep_dspark_synced && drafter_) {
        std::string ing_err;
        if (!taps_collected ||
            !drafter_->ingest_multi_taps_1tok(runner_, dseqs, pos0s, n_streams, &ing_err, need_sync_ingest)) {
            if (!need_sync_ingest) (void)ops::stream_sync(runner_.stream());
            for (int s = 0; s < n_streams; ++s) {
                ActiveJob& jb = *batch_jobs[static_cast<size_t>(s)];
                if (jb.use_dspark) {
                    drafter_->release_seq(jb.dseq);
                    jb.use_dspark = false;
                }
            }
        } else if (!need_sync_ingest) {
            pending_async_ingest_ = true;
            pending_async_ingest_owner_ = nullptr;
        }
    }
    const auto round_t1 = std::chrono::steady_clock::now();
    const double round_ms = std::chrono::duration<double, std::milli>(round_t1 - round_t0).count();
    last_multi_gpu_ms_ = round_ms;

    bool all_ok = true;
    uint64_t sum_emitted = 0;
    double sum_stream_tps = 0.0;
    int valid_streams = 0;
    for (int s = 0; s < n_streams; ++s) {
        ActiveJob& jb = *batch_jobs[static_cast<size_t>(s)];
        bool fin_s = false;
        std::string& rsn_s = rsns[static_cast<size_t>(s)];
        std::string& err_s = errs[static_cast<size_t>(s)];
        const int32_t tok_id = next_toks[s];
        jb.next_token = tok_id;
        if (tok_id == cfg_.eos_token_id) {
            fin_s = true;
            rsn_s = "stop";
        } else if (jb.timings.completion_tokens >= jb.req->max_tokens) {
            fin_s = true;
            rsn_s = "length";
        } else {
            jb.all_tokens.push_back(tok_id);
            jb.all_cache_keys.push_back(tok_id);
            if (jb.req->sampling.has_penalties() && !tok_.is_special_token(tok_id)) {
                ++jb.token_counts[tok_id];
            }
            ++jb.timings.completion_tokens;
            ++sum_emitted;
            jb.pending_utf8 += tok_.decode_token(tok_id, false);
            {
                std::lock_guard<std::mutex> mlk(metrics_mu_);
                ++total_generated_tokens_;
            }
            if (jb.timings.completion_tokens >= jb.req->max_tokens) {
                fin_s = true;
                rsn_s = "length";
            }
        }
        if (jb.decode_started) {
            jb.timings.predicted_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - jb.decode_t0).count();
        }
        const bool ok_s = emit_delta_with_stop_and_utf8(jb, fin_s, rsn_s, err_s);
        fins[static_cast<size_t>(s)] = fin_s;
        if (!ok_s) all_ok = false;
#if defined(INK4060_BACKEND_METAL)
        // Skip inline mid-decode checkpoints during active multi-way bursts (checkpoints are still
        // persisted at prefill completion, finish_job, and preemption without stalling all 8 streams).
        else if (!fin_s && n_streams <= 1) maybe_save_decode_checkpoint(jb);
#else
        else if (!fin_s) maybe_save_decode_checkpoint(jb);
#endif
        if (jb.timings.predicted_ms > 5.0 && jb.timings.completion_tokens > 1) {
            sum_stream_tps += (jb.timings.completion_tokens - 1) * 1000.0 / jb.timings.predicted_ms;
            ++valid_streams;
        }
    }
    // Guarantee no async pending_d2h f_rnn copy can outlive a finishing/errored ActiveJob!
    if (keep_dspark_synced && !need_sync_ingest) {
        bool any_done = !all_ok;
        for (int s = 0; s < n_streams && !any_done; ++s) {
            if (fins[static_cast<size_t>(s)] || !errs[static_cast<size_t>(s)].empty()) any_done = true;
        }
        if (any_done) {
            (void)ops::stream_sync(runner_.stream());
            pending_async_ingest_ = false;
            pending_async_ingest_owner_ = nullptr;
        }
    }

    if (valid_streams > 0) {
        const double avg_stream_tps = sum_stream_tps / valid_streams;
        const double total_tps = avg_stream_tps * n_streams;
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        int max_batch_w = n_streams;
        for (int s = 0; s < n_streams; ++s) {
            max_batch_w = std::max(max_batch_w, batch_jobs[static_cast<size_t>(s)]->max_concurrent_ways);
        }
        if (n_streams >= max_batch_w) {
            last_stream_decode_tps_ = avg_stream_tps;
            last_decode_tps_ = total_tps;
            last_decode_ways_ = n_streams;
        }
    } else if (round_ms > 0.5 && sum_emitted > 0) {
        const double inst_tot_tps = static_cast<double>(sum_emitted) * 1000.0 / round_ms;
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        last_decode_tps_ = inst_tot_tps;
        last_stream_decode_tps_ = inst_tot_tps / n_streams;
        last_decode_ways_ = n_streams;
    }
    last_multi_emitted_ = sum_emitted;
    last_multi_post_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - round_t1).count();
    return all_ok;
}

bool ContinuousScheduler::step_decode_pair(ActiveJob& jobA, bool& finA, std::string& rsnA, std::string& errA,
                                           ActiveJob& jobB, bool& finB, std::string& rsnB, std::string& errB) {
    std::vector<ActiveJob*> batch = {&jobA, &jobB};
    std::vector<bool> fins;
    std::vector<std::string> rsns, errs;
    const bool ok = step_decode_multi(batch, fins, rsns, errs);
    finA = (fins.size() > 0) ? fins[0] : false;
    finB = (fins.size() > 1) ? fins[1] : false;
    rsnA = (rsns.size() > 0) ? rsns[0] : "stop";
    rsnB = (rsns.size() > 1) ? rsns[1] : "stop";
    errA = (errs.size() > 0) ? errs[0] : "";
    errB = (errs.size() > 1) ? errs[1] : "";
    return ok;
}

void ContinuousScheduler::drain_pending_async_ingest() {
    if (pending_async_ingest_) {
        (void)ops::stream_sync(runner_.stream());
        pending_async_ingest_ = false;
        pending_async_ingest_owner_ = nullptr;
    }
}

void ContinuousScheduler::finish_job(ActiveJob& job, const std::string& finish_reason, const std::string& err_msg) {
    // Guarantee any in-flight async f_rnn D2H copy finishes before reading/destroying ActiveJob.
    drain_pending_async_ingest();
    if (job.decode_started) {
        job.timings.predicted_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - job.decode_t0).count();
        if (job.max_concurrent_ways <= 1 && job.timings.predicted_ms > 0.0 && job.timings.completion_tokens > 1) {
            const double st_tps = (job.timings.completion_tokens - 1) * 1000.0 / job.timings.predicted_ms;
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            last_stream_decode_tps_ = st_tps;
            last_decode_tps_ = st_tps;
            last_decode_ways_ = 1;
        }
    }
    if (err_msg.empty()) {
        bool fin_true = true;
        std::string rsn = finish_reason;
        std::string flush_err;
        (void)emit_delta_with_stop_and_utf8(job, fin_true, rsn, flush_err);
    }

    // Preserve already-prefilled aligned prefix in PrefixCache (+ DSparkPrefixCache) on BOTH
    // normal completion AND client_disconnected cancel (zero wasted prefill work)!
    const bool keep_prefix = err_msg.empty() || (err_msg == "client_disconnected");
    if (keep_prefix && job.seq.num_tokens >= kKvBlockTokens &&
        (job.seq.num_tokens % kKvBlockTokens) == 0 &&
        job.all_cache_keys.size() >= static_cast<size_t>(job.seq.num_tokens)) {
        std::vector<int32_t> aligned_slice(job.all_cache_keys.begin(), job.all_cache_keys.begin() + job.seq.num_tokens);
        pcache_.insert_checkpoint(aligned_slice, job.seq);
        if (job.use_dspark && drafter_ && job.dseq.has_f_rnn &&
            job.dseq.ctx_origin == 0 && job.dseq.abs_len() == job.seq.num_tokens) {
            std::unordered_set<uint64_t> prot_packs;
            uint64_t prot_ckpt = 0;
            pcache_.collect_prefix_ssd_protection(aligned_slice, prot_packs, prot_ckpt);
            const uint64_t ph = DSparkDrafter::hash_prefix_tokens(aligned_slice.data(), aligned_slice.size());
            (void)drafter_->save_prefix_checkpoint(ph, job.dseq, 512ULL * 1024 * 1024, job.seq.num_tokens,
                                                   &prot_packs, prot_ckpt);
            pcache_.reconcile_ssd_evictions();
        }
    }

    if (job.use_dspark && drafter_) {
        drafter_->release_seq(job.dseq);
    }
    job.seq.release_all(pool_);

    if (job.req->on_event) {
        job.req->on_event("", true, finish_reason, job.timings, err_msg);
    }
    std::lock_guard<std::mutex> mlk(metrics_mu_);
    if (err_msg.empty()) ++completed_requests_;
    else ++failed_requests_;
}

void ContinuousScheduler::worker_loop() {
    std::vector<std::unique_ptr<ActiveJob>> active;
    std::deque<std::unique_ptr<ActiveJob>> paused;

    using Clk = std::chrono::steady_clock;
    auto ms_since = [](Clk::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clk::now() - t0).count();
    };
    auto is_prefilling = [](const ActiveJob& j) { return !j.prefill_done || j.resuming_prefill; };

    // Loop profiler: values of the current iteration; published under metrics_mu_ at the start of the next one.
    const Clk::time_point loop_t0 = Clk::now();
    Clk::time_point it_t0{};
    bool have_prev = false;
    char it_kind = 'I';
    int it_ways = 0;
    double it_gpu_ms = 0.0, it_post_ms = 0.0, it_prefill_ms = 0.0, it_finish_ms = 0.0, it_admit_ms = 0.0;
    double it_single_ms = 0.0;
    uint64_t it_emitted = 0, it_prefill_steps = 0, it_single_steps = 0, it_finishes = 0;
    size_t it_active = 0, it_prefilling = 0, it_ctx = 0;
    int it_rr_reason = 0;  // 0 none, 1 prefill, 2 ineligible, 3 blocks, 4 width
    bool it_interleaved = false;

    auto finish_and_readmit = [&](size_t idx, const std::string& reason, const std::string& err_msg) {
        const Clk::time_point f0 = Clk::now();
        finish_job(*active[idx], reason, err_msg);
        active.erase(active.begin() + static_cast<ptrdiff_t>(idx));
        ++it_finishes;
        {
            std::lock_guard<std::mutex> lk(mu_);
            try_admit_locked(active, paused);
        }
        {
            size_t tot_toks = 0;
            for (const auto& j : active) tot_toks += static_cast<size_t>(j->seq.num_tokens);
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            active_requests_ = active.size();
            active_context_tokens_ = tot_toks;
        }
        it_finish_ms += ms_since(f0);
    };

    while (running_.load()) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (active.empty() && paused.empty() && pending_.empty()) {
                cv_.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return !running_.load() || !pending_.empty();
                });
                if (!running_.load()) break;
            }
        }
        const Clk::time_point now_t0 = Clk::now();
        const double prev_iter_ms = have_prev ? std::chrono::duration<double, std::milli>(now_t0 - it_t0).count() : 0.0;
        if (have_prev && sched_trace_) {
            std::fprintf(sched_trace_, "%.3f %c %d %.3f %.3f %.3f %.3f %.3f %.3f %.3f %llu %zu %zu %llu %zu\n",
                         std::chrono::duration<double, std::milli>(it_t0 - loop_t0).count(), it_kind, it_ways,
                         it_gpu_ms, it_post_ms, it_prefill_ms, it_single_ms, it_finish_ms, it_admit_ms, prev_iter_ms,
                         static_cast<unsigned long long>(it_emitted), it_active, it_prefilling,
                         static_cast<unsigned long long>(DecodeCudaGraph::total_captures()), it_ctx);
            if ((sched_.iterations & 63ULL) == 0) std::fflush(sched_trace_);
        }
        it_t0 = now_t0;

        {
            std::lock_guard<std::mutex> lk(mu_);
            try_admit_locked(active, paused);
        }

        {
            size_t tot_toks = 0;
            for (const auto& j : active) tot_toks += static_cast<size_t>(j->seq.num_tokens);
            it_ctx = tot_toks;
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            active_requests_ = active.size();
            active_context_tokens_ = tot_toks;
            // Publish the previous iteration.
            if (have_prev) {
                SchedProfileStats& sp = sched_;
                ++sp.iterations;
                if (it_kind == 'F' && it_ways >= 2) {
                    const int w_bin = std::min(it_ways, 4);
                    ++sp.fused_rounds[w_bin];
                    sp.fused_gpu_ms[w_bin] += it_gpu_ms;
                    sp.fused_post_ms[w_bin] += it_post_ms;
                    sp.fused_iter_ms[w_bin] += prev_iter_ms;
                    if (w_bin == 4) {
                        static const double kEdges[SchedProfileStats::kHistBins - 1] = {90, 110, 130, 150, 200, 300, 500};
                        int b = 0;
                        while (b < SchedProfileStats::kHistBins - 1 && prev_iter_ms >= kEdges[b]) ++b;
                        ++sp.fused_iter_hist[b];
                        sp.fused_iter_max_ms = std::max(sp.fused_iter_max_ms, prev_iter_ms);
                    }
                }
                sp.single_decode_steps += it_single_steps;
                sp.single_decode_ms += it_single_ms;
                sp.prefill_steps += it_prefill_steps;
                sp.prefill_ms += it_prefill_ms;
                if (it_interleaved) sp.prefill_steps_interleaved += it_prefill_steps;
                if (it_kind == 'R' && it_active >= 2) {
                    ++sp.rr_iters_multi;
                    if (it_rr_reason == 1) ++sp.rr_reason_prefill;
                    else if (it_rr_reason == 2) ++sp.rr_reason_ineligible;
                    else if (it_rr_reason == 3) ++sp.rr_reason_blocks;
                    else if (it_rr_reason == 4) ++sp.rr_reason_width;
                }
                sp.admit_ms += it_admit_ms;
                sp.finish_ms += it_finish_ms;
                sp.finishes += it_finishes;
            }
        }
        it_kind = active.empty() ? 'I' : 'R';
        it_ways = 0;
        it_gpu_ms = it_post_ms = it_prefill_ms = it_finish_ms = it_single_ms = 0.0;
        it_emitted = it_prefill_steps = it_single_steps = it_finishes = 0;
        it_rr_reason = 0;
        it_interleaved = false;
        it_active = active.size();
        it_prefilling = 0;
        for (const auto& j : active) it_prefilling += is_prefilling(*j) ? 1 : 0;
        have_prev = !active.empty();
        it_admit_ms = ms_since(now_t0);

        const size_t res_slots = std::max<size_t>(1, pool_.stats().max_local_slots);
        // When a fused round ran, the round-robin pass below only serves the jobs that were not in it
        // (prefill chunks, or decode jobs that cannot use the fused DSpark path this iteration).
        bool rest_only = false;
        std::vector<const ActiveJob*> fused_set;
        bool ran_wide_plain = false;
        // Metal Wide Batched Plain Decode fast path: on unified memory (kMaxPlainMultiStreams == 8),
        // default ways >= 2 directly to zero-overhead Batched Plain (5..8 when INK4060_MULTI_DSPARK=1),
        // detaching DSpark state cleanly so multi-way batches pay zero calibration or tap-ingest tax.
        if constexpr (ModelRunner::kMaxPlainMultiStreams > 4) {
#if defined(INK4060_BACKEND_METAL)
            const size_t min_wide_ways = metal_multi_dspark_enabled() ? 5 : 2;
#else
            const size_t min_wide_ways = 5;
#endif
            if (active.size() >= min_wide_ways && res_slots >= min_wide_ways) {
                const size_t max_wide = std::min<size_t>(static_cast<size_t>(ModelRunner::kMaxPlainMultiStreams), res_slots);
                std::vector<size_t> wide_idx;
                std::vector<ActiveJob*> wide_jobs;
                wide_idx.reserve(max_wide);
                wide_jobs.reserve(max_wide);
                size_t wide_need_blks = 0;
                bool any_wide_dspark = false;
                for (size_t idx = 0; idx < active.size() && wide_jobs.size() < max_wide; ++idx) {
                    const ActiveJob& j = *active[idx];
                    if (is_prefilling(j) || j.req->cancelled.load()) continue;
                    if (j.next_token == cfg_.eos_token_id) continue;
                    if (j.timings.completion_tokens >= j.req->max_tokens) continue;
                    if (j.seq.num_tokens + 1 >= static_cast<int>(max_context_tokens_)) continue;
                    const int next_end = j.seq.num_tokens + 1;
                    const size_t tot_blks = static_cast<size_t>((next_end + kKvBlockTokens - 1) / kKvBlockTokens);
                    const size_t need_b = (tot_blks > j.seq.global_blocks.size()) ? (tot_blks - j.seq.global_blocks.size()) : 0;
                    wide_need_blks += need_b;
                    if (j.use_dspark && drafter_) any_wide_dspark = true;
                    wide_idx.push_back(idx);
                    wide_jobs.push_back(active[idx].get());
                }
                if (wide_jobs.size() >= min_wide_ways && pool_.stats().free_blocks() >= wide_need_blks) {
                    std::vector<std::pair<int, size_t>> order;
                    order.reserve(wide_jobs.size());
                    for (size_t k = 0; k < wide_jobs.size(); ++k) {
                        int ps = pool_.bound_phys_slot(wide_jobs[k]->seq.virtual_slot_id);
                        order.push_back({ps < 0 ? 1000 : ps, k});
                    }
                    std::stable_sort(order.begin(), order.end(),
                                     [](const auto& a, const auto& b) { return a.first < b.first; });
                    std::vector<size_t> wi2;
                    std::vector<ActiveJob*> wj2;
                    for (const auto& o : order) {
                        wi2.push_back(wide_idx[o.second]);
                        wj2.push_back(wide_jobs[o.second]);
                    }
                    wide_idx.swap(wi2);
                    wide_jobs.swap(wj2);

                    drain_pending_async_ingest();
                    // At 5..8-way concurrency, pure Batched Plain (~115+ tok/s) strictly dominates DSpark;
                    // detach DSpark state cleanly so wide batches pay zero tap-ingest or mid-round sync overhead.
                    if (any_wide_dspark && drafter_) {
                        for (ActiveJob* jb : wide_jobs) {
                            if (jb->use_dspark) {
                                drafter_->release_seq(jb->dseq);
                                jb->use_dspark = false;
                            }
                        }
                    }

                    std::vector<bool> fins;
                    std::vector<std::string> rsns, errs;
                    last_multi_gpu_ms_ = last_multi_post_ms_ = 0.0;
                    last_multi_emitted_ = 0;
                    (void)step_decode_plain_multi(wide_jobs, fins, rsns, errs,
                                                  /*keep_dspark_synced=*/false,
                                                  /*sync_ingest=*/true);
                    ran_wide_plain = true;
                    it_kind = 'F';
                    it_ways = static_cast<int>(wide_jobs.size());
                    it_gpu_ms = last_multi_gpu_ms_;
                    it_post_ms = last_multi_post_ms_;
                    it_emitted = last_multi_emitted_;
                    std::vector<std::pair<size_t, size_t>> done;
                    for (size_t k = 0; k < wide_jobs.size(); ++k) {
                        if (!errs[k].empty() || fins[k]) done.push_back({wide_idx[k], k});
                    }
                    std::sort(done.begin(), done.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                    for (const auto& d : done) {
                        const std::string& ek = errs[d.second];
                        finish_and_readmit(d.first, ek.empty() ? rsns[d.second] : "error", ek);
                    }
                    for (size_t k = 0; k < wide_jobs.size(); ++k) {
                        if (errs[k].empty() && !fins[k]) fused_set.push_back(wide_jobs[k]);
                    }
                    bool any_rest = false;
                    for (const auto& j : active) {
                        if (std::find(fused_set.begin(), fused_set.end(), j.get()) == fused_set.end()) any_rest = true;
                    }
                    if (!any_rest) continue;
                    rest_only = true;
                    it_interleaved = true;
                }
            }
        }
        // Adaptive 2~4-Way Fused Joint Speculative Batching fast path (N concurrent decode requests -> N x 4 <= 16 rows!)
        if (!ran_wide_plain && active.size() >= 2 && res_slots >= 2) {
            const size_t max_ways = std::min<size_t>(4, res_slots);
            std::vector<size_t> batch_idx;
            std::vector<ActiveJob*> batch_jobs;
            batch_idx.reserve(max_ways);
            batch_jobs.reserve(max_ways);
            size_t total_need_blks = 0;
            size_t n_ready_ineligible = 0;
            for (size_t idx = 0; idx < active.size(); ++idx) {
                if (is_prefilling(*active[idx])) continue;
                if (batch_jobs.size() < max_ways && can_dspark_decode_job(*active[idx])) {
                    const ActiveJob& j = *active[idx];
                    const int next_end = j.seq.num_tokens + 8;
                    const size_t tot_blks = static_cast<size_t>((next_end + kKvBlockTokens - 1) / kKvBlockTokens);
                    const size_t need_b = (tot_blks > j.seq.global_blocks.size()) ? (tot_blks - j.seq.global_blocks.size()) : 0;
                    total_need_blks += need_b;
                    batch_idx.push_back(idx);
                    batch_jobs.push_back(active[idx].get());
                } else {
                    ++n_ready_ineligible;
                }
            }
            const size_t n_prefilling = it_prefilling;
            // Legacy rule: only when ALL active jobs are fused-eligible. New rule: jobs in prefill (or decode jobs
            // that cannot join the fused round) do not block it; they get one step each right after it (below).
            const bool shape_ok = sched_legacy_ ? (batch_jobs.size() == active.size()) : true;
            const bool blocks_ok = shape_ok && batch_jobs.size() >= 2 && pool_.stats().free_blocks() >= total_need_blks;
            if (batch_jobs.size() >= 2 && shape_ok && blocks_ok) {
                if (!sched_legacy_) {
                    // Stable stream order by resident slot, so the CUDA Graph key (slot tuple) depends only on
                    // the set of slots, not on arrival/completion order: no new capture when the order changes.
                    std::vector<std::pair<std::pair<int, int>, size_t>> order;
                    order.reserve(batch_jobs.size());
                    for (size_t k = 0; k < batch_jobs.size(); ++k) {
                        const ActiveJob& j = *batch_jobs[k];
                        int ps = pool_.bound_phys_slot(j.seq.virtual_slot_id);
                        int ds = j.dseq.resident_local_slot;
                        order.push_back({{ps < 0 ? 1000 : ps, ds < 0 ? 1000 : ds}, k});
                    }
                    std::stable_sort(order.begin(), order.end(),
                                     [](const auto& a, const auto& b) { return a.first < b.first; });
                    std::vector<size_t> bi2;
                    std::vector<ActiveJob*> bj2;
                    for (const auto& o : order) {
                        bi2.push_back(batch_idx[o.second]);
                        bj2.push_back(batch_jobs[o.second]);
                    }
                    batch_idx.swap(bi2);
                    batch_jobs.swap(bj2);
                }
                std::vector<bool> fins;
                std::vector<std::string> rsns, errs;
                last_multi_gpu_ms_ = last_multi_post_ms_ = 0.0;
                last_multi_emitted_ = 0;
                static const bool s_adapt_plain_multi = [] {
                    const char* e = std::getenv("INK4060_ADAPT_PLAIN");
#if defined(INK4060_BACKEND_METAL)
                    if (!e || e[0] == '\0') return true;
#else
                    if (!e || e[0] == '\0') return false;
#endif
                    return e[0] == '1' && e[1] == '\0';
                }();
#if defined(INK4060_BACKEND_METAL)
                static const int s_forced_multi_ns = [] {
                    const char* e = std::getenv("INK4060_MULTI_NS");
                    return e ? std::atoi(e) : 0;
                }();
                if (s_adapt_plain_multi && s_forced_multi_ns <= 0) {
                    const int ways = static_cast<int>(batch_jobs.size());
                    int batch_max_pos = 0;
                    uint64_t cohort_sig = static_cast<uint64_t>(ways) * 0x9e3779b97f4a7c15ULL;
                    for (ActiveJob* jb : batch_jobs) {
                        batch_max_pos = std::max(batch_max_pos, jb->seq.num_tokens);
                        cohort_sig ^= jb->req->id + 0x9e3779b97f4a7c15ULL + (cohort_sig << 6) + (cohort_sig >> 2);
                    }
                    const int ctx_bucket = (batch_max_pos < 1024) ? 0 : (batch_max_pos < 4096 ? 1 : 2);
                    ++metal_park_clock_;
                    // Seed ParkMemory: if any smaller-or-equal width k <= ways in this ctx_bucket is parked,
                    // inherit its remaining park window (DSpark never gets cheaper per row as width grows).
                    uint64_t inherited_until = 0;
                    int inherited_cd = 128;
                    for (int kw = 2; kw <= ways; ++kw) {
                        if (metal_park_until_[kw][ctx_bucket] > inherited_until) {
                            inherited_until = metal_park_until_[kw][ctx_bucket];
                        }
                        inherited_cd = std::max(inherited_cd, metal_park_cd_[kw][ctx_bucket]);
                    }
                    MetalCohortPolicy& pol = metal_policy_[ways][ctx_bucket];
                    pol.ensure_cohort(cohort_sig, metal_park_clock_, inherited_until, inherited_cd);
                    const int chosen_d = pol.choose_depth();
                    bool newly_parked = false;
                    if (chosen_d == 0) {
                        const bool is_parked = (pol.park_rem > 0);
                        if (is_parked && drafter_) {
                            // Zero-overhead parked Plain: cleanly detach DSpark state so 2..4-way Plain runs
                            // at full native speed (matching wide_jobs) with zero tap-ingest or sync overhead.
                            drain_pending_async_ingest();
                            for (ActiveJob* jb : batch_jobs) {
                                if (jb->use_dspark) {
                                    drafter_->release_seq(jb->dseq);
                                    jb->use_dspark = false;
                                }
                            }
                        }
                        (void)step_decode_plain_multi(batch_jobs, fins, rsns, errs,
                                                      /*keep_dspark_synced=*/!is_parked,
                                                      /*sync_ingest=*/is_parked);
                        newly_parked = pol.observe(0, last_multi_emitted_, last_multi_gpu_ms_, 0.0);
                    } else {
                        uint64_t prev_acc = 0;
                        for (ActiveJob* jb : batch_jobs) prev_acc += jb->timings.draft_accepted;
                        (void)step_decode_multi(batch_jobs, fins, rsns, errs, chosen_d);
                        uint64_t now_acc = 0;
                        for (ActiveJob* jb : batch_jobs) now_acc += jb->timings.draft_accepted;
                        const double avg_acc = static_cast<double>(now_acc - prev_acc) /
                                               static_cast<double>(ways);
                        newly_parked = pol.observe(chosen_d, last_multi_emitted_, last_multi_gpu_ms_, avg_acc);
                        if (pol.winning_decisions >= 16) {
                            for (int kw = 2; kw <= ways; ++kw) {
                                metal_park_until_[kw][ctx_bucket] = 0;
                                metal_park_cd_[kw][ctx_bucket] = 128;
                            }
                        }
                    }
                    if (newly_parked) {
                        metal_park_until_[ways][ctx_bucket] = metal_park_clock_ + static_cast<uint64_t>(pol.park_rem);
                        metal_park_cd_[ways][ctx_bucket] = pol.park_cooldown;
                        if (drafter_) {
                            drain_pending_async_ingest();
                            for (ActiveJob* jb : batch_jobs) {
                                if (jb->use_dspark) {
                                    drafter_->release_seq(jb->dseq);
                                    jb->use_dspark = false;
                                }
                            }
                        }
                    }
                } else {
                    (void)step_decode_multi(batch_jobs, fins, rsns, errs);
                }
#else
                int batch_max_pos = 0;
                bool all_plain_skip = true;
                for (ActiveJob* jb : batch_jobs) {
                    batch_max_pos = std::max(batch_max_pos, jb->seq.num_tokens);
                    if (jb->dseq.plain_skip_rounds <= 0) all_plain_skip = false;
                }
                if (s_adapt_plain_multi && batch_max_pos < 1024 && all_plain_skip) {
                    int min_rem_skip = 1000;
                    for (ActiveJob* jb : batch_jobs) {
                        --jb->dseq.plain_skip_rounds;
                        min_rem_skip = std::min(min_rem_skip, jb->dseq.plain_skip_rounds);
                    }
                    const bool sync_ing = (min_rem_skip <= 0);
                    (void)step_decode_plain_multi(batch_jobs, fins, rsns, errs,
                                                  /*keep_dspark_synced=*/true, /*sync_ingest=*/sync_ing);
                } else {
                    if (batch_max_pos >= 1024) {
                        for (ActiveJob* jb : batch_jobs) jb->dseq.plain_skip_rounds = 0;
                    }
                    uint64_t prev_acc = 0;
                    for (ActiveJob* jb : batch_jobs) prev_acc += jb->timings.draft_accepted;
                    (void)step_decode_multi(batch_jobs, fins, rsns, errs);
                    if (s_adapt_plain_multi && batch_max_pos < 1024) {
                        uint64_t now_acc = 0;
                        for (ActiveJob* jb : batch_jobs) now_acc += jb->timings.draft_accepted;
                        const double avg_acc = static_cast<double>(now_acc - prev_acc) /
                                               static_cast<double>(batch_jobs.size());
                        const double thresh = (batch_jobs.size() == 2) ? 1.25 : 0.90;
                        const int next_skip = (avg_acc < thresh) ? 24 : 0;
                        for (ActiveJob* jb : batch_jobs) jb->dseq.plain_skip_rounds = next_skip;
                    }
                }
#endif
                if (rprof_ && ++rprof_rounds_ % 300 == 0) {
                    rprof_->print("server");
                    rprof_->reset();
                }
                it_kind = 'F';
                it_ways = static_cast<int>(batch_jobs.size());
                it_gpu_ms = last_multi_gpu_ms_;
                it_post_ms = last_multi_post_ms_;
                it_emitted = last_multi_emitted_;
                // Finish jobs in descending active index so earlier indices stay valid.
                std::vector<std::pair<size_t, size_t>> done;  // (active idx, batch k)
                for (size_t k = 0; k < batch_jobs.size(); ++k) {
                    if (!errs[k].empty() || fins[k]) done.push_back({batch_idx[k], k});
                }
                std::sort(done.begin(), done.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                for (const auto& d : done) {
                    const std::string& ek = errs[d.second];
                    finish_and_readmit(d.first, ek.empty() ? rsns[d.second] : "error", ek);
                }
                if (sched_legacy_) continue;
                for (size_t k = 0; k < batch_jobs.size(); ++k) {
                    if (errs[k].empty() && !fins[k]) fused_set.push_back(batch_jobs[k]);  // finished ones are freed
                }
                bool any_rest = false;
                for (const auto& j : active) {
                    if (std::find(fused_set.begin(), fused_set.end(), j.get()) == fused_set.end()) any_rest = true;
                }
                if (!any_rest) continue;
                rest_only = true;
                it_interleaved = true;
            } else {
                // Fallback fast path: 2~N-Way Batched Plain Decode (e.g. --no-dspark or penalty-sampled jobs).
                const size_t max_plain_ways = std::min<size_t>(static_cast<size_t>(ModelRunner::kMaxPlainMultiStreams), res_slots);
                std::vector<size_t> plain_idx;
                std::vector<ActiveJob*> plain_jobs;
                plain_idx.reserve(max_plain_ways);
                plain_jobs.reserve(max_plain_ways);
                size_t plain_need_blks = 0;
                for (size_t idx = 0; idx < active.size(); ++idx) {
                    if (is_prefilling(*active[idx])) continue;
                    if (plain_jobs.size() < max_plain_ways && can_plain_decode_job(*active[idx])) {
                        const ActiveJob& j = *active[idx];
                        const int next_end = j.seq.num_tokens + 1;
                        const size_t tot_blks = static_cast<size_t>((next_end + kKvBlockTokens - 1) / kKvBlockTokens);
                        const size_t need_b = (tot_blks > j.seq.global_blocks.size()) ? (tot_blks - j.seq.global_blocks.size()) : 0;
                        plain_need_blks += need_b;
                        plain_idx.push_back(idx);
                        plain_jobs.push_back(active[idx].get());
                    }
                }
                const bool plain_shape_ok = sched_legacy_ ? (plain_jobs.size() == active.size()) : true;
                const bool plain_blocks_ok = plain_shape_ok && plain_jobs.size() >= 2 &&
                                             pool_.stats().free_blocks() >= plain_need_blks;
                if (plain_jobs.size() >= 2 && plain_shape_ok && plain_blocks_ok) {
                    if (!sched_legacy_) {
                        std::vector<std::pair<int, size_t>> order;
                        order.reserve(plain_jobs.size());
                        for (size_t k = 0; k < plain_jobs.size(); ++k) {
                            int ps = pool_.bound_phys_slot(plain_jobs[k]->seq.virtual_slot_id);
                            order.push_back({ps < 0 ? 1000 : ps, k});
                        }
                        std::stable_sort(order.begin(), order.end(),
                                         [](const auto& a, const auto& b) { return a.first < b.first; });
                        std::vector<size_t> pi2;
                        std::vector<ActiveJob*> pj2;
                        for (const auto& o : order) {
                            pi2.push_back(plain_idx[o.second]);
                            pj2.push_back(plain_jobs[o.second]);
                        }
                        plain_idx.swap(pi2);
                        plain_jobs.swap(pj2);
                    }
                    std::vector<bool> fins;
                    std::vector<std::string> rsns, errs;
                    last_multi_gpu_ms_ = last_multi_post_ms_ = 0.0;
                    last_multi_emitted_ = 0;
#if defined(INK4060_BACKEND_METAL)
                    ++metal_park_clock_;
#endif
                    (void)step_decode_plain_multi(plain_jobs, fins, rsns, errs);
                    it_kind = 'F';
                    it_ways = static_cast<int>(plain_jobs.size());
                    it_gpu_ms = last_multi_gpu_ms_;
                    it_post_ms = last_multi_post_ms_;
                    it_emitted = last_multi_emitted_;
                    std::vector<std::pair<size_t, size_t>> done;
                    for (size_t k = 0; k < plain_jobs.size(); ++k) {
                        if (!errs[k].empty() || fins[k]) done.push_back({plain_idx[k], k});
                    }
                    std::sort(done.begin(), done.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                    for (const auto& d : done) {
                        const std::string& ek = errs[d.second];
                        finish_and_readmit(d.first, ek.empty() ? rsns[d.second] : "error", ek);
                    }
                    if (sched_legacy_) continue;
                    for (size_t k = 0; k < plain_jobs.size(); ++k) {
                        if (errs[k].empty() && !fins[k]) fused_set.push_back(plain_jobs[k]);
                    }
                    bool any_rest = false;
                    for (const auto& j : active) {
                        if (std::find(fused_set.begin(), fused_set.end(), j.get()) == fused_set.end()) any_rest = true;
                    }
                    if (!any_rest) continue;
                    rest_only = true;
                    it_interleaved = true;
                } else {
                    if (!shape_ok) {
                        it_rr_reason = (n_ready_ineligible > 0) ? ((batch_jobs.size() == max_ways) ? 4 : 2) : 1;
                    } else if (batch_jobs.size() < 2) {
                        it_rr_reason = (n_prefilling > 0) ? 1 : 2;
                    } else {
                        it_rr_reason = 3;
                    }
                }
            }
        }

        // Shared-prefix singleflight / leader-first prefill: when >= 2 active jobs are prefilling
        // and a follower at cursor 0 shares >= 128 aligned prefix tokens with an earlier leader that
        // has not reached that boundary yet, advance the leader to save the shared checkpoint first
        // so followers hit PrefixCache instead of cold-prefilling the identical prefix N times.
        std::vector<const ActiveJob*> deferred_followers;
        if (it_prefilling >= 2) {
            for (size_t b = 1; b < active.size(); ++b) {
                const ActiveJob& fol = *active[b];
                if (fol.prefill_done || fol.resuming_prefill || fol.prefill_cursor != 0) continue;
                if (fol.all_cache_keys.size() <= 128) continue;
                for (size_t a = 0; a < b; ++a) {
                    ActiveJob& ldr = *active[a];
                    if (ldr.prefill_done || ldr.resuming_prefill) continue;
                    const size_t lim = std::min(ldr.all_cache_keys.size(), fol.all_cache_keys.size());
                    if (lim <= 128) continue;
                    size_t common = 0;
                    while (common + 1 < lim && ldr.all_cache_keys[common] == fol.all_cache_keys[common]) {
                        ++common;
                    }
                    const int shared_aligned = static_cast<int>((common / kKvBlockTokens) * kKvBlockTokens);
                    if (shared_aligned >= 128 && ldr.prefill_cursor < shared_aligned) {
                        if (shared_aligned > ldr.shared_ckpt_target) {
                            ldr.shared_ckpt_target = shared_aligned;
                            ldr.shared_ckpt_saved = false;
                        }
                        deferred_followers.push_back(&fol);
                        break;
                    }
                }
            }
        }

        // Batched Multi-Stream Short/Warm Prefill fast path: packs 2..N weight-bandwidth-bound short
        // prompts or warm multi-turn/singleflight tails into ONE shared 48-visit weight sweep instead of
        // N serial sweeps (never hijacks a cold multi-chunk prefill tail).
        if (it_prefilling >= 2 && res_slots >= 2 && active.size() <= res_slots) {
            const size_t max_pways = std::min<size_t>(static_cast<size_t>(ModelRunner::kMaxPlainMultiStreams), res_slots);
#if defined(INK4060_BACKEND_METAL)
            constexpr int max_rem_per_stream = 512;
            const int max_packed_toks = scfg_.prefill_chunk_tokens;
#else
            constexpr int max_rem_per_stream = 128;
            const int max_packed_toks = std::min(scfg_.prefill_chunk_tokens, 512);
#endif
            std::vector<size_t> pf_idx;
            std::vector<ActiveJob*> pf_jobs;
            pf_idx.reserve(max_pways);
            pf_jobs.reserve(max_pways);
            int packed_toks = 0;
            size_t pf_need_blks = 0;
            for (size_t idx = 0; idx < active.size() && pf_jobs.size() < max_pways; ++idx) {
                ActiveJob& j = *active[idx];
                if (j.prefill_done || j.resuming_prefill) continue;
                if (j.req->cancelled.load() || !j.req->images.empty()) continue;
                if (rest_only && std::find(fused_set.begin(), fused_set.end(), &j) != fused_set.end()) continue;
                if (!deferred_followers.empty() &&
                    std::find(deferred_followers.begin(), deferred_followers.end(), &j) != deferred_followers.end()) {
                    continue;
                }
                // Re-probe PrefixCache at cursor 0 so singleflight followers immediately shrink to their short tail!
                reprobe_prefix_cache_if_zero(j);
                const int total_p = static_cast<int>(j.req->prompt_ids.size());
                const int rem = total_p - j.prefill_cursor;
                if (rem <= 0 || rem > max_rem_per_stream) continue;
                const bool is_warm_tail = (j.timings.reused_tokens > 0 && j.prefill_cursor == j.timings.reused_tokens);
                const bool is_short_cold = (j.prefill_cursor == 0 && total_p <= max_rem_per_stream);
                if (!is_warm_tail && !is_short_cold) continue;
                if (!j.sys_ckpt_saved && j.req->system_prefix_aligned >= kKvBlockTokens &&
                    j.req->system_prefix_aligned < total_p && j.prefill_cursor < j.req->system_prefix_aligned) {
                    continue;
                }
                if (!j.shared_ckpt_saved && j.shared_ckpt_target >= kKvBlockTokens &&
                    j.shared_ckpt_target < total_p && j.prefill_cursor < j.shared_ckpt_target) {
                    continue;
                }
                if (packed_toks + rem > max_packed_toks) continue;
                const size_t tot_blks = static_cast<size_t>((total_p + kKvBlockTokens - 1) / kKvBlockTokens);
                const size_t need_b = (tot_blks > j.seq.global_blocks.size()) ? (tot_blks - j.seq.global_blocks.size()) : 0;
                pf_need_blks += need_b;
                packed_toks += rem;
                pf_idx.push_back(idx);
                pf_jobs.push_back(&j);
            }
            if (pf_jobs.size() >= 2 && pool_.stats().free_blocks() >= pf_need_blks) {
                const Clk::time_point pf0 = Clk::now();
                std::vector<bool> pf_fins;
                std::vector<std::string> pf_rsns, pf_errs;
                (void)step_prefill_multi(pf_jobs, pf_fins, pf_rsns, pf_errs);
                it_prefill_steps += pf_jobs.size();
                it_prefill_ms += ms_since(pf0);
                std::vector<std::pair<size_t, size_t>> pf_done;
                for (size_t k = 0; k < pf_jobs.size(); ++k) {
                    if (!pf_errs[k].empty() || pf_fins[k]) pf_done.push_back({pf_idx[k], k});
                }
                std::sort(pf_done.begin(), pf_done.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                for (const auto& d : pf_done) {
                    const std::string& ek = pf_errs[d.second];
                    finish_and_readmit(d.first, ek.empty() ? pf_rsns[d.second] : "error", ek);
                }
                for (size_t k = 0; k < pf_jobs.size(); ++k) {
                    if (pf_errs[k].empty() && !pf_fins[k]) fused_set.push_back(pf_jobs[k]);
                }
                rest_only = true;
                bool any_rest = false;
                for (const auto& j : active) {
                    if (std::find(fused_set.begin(), fused_set.end(), j.get()) == fused_set.end()) any_rest = true;
                }
                if (!any_rest) continue;
            }
        }

        const int quantum = (!rest_only && active.size() > res_slots) ? 8 : 1;
        for (size_t i = 0; i < active.size() && running_.load();) {
            if (rest_only && std::find(fused_set.begin(), fused_set.end(), active[i].get()) != fused_set.end()) {
                ++i;
                continue;
            }
            if (!deferred_followers.empty() &&
                std::find(deferred_followers.begin(), deferred_followers.end(), active[i].get()) != deferred_followers.end()) {
                ++i;
                continue;
            }
            std::string err;
            bool finished = false;
            std::string finish_reason = "stop";
            bool ok = true;

            for (int q = 0; q < quantum && ok && !finished && running_.load(); ++q) {
                ActiveJob& job = *active[i];
                if (job.req->cancelled.load()) {
                    err = "client_disconnected";
                    ok = false;
                    break;
                }
                const bool in_prefill = (!job.prefill_done || job.resuming_prefill);
                size_t need_blks = 0;
                if (in_prefill) {
                    const int cur_len = job.seq.num_tokens;
                    const int target_total = job.resuming_prefill
                                                 ? ((job.all_tokens.size() > 1) ? static_cast<int>(job.all_tokens.size() - 1) : cur_len)
                                                 : static_cast<int>(job.req->prompt_ids.size());
                    const int next_end = std::min(std::max(cur_len, target_total), cur_len + scfg_.prefill_chunk_tokens);
                    const size_t tot_blks = static_cast<size_t>((next_end + kKvBlockTokens - 1) / kKvBlockTokens);
                    need_blks = (tot_blks > job.seq.global_blocks.size()) ? (tot_blks - job.seq.global_blocks.size()) : 0;
                } else {
                    const int next_end = job.seq.num_tokens + 8;
                    const size_t tot_blks = static_cast<size_t>((next_end + kKvBlockTokens - 1) / kKvBlockTokens);
                    need_blks = (tot_blks > job.seq.global_blocks.size()) ? (tot_blks - job.seq.global_blocks.size()) : 0;
                }

                if (need_blks > 0 && !ensure_vram_headroom(active, paused, i, need_blks)) {
                    err = "DynamicKvPool exhausted";
                    ok = false;
                    break;
                }

                ActiveJob& cur_job = *active[i];
                const Clk::time_point st0 = Clk::now();
                if (!cur_job.prefill_done || cur_job.resuming_prefill) {
#if defined(INK4060_BACKEND_METAL)
                    if (active.size() >= 2 && !metal_multi_dspark_enabled() && cur_job.use_dspark && drafter_) {
                        drain_pending_async_ingest();
                        drafter_->release_seq(cur_job.dseq);
                        cur_job.use_dspark = false;
                        cur_job.timings.used_dspark = false;
                    }
#endif
                    ok = step_prefill(cur_job, err);
                    ++it_prefill_steps;
                    it_prefill_ms += ms_since(st0);
                    if (ok && cur_job.prefill_done && !cur_job.resuming_prefill &&
                        (cur_job.next_token == cfg_.eos_token_id ||
                         cur_job.timings.completion_tokens >= cur_job.req->max_tokens)) {
                        finished = true;
                        finish_reason = (cur_job.next_token == cfg_.eos_token_id) ? "stop" : "length";
                    }
                    // When prefill finishes on a hidden control token (e.g. <|message_model|>),
                    // advance up to 2 quick decode steps if other requests are active so the client
                    // receives its first visible token immediately instead of waiting for every
                    // other stream's prefill to complete.
                    if (ok && !finished && cur_job.prefill_done && !cur_job.resuming_prefill &&
                        active.size() >= 2 && tok_.is_special_token(cur_job.next_token)) {
                        for (int lead = 0; lead < 2 && ok && !finished &&
                                           tok_.is_special_token(cur_job.next_token) &&
                                           cur_job.next_token != cfg_.eos_token_id &&
                                           cur_job.timings.completion_tokens < cur_job.req->max_tokens &&
                                           running_.load(); ++lead) {
                            const size_t next_end = static_cast<size_t>(cur_job.seq.num_tokens + 8);
                            const size_t tot_blks = (next_end + kKvBlockTokens - 1) / kKvBlockTokens;
                            const size_t need_d = (tot_blks > cur_job.seq.global_blocks.size())
                                                      ? (tot_blks - cur_job.seq.global_blocks.size()) : 0;
                            if (need_d > 0 && pool_.stats().free_blocks() < need_d) break;
                            const Clk::time_point dt0 = Clk::now();
                            ok = step_decode(cur_job, finished, finish_reason, err);
                            ++it_single_steps;
                            it_single_ms += ms_since(dt0);
                        }
                    }
                } else {
                    ok = step_decode(cur_job, finished, finish_reason, err);
                    ++it_single_steps;
                    it_single_ms += ms_since(st0);
                }
            }

            if (!ok || finished) {
                finish_and_readmit(i, ok ? finish_reason : "error", ok ? "" : err);
            } else {
                ++i;
            }
        }
    }

    drain_pending_async_ingest();
    for (auto& j : active) finish_job(*j, "error", "server_shutting_down");
    active.clear();
    for (auto& j : paused) finish_job(*j, "error", "server_shutting_down");
    paused.clear();
    {
        std::lock_guard<std::mutex> lk(mu_);
        while (!pending_.empty()) {
            auto req = std::move(pending_.front());
            pending_.pop_front();
            if (req->on_event) {
                RequestTimings empty{};
                req->on_event("", true, "error", empty, "server_shutting_down");
            }
        }
    }

    std::lock_guard<std::mutex> mlk(metrics_mu_);
    active_requests_ = 0;
    active_context_tokens_ = 0;
}

// =============================================================================
// Native C++20 OpenAI + Anthropic HTTP/1.1 Keep-Alive + SSE Server
// =============================================================================
std::string HttpServer::json_escape(const std::string& s) {
    return json_escape_str(s);
}

std::string HttpServer::extract_valid_utf8_prefix(std::string& pending_buf) {
    return ink4060::extract_valid_utf8_prefix(pending_buf);
}

bool HttpServer::decode_chunked_body(const std::string& raw_chunks, std::string& out_body, size_t max_bytes) {
    return decode_chunked_body_consumed(raw_chunks, out_body, max_bytes, nullptr);
}

HttpServer::HttpServer(const ServerConfig& scfg,
                       ContinuousScheduler& scheduler,
                       const BpeTokenizer& tok,
                       RequestLogStore* log_store)
    : scfg_(scfg), scheduler_(scheduler), tok_(tok), log_store_(log_store) {
    if (log_store_) log_store_->set_redacted_api_key(scfg_.api_key);
}

HttpServer::~HttpServer() { stop(); }

int HttpServer::port() const {
    std::lock_guard<std::mutex> lk(cfg_mu_);
    return scfg_.port;
}

bool HttpServer::start(std::string* err) {
    if (running_.load()) return true;
#if defined(_WIN32)
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        if (err) *err = "WSAStartup failed";
        return false;
    }
#endif
    std::string host;
    int port_val = 18088;
    {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        host = scfg_.host;
        port_val = scfg_.port;
    }
    SockType ls = create_bound_listener(host, port_val, err);
    if (ls == kInvalidSock) return false;

    listen_sock_ = static_cast<intptr_t>(ls);
    running_.store(true);
    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    return true;
}

void HttpServer::stop_accepting() {
    if (!running_.exchange(false)) return;
    {
        std::lock_guard<std::mutex> lk(listen_mu_);
        rebinding_.store(false);
        if (listen_sock_ != -1) {
            close_sock(static_cast<SockType>(listen_sock_));
            listen_sock_ = -1;
        }
        listen_cv_.notify_all();
    }
    if (accept_thread_.joinable()) accept_thread_.join();
}

void HttpServer::stop() {
    stop_accepting();
    {
        std::unique_lock<std::mutex> lk(clients_mu_);
        clients_cv_.wait_for(lk, std::chrono::seconds(5), [&]() { return active_clients_ == 0; });
    }
#if defined(_WIN32)
    WSACleanup();
#endif
}

bool HttpServer::rebind_listener(const std::string& new_host, int new_port, intptr_t prebound_sock, std::string* err) {
    std::unique_lock<std::mutex> lk(listen_mu_);
    rebinding_.store(true);
    // Close current listener so accept() unblocks immediately
    if (listen_sock_ != -1) {
        close_sock(static_cast<SockType>(listen_sock_));
        listen_sock_ = -1;
    }
    // Wait for accept_loop to pause outside accept()
    listen_cv_.wait_for(lk, std::chrono::seconds(2), [&]() { return accept_paused_ || !running_.load(); });

    SockType new_ls = static_cast<SockType>(prebound_sock);
    if (new_ls == kInvalidSock) {
        for (int attempt = 0; attempt < 15; ++attempt) {
            new_ls = create_bound_listener(new_host, new_port, err);
            if (new_ls != kInvalidSock) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
    }
    if (new_ls == kInvalidSock) {
        // Fallback: restore previous host/port listener so server never dies!
        std::string old_h;
        int old_p = 18088;
        {
            std::lock_guard<std::mutex> clk(cfg_mu_);
            old_h = scfg_.host;
            old_p = scfg_.port;
        }
        SockType fb = create_bound_listener(old_h, old_p, nullptr);
        listen_sock_ = (fb != kInvalidSock) ? static_cast<intptr_t>(fb) : -1;
        rebinding_.store(false);
        listen_cv_.notify_all();
        return false;
    }

    listen_sock_ = static_cast<intptr_t>(new_ls);
    {
        std::lock_guard<std::mutex> clk(cfg_mu_);
        scfg_.host = new_host;
        scfg_.port = new_port;
        scfg_.allow_lan = (new_host == "0.0.0.0");
    }
    rebinding_.store(false);
    listen_cv_.notify_all();
    std::printf("[CONFIG] Hot-rebound listener to http://%s:%d (model stayed hot in VRAM!)\n",
                new_host.c_str(), new_port);
    std::fflush(stdout);
    return true;
}

void HttpServer::accept_loop() {
    while (running_.load()) {
        SockType ls = kInvalidSock;
        {
            std::unique_lock<std::mutex> lk(listen_mu_);
            if (rebinding_.load() || listen_sock_ == -1) {
                accept_paused_ = true;
                listen_cv_.notify_all();
                listen_cv_.wait(lk, [&]() { return !running_.load() || (!rebinding_.load() && listen_sock_ != -1); });
                accept_paused_ = false;
                if (!running_.load()) break;
            }
            ls = static_cast<SockType>(listen_sock_);
        }
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        SockType cs = accept(ls, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cs == kInvalidSock) {
            if (!running_.load()) break;
            continue;
        }
        const uint32_t peer_ipv4 = ntohl(cli.sin_addr.s_addr);

        int nodelay = 1;
        setsockopt(cs, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#if defined(__APPLE__) && defined(SO_NOSIGPIPE)
        int nosigpipe = 1;
        setsockopt(cs, SOL_SOCKET, SO_NOSIGPIPE, &nosigpipe, sizeof(nosigpipe));
#endif
        set_sock_recv_timeout_ms(cs, 30000);  // 30s idle keep-alive timeout

        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            ++active_clients_;
        }
        std::thread([this, cs, peer_ipv4]() {
            handle_client(static_cast<intptr_t>(cs), peer_ipv4);
            std::lock_guard<std::mutex> lk(clients_mu_);
            if (--active_clients_ == 0) clients_cv_.notify_all();
        }).detach();
    }
}

bool HttpServer::check_api_auth(const HttpRequest& req) const {
    std::string expected;
    {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        expected = scfg_.api_key;
    }
    if (expected.empty()) return true;

    if (auto it = req.headers.find("x-api-key"); it != req.headers.end()) {
        if (trim_ascii(it->second) == expected) return true;
    }
    if (auto it = req.headers.find("authorization"); it != req.headers.end()) {
        std::string v = trim_ascii(it->second);
        if (v.size() > 7 && to_lower_ascii(v.substr(0, 7)) == "bearer ") {
            if (trim_ascii(v.substr(7)) == expected) return true;
        }
        if (v == expected) return true;
    }
    return false;
}

void HttpServer::handle_client(intptr_t client_sock, uint32_t peer_ipv4) {
    SockType s = static_cast<SockType>(client_sock);
    std::string rx_buf;
    rx_buf.reserve(4096);

    while (running_.load()) {
        HttpRequest req{};
        if (!read_http_request_keepalive(s, rx_buf, req.method, req.path, req.query,
                                         req.version, req.headers, req.body, req.keep_alive)) {
            break;
        }

        if (req.method == "OPTIONS") {
            std::ostringstream oss;
            oss << "HTTP/1.1 204 No Content\r\n"
                << "Access-Control-Allow-Origin: *\r\n"
                << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                << "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
                << "Content-Length: 0\r\n"
                << "Connection: " << (req.keep_alive ? "keep-alive" : "close") << "\r\n\r\n";
            std::string resp = oss.str();
            if (!send_all(s, resp.data(), resp.size())) break;
            if (!req.keep_alive) break;
            continue;
        }

        // Management Web UI and config/log APIs: always allow 127.0.0.1 loopback;
        // when Allow LAN is enabled, also allow private LAN and Tailscale (100.64.0.0/10) peers.
        const bool is_mgmt = (req.path == "/" || req.path == "/index.html" || req.path.rfind("/api/", 0) == 0);
        if (is_mgmt) {
            bool allow_lan_now = false;
            {
                std::lock_guard<std::mutex> lk(cfg_mu_);
                allow_lan_now = scfg_.allow_lan;
            }
            if (!is_mgmt_peer_allowed(peer_ipv4, allow_lan_now)) {
                send_http_json(s, 403, "Forbidden",
                               "{\"error\":{\"message\":\"Management UI and config/log APIs are restricted to loopback (or LAN/Tailscale when Allow LAN is enabled)\",\"type\":\"forbidden\"}}",
                               false);
                break;
            }
            if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
                handle_ui(client_sock, req.keep_alive);
            } else if (req.method == "GET" && req.path == "/api/status") {
                handle_api_status(client_sock, req.keep_alive);
            } else if (req.method == "GET" && req.path == "/api/config") {
                handle_api_get_config(client_sock, req.keep_alive);
            } else if (req.method == "POST" && req.path == "/api/config") {
                handle_api_post_config(client_sock, req);
                break;  // Close after config apply (may hot-rebind listener)
            } else if (req.method == "GET" && (req.path == "/api/logs" || req.path.rfind("/api/logs/", 0) == 0)) {
                handle_api_logs(client_sock, req);
            } else {
                send_http_json(s, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}", req.keep_alive);
            }
            if (!req.keep_alive) break;
            continue;
        }

        // Public health & metrics
        if (req.method == "GET" && req.path == "/health") {
            handle_health(client_sock, req.keep_alive);
            if (!req.keep_alive) break;
            continue;
        }
        if (req.method == "GET" && req.path == "/metrics") {
            handle_metrics(client_sock, req.keep_alive);
            if (!req.keep_alive) break;
            continue;
        }

        // API Key enforcement on all /v1/* endpoints when api_key is non-empty
        if (req.path.rfind("/v1/", 0) == 0 && !check_api_auth(req)) {
            if (req.path.rfind("/v1/messages", 0) == 0) {
                send_http_json(s, 401, "Unauthorized",
                               "{\"type\":\"error\",\"error\":{\"type\":\"authentication_error\",\"message\":\"Invalid API key\"}}",
                               req.keep_alive);
            } else {
                send_http_json(s, 401, "Unauthorized",
                               "{\"error\":{\"message\":\"Invalid API key\",\"type\":\"authentication_error\"}}",
                               req.keep_alive);
            }
            if (!req.keep_alive) break;
            continue;
        }

        bool conn_ok = true;
        if (req.method == "GET" && req.path == "/v1/models") {
            handle_models(client_sock, req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            conn_ok = handle_chat_or_completion(client_sock, req, true);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            conn_ok = handle_chat_or_completion(client_sock, req, false);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            conn_ok = handle_anthropic_messages(client_sock, req, false);
        } else if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
            conn_ok = handle_anthropic_messages(client_sock, req, true);
        } else {
            send_http_json(s, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}", req.keep_alive);
        }

        if (!req.keep_alive || !conn_ok) break;
    }
    close_sock(s);
}

void HttpServer::handle_ui(intptr_t sock, bool keep_alive) {
    const std::string& html = management_web_ui_html();
    send_http_html(static_cast<SockType>(sock), 200, "OK",
                   html.data(), html.size(), keep_alive);
}

void HttpServer::handle_api_status(intptr_t sock, bool keep_alive) {
    auto m = scheduler_.metrics();
    ServerConfig sc;
    {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        sc = scfg_;
    }
    auto lan_ips = detect_lan_ipv4_addrs();
    RequestLogStats lstats{};
    if (log_store_) lstats = log_store_->stats();

    std::ostringstream oss;
    oss << "{\"status\":\"ok\""
        << ",\"model\":\"" << json_escape(sc.model_id) << "\""
        << ",\"gpu_name\":\"" << json_escape(sc.gpu_name) << "\""
        << ",\"kv_quant\":\"" << json_escape(sc.kv_quant_label) << "\""
        << ",\"prefill_chunk\":" << sc.prefill_chunk_tokens
        << ",\"port\":" << sc.port
        << ",\"host\":\"" << json_escape(sc.host) << "\""
        << ",\"allow_lan\":" << (sc.allow_lan ? "true" : "false")
        << ",\"api_key_set\":" << (!sc.api_key.empty() ? "true" : "false")
        << ",\"lan_ips\":[";
    for (size_t i = 0; i < lan_ips.size(); ++i) {
        if (i) oss << ",";
        oss << "\"" << json_escape(lan_ips[i]) << "\"";
    }
    oss << "],\"active_requests\":" << m.active_requests
        << ",\"max_active_requests\":" << scheduler_.max_active_requests()
        << ",\"queued_requests\":" << m.queued_requests
        << ",\"completed_requests\":" << m.completed_requests
        << ",\"failed_requests\":" << m.failed_requests
        << ",\"active_context_tokens\":" << m.active_context_tokens
        << ",\"max_context_tokens\":" << m.max_context_tokens
        << ",\"total_prompt_tokens\":" << m.total_prompt_tokens
        << ",\"total_reused_tokens\":" << m.total_reused_tokens
        << ",\"total_generated_tokens\":" << m.total_generated_tokens
        << ",\"total_images_encoded\":" << m.total_images_encoded
        << ",\"vision_available\":" << (m.vision_available ? "true" : "false")
        << ",\"dspark_enabled\":" << (sc.default_use_dspark ? "true" : "false")
        << ",\"dspark_rounds\":" << m.dspark_stats.total_rounds
        << ",\"dspark_drafted\":" << m.dspark_stats.total_drafted
        << ",\"dspark_accepted\":" << m.dspark_stats.total_accepted_drafts
        << ",\"dspark_accept_rate\":" << m.dspark_stats.accept_rate()
        << ",\"dspark_avg_tok_per_round\":" << m.dspark_stats.avg_tokens_per_round()
        << ",\"dspark_ngram_drafted\":" << m.dspark_stats.ngram_drafted
        << ",\"dspark_ngram_accepted\":" << m.dspark_stats.ngram_accepted
        << ",\"last_prefill_tps\":" << m.last_prefill_tps
        << ",\"last_decode_tps\":" << m.last_decode_tps
        << ",\"last_total_decode_tps\":" << m.last_decode_tps
        << ",\"last_stream_decode_tps\":" << m.last_stream_decode_tps
        << ",\"last_decode_ways\":" << m.last_decode_ways
        << ",\"sched\":" << sched_profile_json(m.sched)
        << ",\"vram_used_mib\":" << m.vram_used_mib
        << ",\"vram_total_mib\":" << m.vram_total_mib
        << ",\"gpu_util_pct\":" << m.gpu_util_pct
        << ",\"mem_util_pct\":" << m.mem_util_pct
        << ",\"gpu_temp_c\":" << m.gpu_temp_c
        << ",\"gpu_power_w\":" << m.gpu_power_w
        << ",\"gpu_power_limit_w\":" << m.gpu_power_limit_w
        << ",\"gpu_clock_sm_mhz\":" << m.gpu_clock_sm_mhz
        << ",\"gpu_clock_mem_mhz\":" << m.gpu_clock_mem_mhz
        << ",\"kv_vram_used_blocks\":" << m.kv_stats.used_vram_blocks
        << ",\"kv_vram_total_blocks\":" << m.kv_stats.total_vram_blocks
        << ",\"ram_blocks_parked\":" << m.prefix_stats.ram_blocks_parked
        << ",\"ram_used_bytes\":" << m.prefix_stats.ram_used_bytes
        << ",\"ram_budget_bytes\":" << m.prefix_stats.ram_budget_bytes
        << ",\"ssd_blocks_stored\":" << m.prefix_stats.ssd_blocks_stored
        << ",\"ssd_used_bytes\":" << m.prefix_stats.ssd_used_bytes
        << ",\"ssd_budget_bytes\":" << m.prefix_stats.ssd_budget_bytes
        << ",\"ssd_hits\":" << m.prefix_stats.total_ssd_hits
        << ",\"ssd_offloads\":" << m.prefix_stats.total_ram_to_ssd_offloads
        << ",\"log_used_bytes\":" << lstats.used_bytes
        << ",\"log_max_bytes\":" << lstats.max_bytes
        << "}";
    send_http_json(static_cast<SockType>(sock), 200, "OK", oss.str(), keep_alive);
}

void HttpServer::handle_api_get_config(intptr_t sock, bool keep_alive) {
    ServerConfig sc;
    {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        sc = scfg_;
    }
    auto lan_ips = detect_lan_ipv4_addrs();
    std::ostringstream oss;
    oss << "{\"port\":" << sc.port
        << ",\"allow_lan\":" << (sc.allow_lan ? "true" : "false")
        << ",\"host\":\"" << json_escape(sc.host) << "\""
        << ",\"api_key\":\"" << json_escape(sc.api_key) << "\""
        << ",\"max_active_requests\":" << sc.max_active_requests
        << ",\"config_path\":\"" << json_escape(sc.config_path) << "\""
        << ",\"lan_ips\":[";
    for (size_t i = 0; i < lan_ips.size(); ++i) {
        if (i) oss << ",";
        oss << "\"" << json_escape(lan_ips[i]) << "\"";
    }
    oss << "]}";
    send_http_json(static_cast<SockType>(sock), 200, "OK", oss.str(), keep_alive);
}

void HttpServer::handle_api_post_config(intptr_t sock, const HttpRequest& req) {
    SockType s = static_cast<SockType>(sock);
    JsonParser p{req.body, 0};
    JsonVal root;
    if (!p.parse_val(root) || root.type != JsonVal::J_OBJ) {
        send_http_json(s, 400, "Bad Request",
                       "{\"error\":{\"message\":\"Invalid JSON body\"}}", false);
        return;
    }

    ServerConfig old_sc;
    {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        old_sc = scfg_;
    }

    AppSettings next{};
    next.port = old_sc.port;
    next.allow_lan = old_sc.allow_lan;
    next.api_key = old_sc.api_key;
    next.max_active_requests = old_sc.max_active_requests;

    if (const auto* pv = root.get("port"); pv && pv->type == JsonVal::J_NUM && std::isfinite(pv->num)) {
        next.port = static_cast<int>(pv->num);
    }
    if (next.port < 1024 || next.port > 65535) {
        send_http_json(s, 400, "Bad Request",
                       "{\"error\":{\"message\":\"Port must be between 1024 and 65535\"}}", false);
        return;
    }
    if (const auto* lv = root.get("allow_lan"); lv && lv->type == JsonVal::J_BOOL) {
        next.allow_lan = lv->b;
    }
    if (const auto* kv = root.get("api_key"); kv && kv->type == JsonVal::J_STR) {
        next.api_key = trim_ascii(kv->str);
    }
    if (const auto* mv = root.get("max_active_requests"); mv && mv->type == JsonVal::J_NUM && std::isfinite(mv->num)) {
        const int ma = static_cast<int>(mv->num);
        if (ma < 0 || ma > 256) {
            send_http_json(s, 400, "Bad Request",
                           "{\"error\":{\"message\":\"max_active_requests must be between 0 and 256\"}}", false);
            return;
        }
        next.max_active_requests = ma;
    }

    const std::string next_host = next.allow_lan ? "0.0.0.0" : "127.0.0.1";
    const bool need_rebind = (next.port != old_sc.port) || (next_host != old_sc.host);

    // If port changed, pre-bind BEFORE saving & responding so port conflict fails cleanly with HTTP 400!
    SockType prebound = kInvalidSock;
    if (next.port != old_sc.port) {
        std::string berr;
        prebound = create_bound_listener(next_host, next.port, &berr);
        if (prebound == kInvalidSock) {
            send_http_json(s, 400, "Bad Request",
                           "{\"error\":{\"message\":\"" + json_escape(berr) + "\"}}", false);
            return;
        }
    }

    // Persist to <app_dir>/ink4060.config.json
    if (!old_sc.config_path.empty()) {
        std::string serr;
        if (!save_app_settings_file(old_sc.config_path, next, &serr)) {
            if (prebound != kInvalidSock) close_sock(prebound);
            send_http_json(s, 500, "Internal Server Error",
                           "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", false);
            return;
        }
    }

    // Hot-apply api_key + max_active_requests immediately (and host/port if no rebind needed)
    {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        scfg_.api_key = next.api_key;
        scfg_.max_active_requests = next.max_active_requests;
        if (!need_rebind) {
            scfg_.port = next.port;
            scfg_.allow_lan = next.allow_lan;
            scfg_.host = next_host;
        }
    }
    scheduler_.set_max_active_requests(next.max_active_requests);
    if (log_store_) log_store_->set_redacted_api_key(next.api_key);

    auto lan_ips = detect_lan_ipv4_addrs();
    std::ostringstream oss;
    oss << "{\"ok\":true,\"port\":" << next.port
        << ",\"allow_lan\":" << (next.allow_lan ? "true" : "false")
        << ",\"host\":\"" << json_escape(next_host) << "\""
        << ",\"api_key_set\":" << (!next.api_key.empty() ? "true" : "false")
        << ",\"max_active_requests\":" << next.max_active_requests
        << ",\"rebound\":" << (need_rebind ? "true" : "false")
        << ",\"lan_ips\":[";
    for (size_t i = 0; i < lan_ips.size(); ++i) {
        if (i) oss << ",";
        oss << "\"" << json_escape(lan_ips[i]) << "\"";
    }
    oss << "]}";
    send_http_json(s, 200, "OK", oss.str(), false);

    if (need_rebind) {
        std::string rerr;
        if (!rebind_listener(next_host, next.port, static_cast<intptr_t>(prebound), &rerr)) {
            std::fprintf(stderr, "[WARN] Listener hot-rebind failed: %s\n", rerr.c_str());
        }
    }
}

void HttpServer::handle_api_logs(intptr_t sock, const HttpRequest& req) {
    SockType s = static_cast<SockType>(sock);
    if (!log_store_ || !log_store_->is_open()) {
        send_http_json(s, 200, "OK", "{\"used_bytes\":0,\"max_bytes\":0,\"total_entries\":0,\"blob_count\":0,\"image_count\":0,\"requests\":[]}", req.keep_alive);
        return;
    }
    if (req.path == "/api/logs") {
        size_t limit = 50;
        if (auto p = req.query.find("limit="); p != std::string::npos) {
            limit = std::clamp<size_t>(static_cast<size_t>(std::strtoull(req.query.c_str() + p + 6, nullptr, 10)), 1, 500);
        }
        send_http_json(s, 200, "OK", log_store_->list_recent_json(limit), req.keep_alive);
        return;
    }
    const std::string img_prefix = "/api/logs/images/";
    if (req.path.rfind(img_prefix, 0) == 0) {
        const std::string fname = req.path.substr(img_prefix.size());
        std::vector<uint8_t> bytes;
        std::string mime;
        if (!log_store_->read_image_file(fname, bytes, mime)) {
            send_http_json(s, 404, "Not Found", "{\"error\":{\"message\":\"Image not found\"}}", req.keep_alive);
            return;
        }
        send_http_raw(s, 200, "OK", mime.c_str(), bytes.data(), bytes.size(), req.keep_alive);
        return;
    }
    const std::string detail_prefix = "/api/logs/";
    if (req.path.rfind(detail_prefix, 0) == 0) {
        const std::string id = req.path.substr(detail_prefix.size());
        std::string detail_json;
        if (!log_store_->get_detail_json(id, detail_json)) {
            send_http_json(s, 404, "Not Found", "{\"error\":{\"message\":\"Request log not found\"}}", req.keep_alive);
            return;
        }
        send_http_json(s, 200, "OK", detail_json, req.keep_alive);
        return;
    }
    send_http_json(s, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}", req.keep_alive);
}

void HttpServer::handle_health(intptr_t sock, bool keep_alive) {
    auto m = scheduler_.metrics();
    std::string mid;
    {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        mid = scfg_.model_id;
    }
    std::ostringstream oss;
    oss << "{\"status\":\"ok\",\"model\":\"" << json_escape(mid) << "\","
        << "\"active_requests\":" << m.active_requests << ","
        << "\"queued_requests\":" << m.queued_requests << ","
        << "\"active_context_tokens\":" << m.active_context_tokens << ","
        << "\"max_context_tokens\":" << m.max_context_tokens << ","
        << "\"vision_available\":" << (m.vision_available ? "true" : "false") << ","
        << "\"ssd_cache_enabled\":" << (m.prefix_stats.ssd_budget_bytes > 0 ? "true" : "false") << ","
        << "\"ssd_cache_used_mib\":" << (m.prefix_stats.ssd_used_bytes / (1024ULL * 1024ULL)) << ","
        << "\"ssd_cache_budget_mib\":" << (m.prefix_stats.ssd_budget_bytes / (1024ULL * 1024ULL)) << ","
        << "\"vram_used_mib\":" << static_cast<int>(m.vram_used_mib) << ","
        << "\"vram_total_mib\":" << static_cast<int>(m.vram_total_mib) << ","
        << "\"gpu_util_pct\":" << m.gpu_util_pct << ","
        << "\"gpu_temp_c\":" << m.gpu_temp_c << ","
        << "\"gpu_power_w\":" << m.gpu_power_w << ","
        << "\"gpu_clock_sm_mhz\":" << m.gpu_clock_sm_mhz << ","
        << "\"gpu_clock_mem_mhz\":" << m.gpu_clock_mem_mhz << "}";
    send_http_json(static_cast<SockType>(sock), 200, "OK", oss.str(), keep_alive);
}

void HttpServer::handle_models(intptr_t sock, bool keep_alive) {
    std::string mid;
    {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        mid = scfg_.model_id;
    }
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(mid)
        << "\",\"object\":\"model\",\"owned_by\":\"ink4060\"}]}";
    send_http_json(static_cast<SockType>(sock), 200, "OK", oss.str(), keep_alive);
}

void HttpServer::handle_metrics(intptr_t sock, bool keep_alive) {
    auto m = scheduler_.metrics();
    std::ostringstream oss;
    oss << "# ink4060 RTX 4060 Ti / 5060 Ti 16 GB Native C++20 Engine Metrics\n"
        << "ink4060_requests_total " << m.total_requests << "\n"
        << "ink4060_requests_completed " << m.completed_requests << "\n"
        << "ink4060_requests_failed " << m.failed_requests << "\n"
        << "ink4060_active_requests " << m.active_requests << "\n"
        << "ink4060_max_active_requests " << scheduler_.max_active_requests() << "\n"
        << "ink4060_queued_requests " << m.queued_requests << "\n"
        << "ink4060_context_pool_active_tokens " << m.active_context_tokens << "\n"
        << "ink4060_context_pool_max_tokens " << m.max_context_tokens << "\n"
        << "ink4060_kv_vram_blocks_used " << m.kv_stats.used_vram_blocks << "\n"
        << "ink4060_kv_vram_blocks_total " << m.kv_stats.total_vram_blocks << "\n"
        << "ink4060_kv_host_blocks_used " << m.kv_stats.used_host_blocks << "\n"
        << "ink4060_kv_host_blocks_total " << m.kv_stats.total_host_blocks << "\n"
        << "ink4060_virtual_slots_active " << m.kv_stats.active_virtual_slots << "\n"
        << "ink4060_virtual_slot_swaps_total " << m.kv_stats.virtual_slot_swaps << "\n"
        << "ink4060_prefix_reused_tokens_total " << m.total_reused_tokens << "\n"
        << "ink4060_prefix_ram_blocks_parked " << m.prefix_stats.ram_blocks_parked << "\n"
        << "ink4060_prefix_ram_used_bytes " << m.prefix_stats.ram_used_bytes << "\n"
        << "ink4060_prefix_ram_budget_bytes " << m.prefix_stats.ram_budget_bytes << "\n"
        << "ink4060_prefix_ssd_blocks_offloaded " << m.prefix_stats.ssd_blocks_offloaded << "\n"
        << "ink4060_prefix_ssd_blocks_stored " << m.prefix_stats.ssd_blocks_stored << "\n"
        << "ink4060_prefix_ssd_checkpoints_stored " << m.prefix_stats.ssd_checkpoints_stored << "\n"
        << "ink4060_prefix_ssd_dspark_checkpoints_stored " << m.prefix_stats.ssd_dspark_checkpoints_stored << "\n"
        << "ink4060_prefix_ssd_used_bytes " << m.prefix_stats.ssd_used_bytes << "\n"
        << "ink4060_prefix_ssd_budget_bytes " << m.prefix_stats.ssd_budget_bytes << "\n"
        << "ink4060_prefix_ram_to_ssd_offloads_total " << m.prefix_stats.total_ram_to_ssd_offloads << "\n"
        << "ink4060_prefix_ssd_hits_total " << m.prefix_stats.total_ssd_hits << "\n"
        << "ink4060_prefix_ssd_promotions_total " << m.prefix_stats.total_ssd_to_vram_promotions << "\n"
        << "ink4060_prefix_ssd_dspark_hits_total " << m.prefix_stats.total_ssd_dspark_hits << "\n"
        << "ink4060_prefix_ssd_evictions_total " << m.prefix_stats.total_ssd_evictions << "\n"
        << "ink4060_prefix_ssd_bytes_written_total " << m.prefix_stats.total_ssd_bytes_written << "\n"
        << "ink4060_prefix_ssd_bytes_read_total " << m.prefix_stats.total_ssd_bytes_read << "\n"
        << "ink4060_prompt_tokens_total " << m.total_prompt_tokens << "\n"
        << "ink4060_generated_tokens_total " << m.total_generated_tokens << "\n"
        << "ink4060_vision_available " << (m.vision_available ? 1 : 0) << "\n"
        << "ink4060_vision_images_encoded_total " << m.total_images_encoded << "\n"
        << "ink4060_dspark_rounds_total " << m.dspark_stats.total_rounds << "\n"
        << "ink4060_dspark_drafted_total " << m.dspark_stats.total_drafted << "\n"
        << "ink4060_dspark_accepted_total " << m.dspark_stats.total_accepted_drafts << "\n"
        << "ink4060_dspark_accept_rate " << m.dspark_stats.accept_rate() << "\n"
        << "ink4060_dspark_avg_tokens_per_round " << m.dspark_stats.avg_tokens_per_round() << "\n"
        << "ink4060_last_total_decode_tps " << m.last_decode_tps << "\n"
        << "ink4060_last_stream_decode_tps " << m.last_stream_decode_tps << "\n"
        << "ink4060_last_decode_ways " << m.last_decode_ways << "\n"
        << "ink4060_vram_used_mib " << m.vram_used_mib << "\n"
        << "ink4060_vram_total_mib " << m.vram_total_mib << "\n"
        << "ink4060_gpu_utilization_percent " << m.gpu_util_pct << "\n"
        << "ink4060_gpu_memory_utilization_percent " << m.mem_util_pct << "\n"
        << "ink4060_gpu_temperature_celsius " << m.gpu_temp_c << "\n"
        << "ink4060_gpu_power_watts " << m.gpu_power_w << "\n"
        << "ink4060_gpu_power_limit_watts " << m.gpu_power_limit_w << "\n"
        << "ink4060_gpu_clock_sm_mhz " << m.gpu_clock_sm_mhz << "\n"
        << "ink4060_gpu_clock_mem_mhz " << m.gpu_clock_mem_mhz << "\n";
    send_http_text(static_cast<SockType>(sock), 200, "OK", oss.str(), keep_alive);
}

// =============================================================================
// OpenAI POST /v1/chat/completions & POST /v1/completions
// =============================================================================
bool HttpServer::handle_chat_or_completion(intptr_t sock, const HttpRequest& hreq, bool is_chat) {
    SockType s = static_cast<SockType>(sock);
    const bool keep_alive = hreq.keep_alive;
    JsonParser parser{hreq.body, 0};
    JsonVal root;
    if (!parser.parse_val(root) || root.type != JsonVal::J_OBJ) {
        return send_http_json(s, 400, "Bad Request",
                              "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}", keep_alive);
    }

    ServerConfig sc;
    {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        sc = scfg_;
    }

    auto req = std::make_shared<InferenceRequest>();
    req->id = scheduler_.allocate_request_id();
    req->is_chat = is_chat;
    req->use_dspark = sc.default_use_dspark;
    if (const auto* v = root.get("stream"); v && v->type == JsonVal::J_BOOL) req->stream = v->b;

    bool include_stream_usage = false;
    if (const auto* so = root.get("stream_options"); so && so->type == JsonVal::J_OBJ) {
        if (const auto* iu = so->get("include_usage"); iu && iu->type == JsonVal::J_BOOL) {
            include_stream_usage = iu->b;
        }
    }

    if (const auto* v = root.get("max_tokens"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->max_tokens = std::max(1, static_cast<int>(std::min<double>(v->num, 1e6)));
    }
    if (const auto* v = root.get("max_completion_tokens"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->max_tokens = std::max(1, static_cast<int>(std::min<double>(v->num, 1e6)));
    }
    if (const auto* v = root.get("temperature"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->sampling.temperature = std::max(0.0f, static_cast<float>(v->num));
    }
    if (const auto* v = root.get("top_p"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->sampling.top_p = (v->num > 0.0) ? static_cast<float>(std::min<double>(v->num, 1.0)) : 1.0f;
    }
    if (const auto* v = root.get("top_k"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->sampling.top_k = std::max(0, static_cast<int>(v->num));
    }
    if (const auto* v = root.get("min_p"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->sampling.min_p = std::clamp(static_cast<float>(v->num), 0.0f, 1.0f);
    }
    if (const auto* v = root.get("repetition_penalty"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->sampling.repetition_penalty = std::clamp(static_cast<float>(v->num), 0.1f, 10.0f);
    }
    if (const auto* v = root.get("presence_penalty"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->sampling.presence_penalty = std::clamp(static_cast<float>(v->num), -2.0f, 2.0f);
    }
    if (const auto* v = root.get("frequency_penalty"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->sampling.frequency_penalty = std::clamp(static_cast<float>(v->num), -2.0f, 2.0f);
    }
    if (const auto* v = root.get("seed"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->sampling.seed = static_cast<uint64_t>(static_cast<int64_t>(v->num));
    } else {
        const uint64_t t_ns = static_cast<uint64_t>(
            std::chrono::high_resolution_clock::now().time_since_epoch().count());
        uint64_t rd_mix = 0;
        try {
            std::random_device rd;
            rd_mix = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        } catch (...) {
            rd_mix = 0x9E3779B97F4A7C15ULL;
        }
        req->sampling.seed = t_ns ^ rd_mix ^ (req->id * 0x517CC1B727220A95ULL);
    }
    if (const auto* v = root.get("draft"); v && v->type == JsonVal::J_BOOL) req->use_dspark = v->b;

    if (const auto* v = root.get("stop")) {
        if (v->type == JsonVal::J_STR && !v->str.empty()) req->stop_strings.push_back(v->str);
        else if (v->type == JsonVal::J_ARR) {
            for (const auto& item : v->arr) {
                if (item.type == JsonVal::J_STR && !item.str.empty()) req->stop_strings.push_back(item.str);
            }
        }
    }

    std::string effort = sc.default_reasoning_effort;
    if (const auto* v = root.get("reasoning_effort"); v && v->type == JsonVal::J_STR) effort = v->str;
    else if (const auto* v = root.get("effort"); v && v->type == JsonVal::J_STR) effort = v->str;

    // Parse OpenAI tool_choice + tools
    bool disable_tools = false;
    std::string filter_tool_name;
    if (const auto* tc = root.get("tool_choice")) {
        if (tc->type == JsonVal::J_STR && tc->str == "none") {
            disable_tools = true;
        } else if (tc->type == JsonVal::J_OBJ) {
            if (const auto* fn = tc->get("function"); fn && fn->type == JsonVal::J_OBJ) {
                if (const auto* nv = fn->get("name"); nv && nv->type == JsonVal::J_STR) filter_tool_name = nv->str;
            }
        }
    }
    const std::string tools_declare_json =
        is_chat ? build_tools_declare_json(root.get("tools"), false, filter_tool_name, disable_tools) : "";

    std::vector<std::string> log_messages;
    std::vector<std::string> log_image_files;

    if (is_chat) {
        const auto* mv = root.get("messages");
        if (!mv || mv->type != JsonVal::J_ARR || mv->arr.empty()) {
            return send_http_json(s, 400, "Bad Request",
                                  "{\"error\":{\"message\":\"Missing messages array\",\"type\":\"invalid_request_error\"}}", keep_alive);
        }
        std::vector<ChatMessage> msgs;
        msgs.reserve(mv->arr.size());
        std::vector<RgbImage> decoded_imgs;
        const VisionConfig& vcfg = scheduler_.config().vision;
        for (const auto& item : mv->arr) {
            if (item.type != JsonVal::J_OBJ) continue;
            ChatMessage cm{};
            if (const auto* r = item.get("role"); r && r->type == JsonVal::J_STR) {
                cm.role = (r->str == "developer") ? "system" : r->str;
            }
            if (const auto* rc = item.get("reasoning_content"); rc && rc->type == JsonVal::J_STR) cm.reasoning_content = rc->str;
            if (const auto* nm = item.get("name"); nm && nm->type == JsonVal::J_STR) cm.name = nm->str;
            if (const auto* tcid = item.get("tool_call_id"); tcid && tcid->type == JsonVal::J_STR) cm.tool_call_id = tcid->str;

            // Parse assistant tool_calls
            if (const auto* tcs = item.get("tool_calls"); tcs && tcs->type == JsonVal::J_ARR) {
                for (const auto& tc_item : tcs->arr) {
                    if (tc_item.type != JsonVal::J_OBJ) continue;
                    ChatToolCall ctc{};
                    if (const auto* idv = tc_item.get("id"); idv && idv->type == JsonVal::J_STR) ctc.id = idv->str;
                    const JsonVal* fn = tc_item.get("function");
                    if (fn && fn->type == JsonVal::J_OBJ) {
                        if (const auto* nv = fn->get("name"); nv && nv->type == JsonVal::J_STR) ctc.name = nv->str;
                        ctc.arguments_json = canonicalize_args_object(fn->get("arguments"));
                    } else {
                        if (const auto* nv = tc_item.get("name"); nv && nv->type == JsonVal::J_STR) ctc.name = nv->str;
                        ctc.arguments_json = canonicalize_args_object(tc_item.get("arguments"));
                    }
                    if (!ctc.name.empty()) cm.tool_calls.push_back(std::move(ctc));
                }
            }

            std::vector<std::string> msg_img_files;
            std::vector<std::pair<int, int>> msg_img_dims;
            if (const auto* c = item.get("content")) {
                if (c->type == JsonVal::J_STR) {
                    cm.content = c->str;
                } else if (c->type == JsonVal::J_ARR) {
                    for (const auto& part : c->arr) {
                        if (part.type == JsonVal::J_STR) {
                            cm.parts.push_back(ChatContentPart{"text", part.str, 1});
                            continue;
                        }
                        if (part.type != JsonVal::J_OBJ) continue;
                        std::string ptype = "text";
                        if (const auto* tv = part.get("type"); tv && tv->type == JsonVal::J_STR) ptype = tv->str;
                        if (ptype == "text" || ptype == "input_text") {
                            std::string tstr;
                            if (const auto* tx = part.get("text"); tx && tx->type == JsonVal::J_STR) tstr = tx->str;
                            cm.parts.push_back(ChatContentPart{"text", std::move(tstr), 1});
                        } else if (ptype == "image_url" || ptype == "image" || ptype == "input_image") {
                            if (!scheduler_.has_vision()) {
                                return send_http_json(s, 400, "Bad Request",
                                                      "{\"error\":{\"message\":\"Vision weights (model.visual.*) are not present in this .ik4060 model\",\"type\":\"invalid_request_error\"}}", keep_alive);
                            }
                            std::string url_str;
                            if (const auto* iu = part.get("image_url")) {
                                if (iu->type == JsonVal::J_STR) url_str = iu->str;
                                else if (iu->type == JsonVal::J_OBJ) {
                                    if (const auto* u = iu->get("url"); u && u->type == JsonVal::J_STR) url_str = u->str;
                                }
                            } else if (const auto* u = part.get("url"); u && u->type == JsonVal::J_STR) {
                                url_str = u->str;
                            } else if (const auto* u = part.get("image"); u && u->type == JsonVal::J_STR) {
                                url_str = u->str;
                            }
                            if (url_str.empty()) {
                                return send_http_json(s, 400, "Bad Request",
                                                      "{\"error\":{\"message\":\"Missing image_url.url in image content part\",\"type\":\"invalid_request_error\"}}", keep_alive);
                            }
                            RgbImage rgb{};
                            std::vector<uint8_t> raw_img;
                            std::string media_type;
                            std::string ierr;
                            if (!decode_data_uri_image(url_str, rgb, raw_img, media_type, &ierr)) {
                                return send_http_json(s, 400, "Bad Request",
                                                      "{\"error\":{\"message\":\"" + json_escape(ierr) + "\",\"type\":\"invalid_request_error\"}}", keep_alive);
                            }
                            if (log_store_ && log_store_->is_open() && !raw_img.empty()) {
                                std::string fname = log_store_->save_image(raw_img.data(), raw_img.size(), media_type);
                                msg_img_files.push_back(fname);
                                msg_img_dims.emplace_back(rgb.width, rgb.height);
                                if (!fname.empty()) log_image_files.push_back(fname);
                            }
                            int gh_m = 0, gw_m = 0;
                            const int max_img_toks = scheduler_.max_image_tokens();
                            VisionEncoder::compute_image_grid(rgb.width, rgb.height, vcfg, max_img_toks, gh_m, gw_m);
                            const int n_tok = gh_m * gw_m;
                            decoded_imgs.push_back(std::move(rgb));
                            cm.parts.push_back(ChatContentPart{"image", "", n_tok});
                        } else if (ptype == "audio" || ptype == "input_audio" || ptype == "audio_url") {
                            return send_http_json(s, 400, "Bad Request",
                                                  "{\"error\":{\"message\":\"Inkling 2 does not accept audio input\",\"type\":\"invalid_request_error\"}}", keep_alive);
                        } else {
                            return send_http_json(s, 400, "Bad Request",
                                                  "{\"error\":{\"message\":\"Unsupported content part type: " + json_escape(ptype) + "\",\"type\":\"invalid_request_error\"}}", keep_alive);
                        }
                    }
                }
            }
            if (log_store_ && log_store_->is_open()) {
                log_messages.push_back(canonical_log_msg_json(cm, msg_img_files, msg_img_dims));
            }
            msgs.push_back(std::move(cm));
        }

        std::string err;
        std::vector<ChatImageSpan> img_spans;
        if (!tok_.tokenize_chat_messages(msgs, effort, req->prompt_ids, &img_spans, &err, tools_declare_json)) {
            return send_http_json(s, 400, "Bad Request",
                                  "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"invalid_request_error\"}}", keep_alive);
        }
        req->cache_key_ids = req->prompt_ids;
        if (!decoded_imgs.empty()) {
            if (img_spans.size() != decoded_imgs.size()) {
                return send_http_json(s, 400, "Bad Request",
                                      "{\"error\":{\"message\":\"Internal image placeholder span mismatch\",\"type\":\"invalid_request_error\"}}", keep_alive);
            }
            req->images.reserve(decoded_imgs.size());
            for (size_t img_idx = 0; img_idx < decoded_imgs.size(); ++img_idx) {
                const int start_pos = img_spans[img_idx].start_pos;
                const int n_tok = img_spans[img_idx].num_tokens;
                const uint64_t chash = decoded_imgs[img_idx].content_hash;
                InferenceRequest::PendingImage pi{};
                pi.start_pos = start_pos;
                pi.expected_tokens = n_tok;
                pi.rgb = std::move(decoded_imgs[img_idx]);
                req->images.push_back(std::move(pi));
                for (int k = 0; k < n_tok; ++k) {
                    const uint64_t mix = chash ^ (static_cast<uint64_t>(k + 1) * 0x9E3779B97F4A7C15ULL);
                    const int32_t syn_key = -static_cast<int32_t>((mix & 0x3FFFFFFFULL) + 1ULL);
                    req->cache_key_ids[static_cast<size_t>(start_pos + k)] = syn_key;
                }
            }
        }

        if (!msgs.empty() && msgs[0].role == "system") {
            std::vector<ChatMessage> sys_only = {msgs[0], ChatMessage{"user", "", "", "", {}, {}, ""}};
            std::vector<int32_t> sys_ids;
            if (tok_.tokenize_chat_messages(sys_only, effort, sys_ids, nullptr, nullptr, tools_declare_json)) {
                size_t common = 0;
                while (common < sys_ids.size() && common < req->prompt_ids.size() &&
                       sys_ids[common] == req->prompt_ids[common]) {
                    ++common;
                }
                req->system_prefix_aligned = static_cast<int>((common / kKvBlockTokens) * kKvBlockTokens);
            }
        }
    } else {
        const auto* pv = root.get("prompt");
        if (!pv || pv->type != JsonVal::J_STR) {
            return send_http_json(s, 400, "Bad Request",
                                  "{\"error\":{\"message\":\"Missing prompt string\",\"type\":\"invalid_request_error\"}}", keep_alive);
        }
        req->prompt_ids = tok_.encode(pv->str, true);
        req->cache_key_ids = req->prompt_ids;
        if (log_store_ && log_store_->is_open()) {
            log_messages.push_back("{\"role\":\"user\",\"content\":\"" + json_escape(pv->str) + "\"}");
        }
    }

    const size_t max_ctx = scheduler_.max_context_tokens();
    if (req->prompt_ids.empty()) {
        return send_http_json(s, 400, "Bad Request",
                              "{\"error\":{\"message\":\"Prompt tokenized to 0 tokens\",\"type\":\"invalid_request_error\"}}", keep_alive);
    }
    if (req->prompt_ids.size() + 16 > max_ctx) {
        std::ostringstream eoss;
        eoss << "{\"error\":{\"message\":\"Prompt length (" << req->prompt_ids.size()
             << " tokens) exceeds total dynamic context pool capacity (" << max_ctx
             << " tokens)\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}";
        return send_http_json(s, 400, "Bad Request", eoss.str(), keep_alive);
    }

    const int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
                                   std::chrono::system_clock::now().time_since_epoch()).count();
    const std::string req_id_str = (is_chat ? "chatcmpl-" : "cmpl-") + std::to_string(created_ts) +
                                   "-" + std::to_string(req->id);
    const std::string model_id_escaped = json_escape(sc.model_id);
    const bool is_stream = req->stream;
    const bool use_chunked_sse = is_stream && keep_alive;

    struct RequestSyncState {
        std::mutex mu;
        std::condition_variable cv;
        bool is_done = false;
        std::atomic<bool> disconnected{false};
        bool sent_role_header = false;
        std::string raw_text;
        std::string final_reason = "stop";
        std::string final_error;
        RequestTimings final_timings{};
        ModelOutputParser parser;

        RequestSyncState(uint64_t rid) : parser(rid, "call_") {}
    };
    auto sync = std::make_shared<RequestSyncState>(req->id);

    if (is_stream) {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 200 OK\r\n"
            << "Content-Type: text/event-stream; charset=utf-8\r\n"
            << "Cache-Control: no-cache\r\n"
            << "Access-Control-Allow-Origin: *\r\n";
        if (use_chunked_sse) {
            hdr << "Transfer-Encoding: chunked\r\n"
                << "Connection: keep-alive\r\n"
                << "Keep-Alive: timeout=30\r\n\r\n";
        } else {
            hdr << "Connection: close\r\n\r\n";
        }
        std::string hstr = hdr.str();
        if (!send_all(s, hstr.data(), hstr.size())) return false;

        if (is_chat) {
            auto send_chat_delta = [sync, s, use_chunked_sse, req_id_str, created_ts, model_id_escaped](const std::string& delta_obj) {
                if (sync->disconnected.load()) return;
                std::ostringstream oss;
                oss << "data: {\"id\":\"" << req_id_str << "\",\"object\":\"chat.completion.chunk\","
                    << "\"created\":" << created_ts << ",\"model\":\"" << model_id_escaped << "\","
                    << "\"choices\":[{\"index\":0,\"delta\":" << delta_obj << ",\"finish_reason\":null}]}\n\n";
                if (!send_sse_chunk(s, use_chunked_sse, oss.str())) {
                    sync->disconnected.store(true);
                }
            };
            sync->parser.on_thinking = [sync, send_chat_delta](const std::string& t) {
                std::string role_prefix = sync->sent_role_header ? "" : "\"role\":\"assistant\",";
                sync->sent_role_header = true;
                send_chat_delta("{" + role_prefix + "\"reasoning_content\":\"" + json_escape(t) + "\"}");
            };
            sync->parser.on_text = [sync, send_chat_delta](const std::string& t) {
                std::string role_prefix = sync->sent_role_header ? "" : "\"role\":\"assistant\",";
                sync->sent_role_header = true;
                send_chat_delta("{" + role_prefix + "\"content\":\"" + json_escape(t) + "\"}");
            };
            sync->parser.on_tool_call = [sync, send_chat_delta](const ParsedToolCall& tc) {
                std::string role_prefix = sync->sent_role_header ? "" : "\"role\":\"assistant\",";
                sync->sent_role_header = true;
                const size_t idx = sync->parser.tool_calls().size() - 1;
                std::ostringstream d;
                d << "{" << role_prefix << "\"tool_calls\":[{\"index\":" << idx
                  << ",\"id\":\"" << json_escape(tc.id) << "\",\"type\":\"function\",\"function\":{"
                  << "\"name\":\"" << json_escape(tc.name) << "\",\"arguments\":\""
                  << json_escape(tc.arguments_json) << "\"}}]}";
                send_chat_delta(d.str());
            };
        }
    }

    req->on_event = [sync, s, is_stream, is_chat, use_chunked_sse, include_stream_usage,
                     req_id_str, created_ts, model_id_escaped](
                        const std::string& delta, bool finished,
                        const std::string& finish_reason,
                        const RequestTimings& timings,
                        const std::string& error) -> bool {
        if (is_stream) {
            if (!sync->disconnected.load() && !delta.empty()) {
                if (is_chat) {
                    sync->parser.feed(delta);
                } else {
                    sync->raw_text += delta;
                    std::ostringstream oss;
                    oss << "data: {\"id\":\"" << req_id_str << "\",\"object\":\"text_completion\","
                        << "\"created\":" << created_ts << ",\"model\":\"" << model_id_escaped << "\","
                        << "\"choices\":[{\"index\":0,\"text\":\"" << json_escape(delta)
                        << "\",\"finish_reason\":null}]}\n\n";
                    if (!send_sse_chunk(s, use_chunked_sse, oss.str())) {
                        sync->disconnected.store(true);
                        return false;
                    }
                }
                if (sync->disconnected.load()) return false;
            }
            if (finished) {
                if (is_chat) sync->parser.finish();
                std::string eff_reason = finish_reason;
                if (is_chat && !sync->parser.tool_calls().empty() && eff_reason == "stop") {
                    eff_reason = "tool_calls";
                }
                if (!sync->disconnected.load()) {
                    if (!error.empty() && error != "client_disconnected") {
                        std::string err_sse = "data: {\"error\":{\"message\":\"" + json_escape(error) +
                                              "\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n";
                        if (!send_sse_chunk(s, use_chunked_sse, err_sse) || !send_sse_end(s, use_chunked_sse)) {
                            sync->disconnected.store(true);
                        }
                    } else {
                        const int eval_p = std::max(0, timings.prompt_tokens - timings.reused_tokens);
                        const double p_tps = (timings.prompt_ms > 0.0) ? (eval_p * 1000.0 / timings.prompt_ms) : 0.0;
                        const double d_tps = (timings.predicted_ms > 0.0 && timings.completion_tokens > 1)
                                                 ? ((timings.completion_tokens - 1) * 1000.0 / timings.predicted_ms)
                                                 : 0.0;
                        std::ostringstream usage_ss;
                        usage_ss << "{\"prompt_tokens\":" << timings.prompt_tokens
                                 << ",\"completion_tokens\":" << timings.completion_tokens
                                 << ",\"total_tokens\":" << (timings.prompt_tokens + timings.completion_tokens)
                                 << ",\"prompt_tokens_details\":{\"cached_tokens\":" << timings.reused_tokens << "}}";
                        std::ostringstream tim_ss;
                        tim_ss << "{\"prompt_n\":" << eval_p
                               << ",\"cache_n\":" << timings.reused_tokens
                               << ",\"prompt_ms\":" << timings.prompt_ms
                               << ",\"prompt_per_second\":" << p_tps
                               << ",\"predicted_n\":" << timings.completion_tokens
                               << ",\"predicted_ms\":" << timings.predicted_ms
                               << ",\"predicted_per_second\":" << d_tps
                               << ",\"draft_proposed\":" << timings.draft_proposed
                               << ",\"draft_accepted\":" << timings.draft_accepted << "}";

                        std::ostringstream oss;
                        if (include_stream_usage) {
                            // Exact OpenAI stream_options.include_usage=true spec: finish chunk, then usage-only chunk!
                            oss << "data: {\"id\":\"" << req_id_str << "\",\"object\":\""
                                << (is_chat ? "chat.completion.chunk" : "text_completion") << "\","
                                << "\"created\":" << created_ts << ",\"model\":\"" << model_id_escaped << "\","
                                << "\"choices\":[{\"index\":0," << (is_chat ? "\"delta\":{}" : "\"text\":\"\"")
                                << ",\"finish_reason\":\"" << json_escape(eff_reason) << "\"}]}\n\n"
                                << "data: {\"id\":\"" << req_id_str << "\",\"object\":\""
                                << (is_chat ? "chat.completion.chunk" : "text_completion") << "\","
                                << "\"created\":" << created_ts << ",\"model\":\"" << model_id_escaped << "\","
                                << "\"choices\":[],\"usage\":" << usage_ss.str()
                                << ",\"timings\":" << tim_ss.str() << "}\n\n"
                                << "data: [DONE]\n\n";
                        } else {
                            oss << "data: {\"id\":\"" << req_id_str << "\",\"object\":\""
                                << (is_chat ? "chat.completion.chunk" : "text_completion") << "\","
                                << "\"created\":" << created_ts << ",\"model\":\"" << model_id_escaped << "\","
                                << "\"choices\":[{\"index\":0," << (is_chat ? "\"delta\":{}" : "\"text\":\"\"")
                                << ",\"finish_reason\":\"" << json_escape(eff_reason) << "\"}],"
                                << "\"usage\":" << usage_ss.str()
                                << ",\"timings\":" << tim_ss.str() << "}\n\n"
                                << "data: [DONE]\n\n";
                        }
                        if (!send_sse_chunk(s, use_chunked_sse, oss.str()) || !send_sse_end(s, use_chunked_sse)) {
                            sync->disconnected.store(true);
                        }
                    }
                }
                std::lock_guard<std::mutex> lk(sync->mu);
                sync->final_reason = eff_reason;
                sync->final_error = error;
                sync->final_timings = timings;
                sync->is_done = true;
                sync->cv.notify_one();
            }
            return !sync->disconnected.load();
        } else {
            if (!delta.empty()) {
                if (is_chat) sync->parser.feed(delta);
                else sync->raw_text += delta;
            }
            if (finished) {
                if (is_chat) sync->parser.finish();
                std::string eff_reason = finish_reason;
                if (is_chat && !sync->parser.tool_calls().empty() && eff_reason == "stop") {
                    eff_reason = "tool_calls";
                }
                std::lock_guard<std::mutex> lk(sync->mu);
                sync->final_reason = eff_reason;
                sync->final_error = error;
                sync->final_timings = timings;
                sync->is_done = true;
                sync->cv.notify_one();
            }
            return true;
        }
    };

    scheduler_.enqueue(req);

    // Wait while polling client socket every 50ms for immediate GPU cancellation on disconnect!
    {
        std::unique_lock<std::mutex> lk(sync->mu);
        while (!sync->is_done) {
            if (sync->cv.wait_for(lk, std::chrono::milliseconds(50), [&]() { return sync->is_done; })) {
                break;
            }
            if (is_client_socket_disconnected(s)) {
                sync->disconnected.store(true);
                req->cancelled.store(true);
            }
        }
    }

    int final_http_status = 200;
    bool conn_ok = !sync->disconnected.load();
    const auto& ft = sync->final_timings;
    const int eval_prompt = std::max(0, ft.prompt_tokens - ft.reused_tokens);
    const double p_tps = (ft.prompt_ms > 0.0) ? (eval_prompt * 1000.0 / ft.prompt_ms) : 0.0;
    const double d_tps = (ft.predicted_ms > 0.0 && ft.completion_tokens > 1)
                             ? ((ft.completion_tokens - 1) * 1000.0 / ft.predicted_ms)
                             : 0.0;

    if (!is_stream && !sync->disconnected.load()) {
        if (!sync->final_error.empty()) {
            const bool is_ctx_err = (sync->final_error.find("exceeds total dynamic context pool") != std::string::npos);
            final_http_status = is_ctx_err ? 400 : 500;
            if (is_ctx_err) {
                conn_ok = send_http_json(s, 400, "Bad Request",
                                         "{\"error\":{\"message\":\"" + json_escape(sync->final_error) +
                                             "\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}", keep_alive);
            } else {
                conn_ok = send_http_json(s, 500, "Internal Server Error",
                                         "{\"error\":{\"message\":\"" + json_escape(sync->final_error) + "\"}}", keep_alive);
            }
        } else {
            std::ostringstream oss;
            if (is_chat) {
                const std::string& content_str = sync->parser.full_text();
                const std::string& think_str = sync->parser.full_thinking();
                const auto& tcs = sync->parser.tool_calls();
                oss << "{\"id\":\"" << req_id_str << "\",\"object\":\"chat.completion\","
                    << "\"created\":" << created_ts << ",\"model\":\"" << model_id_escaped << "\","
                    << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",";
                if (!content_str.empty() || tcs.empty()) {
                    oss << "\"content\":\"" << json_escape(content_str) << "\"";
                } else {
                    oss << "\"content\":null";
                }
                if (!think_str.empty()) {
                    oss << ",\"reasoning_content\":\"" << json_escape(think_str) << "\"";
                }
                if (!tcs.empty()) {
                    oss << ",\"tool_calls\":[";
                    for (size_t i = 0; i < tcs.size(); ++i) {
                        if (i) oss << ",";
                        oss << "{\"id\":\"" << json_escape(tcs[i].id) << "\",\"type\":\"function\",\"function\":{"
                            << "\"name\":\"" << json_escape(tcs[i].name) << "\",\"arguments\":\""
                            << json_escape(tcs[i].arguments_json) << "\"}}";
                    }
                    oss << "]";
                }
                oss << "},\"finish_reason\":\"" << json_escape(sync->final_reason) << "\"}],";
            } else {
                oss << "{\"id\":\"" << req_id_str << "\",\"object\":\"text_completion\","
                    << "\"created\":" << created_ts << ",\"model\":\"" << model_id_escaped << "\","
                    << "\"choices\":[{\"index\":0,\"text\":\"" << json_escape(sync->raw_text)
                    << "\",\"finish_reason\":\"" << json_escape(sync->final_reason) << "\"}],";
            }
            oss << "\"usage\":{\"prompt_tokens\":" << ft.prompt_tokens
                << ",\"completion_tokens\":" << ft.completion_tokens
                << ",\"total_tokens\":" << (ft.prompt_tokens + ft.completion_tokens)
                << ",\"prompt_tokens_details\":{\"cached_tokens\":" << ft.reused_tokens << "}},"
                << "\"timings\":{\"prompt_n\":" << eval_prompt
                << ",\"cache_n\":" << ft.reused_tokens
                << ",\"prompt_ms\":" << ft.prompt_ms
                << ",\"prompt_per_second\":" << p_tps
                << ",\"predicted_n\":" << ft.completion_tokens
                << ",\"predicted_ms\":" << ft.predicted_ms
                << ",\"predicted_per_second\":" << d_tps
                << ",\"draft_proposed\":" << ft.draft_proposed
                << ",\"draft_accepted\":" << ft.draft_accepted << "}}";
            conn_ok = send_http_json(s, 200, "OK", oss.str(), keep_alive);
        }
    }

    if (log_store_ && log_store_->is_open()) {
        LoggedRequestInput lin{};
        lin.id = req_id_str;
        lin.protocol = "openai";
        lin.endpoint = is_chat ? "/v1/chat/completions" : "/v1/completions";
        lin.model = sc.model_id;
        lin.stream = is_stream;
        lin.http_status = sync->final_error.empty() ? final_http_status : (final_http_status == 200 ? 499 : final_http_status);
        lin.finish_reason = sync->final_reason;
        lin.error = sync->final_error;
        lin.canonical_messages_json = std::move(log_messages);
        lin.tools_json = tools_declare_json;
        lin.response_thinking = is_chat ? sync->parser.full_thinking() : "";
        lin.response_content = is_chat ? sync->parser.full_text() : sync->raw_text;
        for (const auto& tc : sync->parser.tool_calls()) {
            lin.response_tool_calls.push_back(LoggedToolCall{tc.id, tc.name, tc.arguments_json});
        }
        lin.image_files = std::move(log_image_files);
        lin.prompt_tokens = ft.prompt_tokens;
        lin.cached_tokens = ft.reused_tokens;
        lin.completion_tokens = ft.completion_tokens;
        lin.prompt_ms = ft.prompt_ms;
        lin.predicted_ms = ft.predicted_ms;
        lin.prefill_tps = p_tps;
        lin.decode_tps = d_tps;
        lin.draft_proposed = ft.draft_proposed;
        lin.draft_accepted = ft.draft_accepted;
        log_store_->log_request(lin);
    }
    return conn_ok && (!is_stream || use_chunked_sse);
}

// =============================================================================
// Anthropic POST /v1/messages & POST /v1/messages/count_tokens
// =============================================================================
bool HttpServer::handle_anthropic_messages(intptr_t sock, const HttpRequest& hreq, bool count_tokens_only) {
    SockType s = static_cast<SockType>(sock);
    const bool keep_alive = hreq.keep_alive;
    auto send_anth_err = [&](int code, const char* status, const char* err_type, const std::string& msg) -> bool {
        return send_http_json(s, code, status,
                              "{\"type\":\"error\",\"error\":{\"type\":\"" + std::string(err_type) +
                                  "\",\"message\":\"" + json_escape(msg) + "\"}}",
                              keep_alive);
    };

    JsonParser parser{hreq.body, 0};
    JsonVal root;
    if (!parser.parse_val(root) || root.type != JsonVal::J_OBJ) {
        return send_anth_err(400, "Bad Request", "invalid_request_error", "Invalid JSON body");
    }

    ServerConfig sc;
    {
        std::lock_guard<std::mutex> lk(cfg_mu_);
        sc = scfg_;
    }

    auto req = std::make_shared<InferenceRequest>();
    req->id = scheduler_.allocate_request_id();
    req->is_chat = true;
    req->use_dspark = sc.default_use_dspark;
    req->max_tokens = 4096;

    std::string resp_model = sc.model_id;
    if (const auto* mv = root.get("model"); mv && mv->type == JsonVal::J_STR && !mv->str.empty()) {
        resp_model = mv->str;
    }
    if (const auto* v = root.get("stream"); v && v->type == JsonVal::J_BOOL) req->stream = v->b;
    if (const auto* v = root.get("max_tokens"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->max_tokens = std::max(1, static_cast<int>(std::min<double>(v->num, 1e6)));
    }
    if (const auto* v = root.get("temperature"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->sampling.temperature = std::max(0.0f, static_cast<float>(v->num));
    }
    if (const auto* v = root.get("top_p"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->sampling.top_p = (v->num > 0.0) ? static_cast<float>(std::min<double>(v->num, 1.0)) : 1.0f;
    }
    if (const auto* v = root.get("top_k"); v && v->type == JsonVal::J_NUM && std::isfinite(v->num)) {
        req->sampling.top_k = std::max(0, static_cast<int>(v->num));
    }
    if (const auto* v = root.get("draft"); v && v->type == JsonVal::J_BOOL) req->use_dspark = v->b;

    // Fresh non-deterministic seed for sampled Anthropic requests
    {
        const uint64_t t_ns = static_cast<uint64_t>(
            std::chrono::high_resolution_clock::now().time_since_epoch().count());
        uint64_t rd_mix = 0x9E3779B97F4A7C15ULL;
        try {
            std::random_device rd;
            rd_mix = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        } catch (...) {}
        req->sampling.seed = t_ns ^ rd_mix ^ (req->id * 0x517CC1B727220A95ULL);
    }

    if (const auto* sv = root.get("stop_sequences"); sv && sv->type == JsonVal::J_ARR) {
        for (const auto& item : sv->arr) {
            if (item.type == JsonVal::J_STR && !item.str.empty()) req->stop_strings.push_back(item.str);
        }
    }

    // Thinking configuration: {"type":"enabled","budget_tokens":N} | {"type":"adaptive"} | {"type":"disabled"}
    std::string effort = sc.default_reasoning_effort;
    if (const auto* tv = root.get("thinking"); tv && tv->type == JsonVal::J_OBJ) {
        std::string ttype;
        if (const auto* tt = tv->get("type"); tt && tt->type == JsonVal::J_STR) ttype = tt->str;
        if (ttype == "enabled") {
            int budget = 4096;
            if (const auto* bt = tv->get("budget_tokens"); bt && bt->type == JsonVal::J_NUM && std::isfinite(bt->num)) {
                budget = static_cast<int>(bt->num);
            }
            effort = map_thinking_budget_to_effort(budget);
        } else if (ttype == "adaptive") {
            effort = "medium";
            if (const auto* oc = root.get("output_config"); oc && oc->type == JsonVal::J_OBJ) {
                if (const auto* ef = oc->get("effort"); ef && ef->type == JsonVal::J_STR) effort = ef->str;
            }
        } else if (ttype == "disabled") {
            effort = "none";
        }
    }

    // Note: gracefully ignore `context_management`, `metadata`, `service_tier`, etc. without 400!
    // Tools + tool_choice
    bool disable_tools = false;
    std::string filter_tool_name;
    if (const auto* tc = root.get("tool_choice"); tc && tc->type == JsonVal::J_OBJ) {
        std::string tct;
        if (const auto* t = tc->get("type"); t && t->type == JsonVal::J_STR) tct = t->str;
        if (tct == "none") disable_tools = true;
        else if (tct == "tool") {
            if (const auto* nv = tc->get("name"); nv && nv->type == JsonVal::J_STR) filter_tool_name = nv->str;
        }
    }
    const std::string tools_declare_json =
        build_tools_declare_json(root.get("tools"), true, filter_tool_name, disable_tools);

    bool has_cache_control = false;
    if (const auto* tools_v = root.get("tools"); tools_v && tools_v->type == JsonVal::J_ARR) {
        for (const auto& t : tools_v->arr) {
            if (t.type == JsonVal::J_OBJ && t.get("cache_control")) has_cache_control = true;
        }
    }

    std::vector<ChatMessage> msgs;
    std::vector<RgbImage> decoded_imgs;
    std::vector<std::string> log_messages;
    std::vector<std::string> log_image_files;
    const VisionConfig& vcfg = scheduler_.config().vision;

    // 1. Parse `system` (string OR array of text blocks with optional cache_control)
    if (const auto* sysv = root.get("system")) {
        std::string sys_text;
        if (sysv->type == JsonVal::J_STR) {
            sys_text = sysv->str;
        } else if (sysv->type == JsonVal::J_ARR) {
            for (const auto& blk : sysv->arr) {
                if (blk.type == JsonVal::J_STR) {
                    if (!sys_text.empty()) sys_text += "\n\n";
                    sys_text += blk.str;
                } else if (blk.type == JsonVal::J_OBJ) {
                    if (blk.get("cache_control")) has_cache_control = true;
                    if (const auto* tx = blk.get("text"); tx && tx->type == JsonVal::J_STR && !tx->str.empty()) {
                        if (!sys_text.empty()) sys_text += "\n\n";
                        sys_text += tx->str;
                    }
                }
            }
        }
        if (!sys_text.empty()) {
            ChatMessage sm{};
            sm.role = "system";
            sm.content = std::move(sys_text);
            if (!count_tokens_only && log_store_ && log_store_->is_open()) {
                log_messages.push_back(canonical_log_msg_json(sm, {}, {}));
            }
            msgs.push_back(std::move(sm));
        }
    }

    // 2. Parse `messages` (including compaction block support!)
    const auto* mv = root.get("messages");
    if (!mv || mv->type != JsonVal::J_ARR || mv->arr.empty()) {
        return send_anth_err(400, "Bad Request", "invalid_request_error", "Missing messages array");
    }

    // Lightweight compaction compatibility: if any message contains {"type":"compaction","content":...},
    // drop all prior messages before that message!
    const size_t start_msg_idx = find_anthropic_compaction_start(*mv);

    auto decode_anth_image = [&](const JsonVal& blk, RgbImage& out_rgb, std::string& out_fname, std::string& ierr) -> bool {
        if (!count_tokens_only && !scheduler_.has_vision()) {
            ierr = "Vision weights (model.visual.*) are not present in this .ik4060 model";
            return false;
        }
        const JsonVal* src = blk.get("source");
        if (!src || src->type != JsonVal::J_OBJ) {
            ierr = "Anthropic image block missing source object";
            return false;
        }
        std::string stype;
        if (const auto* st = src->get("type"); st && st->type == JsonVal::J_STR) stype = st->str;
        if (stype != "base64") {
            ierr = "Anthropic image block currently supports source.type == \"base64\"";
            return false;
        }
        std::string media_type = "image/png";
        if (const auto* mt = src->get("media_type"); mt && mt->type == JsonVal::J_STR) media_type = mt->str;
        const auto* dv = src->get("data");
        if (!dv || dv->type != JsonVal::J_STR || dv->str.empty()) {
            ierr = "Anthropic image block missing base64 data";
            return false;
        }
        std::vector<uint8_t> raw_bytes;
        if (!VisionEncoder::decode_base64(dv->str, raw_bytes, &ierr)) return false;
        if (!VisionEncoder::decode_image_bytes(raw_bytes.data(), raw_bytes.size(), out_rgb, &ierr)) return false;
        if (!count_tokens_only && log_store_ && log_store_->is_open() && !raw_bytes.empty()) {
            out_fname = log_store_->save_image(raw_bytes.data(), raw_bytes.size(), media_type);
            if (!out_fname.empty()) log_image_files.push_back(out_fname);
        }
        return true;
    };

    for (size_t mi = start_msg_idx; mi < mv->arr.size(); ++mi) {
        const auto& item = mv->arr[mi];
        if (item.type != JsonVal::J_OBJ) continue;
        std::string role = "user";
        if (const auto* r = item.get("role"); r && r->type == JsonVal::J_STR) role = r->str;

        const auto* c = item.get("content");
        if (!c) continue;
        if (c->type == JsonVal::J_STR) {
            ChatMessage cm{};
            cm.role = role;
            cm.content = c->str;
            if (!count_tokens_only && log_store_ && log_store_->is_open()) {
                log_messages.push_back(canonical_log_msg_json(cm, {}, {}));
            }
            msgs.push_back(std::move(cm));
            continue;
        }
        if (c->type != JsonVal::J_ARR) continue;

        // Collect tool_result blocks separately (each becomes a role="tool" message) and normal blocks into role message.
        // Keep decoded images in separate vectors so decoded_imgs matches the exact emitted msgs/img_spans order!
        ChatMessage main_msg{};
        main_msg.role = role;
        std::vector<RgbImage> main_decoded_imgs;
        std::vector<std::string> main_img_files;
        std::vector<std::pair<int, int>> main_img_dims;
        std::vector<ChatMessage> tool_result_msgs;
        std::vector<RgbImage> tool_result_decoded_imgs;
        std::vector<std::string> tool_result_logs;

        for (const auto& blk : c->arr) {
            if (blk.type == JsonVal::J_STR) {
                main_msg.parts.push_back(ChatContentPart{"text", blk.str, 1});
                continue;
            }
            if (blk.type != JsonVal::J_OBJ) continue;
            if (blk.get("cache_control")) has_cache_control = true;

            std::string btype;
            if (const auto* tv = blk.get("type"); tv && tv->type == JsonVal::J_STR) btype = tv->str;

            if (btype == "text") {
                std::string tstr;
                if (const auto* tx = blk.get("text"); tx && tx->type == JsonVal::J_STR) tstr = tx->str;
                main_msg.parts.push_back(ChatContentPart{"text", std::move(tstr), 1});
            } else if (btype == "compaction") {
                if (const auto* cs = blk.get("content"); cs && cs->type == JsonVal::J_STR && !cs->str.empty()) {
                    main_msg.parts.push_back(ChatContentPart{"text", cs->str, 1});
                }
            } else if (btype == "thinking") {
                if (role == "assistant") {
                    if (const auto* th = blk.get("thinking"); th && th->type == JsonVal::J_STR) {
                        if (!main_msg.reasoning_content.empty()) main_msg.reasoning_content += "\n";
                        main_msg.reasoning_content += th->str;
                    }
                }
            } else if (btype == "redacted_thinking") {
                // Gracefully skip redacted thinking blocks
            } else if (btype == "image") {
                RgbImage rgb{};
                std::string fname, ierr;
                if (!decode_anth_image(blk, rgb, fname, ierr)) {
                    return send_anth_err(400, "Bad Request", "invalid_request_error", ierr);
                }
                int gh_m = 0, gw_m = 0;
                VisionEncoder::compute_image_grid(rgb.width, rgb.height, vcfg, scheduler_.max_image_tokens(), gh_m, gw_m);
                const int n_tok = gh_m * gw_m;
                main_img_files.push_back(fname);
                main_img_dims.emplace_back(rgb.width, rgb.height);
                main_decoded_imgs.push_back(std::move(rgb));
                main_msg.parts.push_back(ChatContentPart{"image", "", n_tok});
            } else if (btype == "tool_use") {
                ChatToolCall tc{};
                if (const auto* idv = blk.get("id"); idv && idv->type == JsonVal::J_STR) tc.id = idv->str;
                if (const auto* nv = blk.get("name"); nv && nv->type == JsonVal::J_STR) tc.name = nv->str;
                tc.arguments_json = canonicalize_args_object(blk.get("input"));
                if (!tc.name.empty()) main_msg.tool_calls.push_back(std::move(tc));
            } else if (btype == "tool_result") {
                ChatMessage tm{};
                tm.role = "tool";
                if (const auto* tid = blk.get("tool_use_id"); tid && tid->type == JsonVal::J_STR) tm.tool_call_id = tid->str;
                std::vector<std::string> tm_img_files;
                std::vector<std::pair<int, int>> tm_img_dims;
                if (const auto* rc = blk.get("content")) {
                    if (rc->type == JsonVal::J_STR) {
                        tm.content = rc->str;
                    } else if (rc->type == JsonVal::J_ARR) {
                        for (const auto& rblk : rc->arr) {
                            if (rblk.type == JsonVal::J_STR) {
                                tm.parts.push_back(ChatContentPart{"text", rblk.str, 1});
                            } else if (rblk.type == JsonVal::J_OBJ) {
                                std::string rtp;
                                if (const auto* rt = rblk.get("type"); rt && rt->type == JsonVal::J_STR) rtp = rt->str;
                                if (rtp == "text") {
                                    std::string rtx;
                                    if (const auto* t = rblk.get("text"); t && t->type == JsonVal::J_STR) rtx = t->str;
                                    tm.parts.push_back(ChatContentPart{"text", std::move(rtx), 1});
                                } else if (rtp == "image") {
                                    RgbImage rgb{};
                                    std::string fname, ierr;
                                    if (!decode_anth_image(rblk, rgb, fname, ierr)) {
                                        return send_anth_err(400, "Bad Request", "invalid_request_error", ierr);
                                    }
                                    int gh_m = 0, gw_m = 0;
                                    VisionEncoder::compute_image_grid(rgb.width, rgb.height, vcfg, scheduler_.max_image_tokens(), gh_m, gw_m);
                                    const int n_tok = gh_m * gw_m;
                                    tm_img_files.push_back(fname);
                                    tm_img_dims.emplace_back(rgb.width, rgb.height);
                                    tool_result_decoded_imgs.push_back(std::move(rgb));
                                    tm.parts.push_back(ChatContentPart{"image", "", n_tok});
                                }
                            }
                        }
                    }
                }
                if (!count_tokens_only && log_store_ && log_store_->is_open()) {
                    tool_result_logs.push_back(canonical_log_msg_json(tm, tm_img_files, tm_img_dims));
                }
                tool_result_msgs.push_back(std::move(tm));
            }
        }

        // Emit tool_result messages + their images first, then any accompanying text/image/tool_use message + its images
        for (size_t k = 0; k < tool_result_msgs.size(); ++k) {
            msgs.push_back(std::move(tool_result_msgs[k]));
            if (k < tool_result_logs.size()) log_messages.push_back(std::move(tool_result_logs[k]));
        }
        for (auto& img : tool_result_decoded_imgs) {
            decoded_imgs.push_back(std::move(img));
        }
        const bool has_main = !main_msg.parts.empty() || !main_msg.content.empty() ||
                              !main_msg.reasoning_content.empty() || !main_msg.tool_calls.empty();
        if (has_main) {
            if (!count_tokens_only && log_store_ && log_store_->is_open()) {
                log_messages.push_back(canonical_log_msg_json(main_msg, main_img_files, main_img_dims));
            }
            msgs.push_back(std::move(main_msg));
            for (auto& img : main_decoded_imgs) {
                decoded_imgs.push_back(std::move(img));
            }
        }
    }

    std::string err;
    std::vector<ChatImageSpan> img_spans;
    if (!tok_.tokenize_chat_messages(msgs, effort, req->prompt_ids, &img_spans, &err, tools_declare_json)) {
        return send_anth_err(400, "Bad Request", "invalid_request_error", err);
    }

    // POST /v1/messages/count_tokens returns exact token count immediately (zero GPU work!)
    if (count_tokens_only) {
        return send_http_json(s, 200, "OK",
                              "{\"input_tokens\":" + std::to_string(req->prompt_ids.size()) + "}", keep_alive);
    }

    const size_t max_ctx = scheduler_.max_context_tokens();
    const size_t max_prompt_allowed = (max_ctx > 16) ? (max_ctx - 16) : 0;
    if (req->prompt_ids.empty()) {
        return send_anth_err(400, "Bad Request", "invalid_request_error", "Prompt tokenized to 0 tokens");
    }
    // Exact Anthropic format so Claude Code auto-triggers /compact!
    if (req->prompt_ids.size() > max_prompt_allowed) {
        return send_anth_err(400, "Bad Request", "invalid_request_error",
                             format_anthropic_prompt_too_long(req->prompt_ids.size(), max_prompt_allowed));
    }

    req->cache_key_ids = req->prompt_ids;
    if (!decoded_imgs.empty()) {
        if (img_spans.size() != decoded_imgs.size()) {
            return send_anth_err(400, "Bad Request", "invalid_request_error", "Internal image placeholder span mismatch");
        }
        req->images.reserve(decoded_imgs.size());
        for (size_t img_idx = 0; img_idx < decoded_imgs.size(); ++img_idx) {
            const int start_pos = img_spans[img_idx].start_pos;
            const int n_tok = img_spans[img_idx].num_tokens;
            const uint64_t chash = decoded_imgs[img_idx].content_hash;
            InferenceRequest::PendingImage pi{};
            pi.start_pos = start_pos;
            pi.expected_tokens = n_tok;
            pi.rgb = std::move(decoded_imgs[img_idx]);
            req->images.push_back(std::move(pi));
            for (int k = 0; k < n_tok; ++k) {
                const uint64_t mix = chash ^ (static_cast<uint64_t>(k + 1) * 0x9E3779B97F4A7C15ULL);
                const int32_t syn_key = -static_cast<int32_t>((mix & 0x3FFFFFFFULL) + 1ULL);
                req->cache_key_ids[static_cast<size_t>(start_pos + k)] = syn_key;
            }
        }
    }

    if (!msgs.empty() && msgs[0].role == "system") {
        std::vector<ChatMessage> sys_only = {msgs[0], ChatMessage{"user", "", "", "", {}, {}, ""}};
        std::vector<int32_t> sys_ids;
        if (tok_.tokenize_chat_messages(sys_only, effort, sys_ids, nullptr, nullptr, tools_declare_json)) {
            size_t common = 0;
            while (common < sys_ids.size() && common < req->prompt_ids.size() &&
                   sys_ids[common] == req->prompt_ids[common]) {
                ++common;
            }
            req->system_prefix_aligned = static_cast<int>((common / kKvBlockTokens) * kKvBlockTokens);
        }
    }

    const int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
                                   std::chrono::system_clock::now().time_since_epoch()).count();
    const std::string msg_id_str = "msg_" + std::to_string(created_ts) + "_" + std::to_string(req->id);
    const std::string model_esc = json_escape(resp_model);
    const bool is_stream = req->stream;
    const bool use_chunked_sse = is_stream && keep_alive;

    auto compute_anth_usage = [has_cache_control](const RequestTimings& t, int& out_input, int& out_cache_create, int& out_cache_read) {
        out_cache_read = std::max(0, t.reused_tokens);
        const int eval_p = std::max(0, t.prompt_tokens - out_cache_read);
        if (has_cache_control && t.prompt_tokens >= kKvBlockTokens) {
            const int aligned = ((t.prompt_tokens - 1) / kKvBlockTokens) * kKvBlockTokens;
            out_cache_create = std::max(0, std::min(eval_p, aligned - out_cache_read));
            out_input = std::max(0, eval_p - out_cache_create);
        } else {
            out_cache_create = 0;
            out_input = eval_p;
        }
    };

    auto map_stop_reason = [](const std::string& r, bool has_tools, const std::string& stop_seq) -> std::string {
        if (has_tools && r == "stop") return "tool_use";
        if (r == "length") return "max_tokens";
        if (!stop_seq.empty() && r == "stop") return "stop_sequence";
        if (r == "stop") return "end_turn";
        return "end_turn";
    };

    auto format_stop_seq_json = [](const std::string& stop_r, const std::string& stop_seq) -> std::string {
        if (stop_r == "stop_sequence" && !stop_seq.empty()) {
            return "\"" + json_escape(stop_seq) + "\"";
        }
        return "null";
    };

    struct AnthSyncState {
        std::mutex mu;
        std::condition_variable cv;
        bool is_done = false;
        std::atomic<bool> disconnected{false};
        bool sent_msg_start = false;
        int cur_block_idx = -1;
        int cur_block_type = 0;  // 0=none, 1=thinking, 2=text
        std::string final_reason = "end_turn";
        std::string final_error;
        RequestTimings final_timings{};
        ModelOutputParser parser;

        AnthSyncState(uint64_t rid) : parser(rid, "toolu_") {}
    };
    auto sync = std::make_shared<AnthSyncState>(req->id);

    if (is_stream) {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 200 OK\r\n"
            << "Content-Type: text/event-stream; charset=utf-8\r\n"
            << "Cache-Control: no-cache\r\n"
            << "Access-Control-Allow-Origin: *\r\n";
        if (use_chunked_sse) {
            hdr << "Transfer-Encoding: chunked\r\n"
                << "Connection: keep-alive\r\n"
                << "Keep-Alive: timeout=30\r\n\r\n";
        } else {
            hdr << "Connection: close\r\n\r\n";
        }
        std::string hstr = hdr.str();
        if (!send_all(s, hstr.data(), hstr.size())) return false;

        auto send_ev = [sync, s, use_chunked_sse](const std::string& ev_name, const std::string& data_json) {
            if (sync->disconnected.load()) return;
            std::string frame = "event: " + ev_name + "\ndata: " + data_json + "\n\n";
            if (!send_sse_chunk(s, use_chunked_sse, frame)) sync->disconnected.store(true);
        };

        auto ensure_msg_start = [sync, send_ev, msg_id_str, model_esc, compute_anth_usage](const RequestTimings& t) {
            if (sync->sent_msg_start) return;
            sync->sent_msg_start = true;
            int in_tok = 0, cc_tok = 0, cr_tok = 0;
            compute_anth_usage(t, in_tok, cc_tok, cr_tok);
            std::ostringstream oss;
            oss << "{\"type\":\"message_start\",\"message\":{\"id\":\"" << msg_id_str
                << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" << model_esc
                << "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,"
                << "\"usage\":{\"input_tokens\":" << in_tok
                << ",\"cache_creation_input_tokens\":" << cc_tok
                << ",\"cache_read_input_tokens\":" << cr_tok
                << ",\"output_tokens\":0}}}";
            send_ev("message_start", oss.str());
        };

        auto close_open_block = [sync, send_ev]() {
            if (sync->cur_block_type == 0) return;
            if (sync->cur_block_type == 1) {
                send_ev("content_block_delta",
                        "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(sync->cur_block_idx) +
                            ",\"delta\":{\"type\":\"signature_delta\",\"signature\":\"ink4060\"}}");
            }
            send_ev("content_block_stop",
                    "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(sync->cur_block_idx) + "}");
            sync->cur_block_type = 0;
        };

        sync->parser.on_thinking = [sync, send_ev, close_open_block](const std::string& th) {
            if (sync->cur_block_type != 1) {
                close_open_block();
                ++sync->cur_block_idx;
                sync->cur_block_type = 1;
                send_ev("content_block_start",
                        "{\"type\":\"content_block_start\",\"index\":" + std::to_string(sync->cur_block_idx) +
                            ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}");
            }
            send_ev("content_block_delta",
                    "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(sync->cur_block_idx) +
                        ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" + json_escape(th) + "\"}}");
        };

        sync->parser.on_text = [sync, send_ev, close_open_block](const std::string& tx) {
            if (sync->cur_block_type != 2) {
                close_open_block();
                ++sync->cur_block_idx;
                sync->cur_block_type = 2;
                send_ev("content_block_start",
                        "{\"type\":\"content_block_start\",\"index\":" + std::to_string(sync->cur_block_idx) +
                            ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
            }
            send_ev("content_block_delta",
                    "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(sync->cur_block_idx) +
                        ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" + json_escape(tx) + "\"}}");
        };

        sync->parser.on_tool_call = [sync, send_ev, close_open_block](const ParsedToolCall& tc) {
            close_open_block();
            ++sync->cur_block_idx;
            const int idx = sync->cur_block_idx;
            send_ev("content_block_start",
                    "{\"type\":\"content_block_start\",\"index\":" + std::to_string(idx) +
                        ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" + json_escape(tc.id) +
                        "\",\"name\":\"" + json_escape(tc.name) + "\",\"input\":{}}}");
            send_ev("content_block_delta",
                    "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(idx) +
                        ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"" +
                        json_escape(tc.arguments_json) + "\"}}");
            send_ev("content_block_stop",
                    "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(idx) + "}");
        };

        req->on_event = [sync, s, use_chunked_sse, ensure_msg_start, close_open_block, send_ev,
                         map_stop_reason, format_stop_seq_json](
                            const std::string& delta, bool finished,
                            const std::string& finish_reason,
                            const RequestTimings& timings,
                            const std::string& error) -> bool {
            if (!sync->disconnected.load()) {
                if (!delta.empty()) {
                    ensure_msg_start(timings);
                    sync->parser.feed(delta);
                } else if (finished && error.empty()) {
                    ensure_msg_start(timings);
                }
            }
            if (finished) {
                if (!sync->disconnected.load()) {
                    if (!error.empty() && error != "client_disconnected") {
                        send_ev("error", "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"" +
                                             json_escape(error) + "\"}}");
                        if (!send_sse_end(s, use_chunked_sse)) sync->disconnected.store(true);
                        sync->final_reason = "error";
                    } else {
                        sync->parser.finish();
                        close_open_block();
                        const std::string stop_r = map_stop_reason(
                            finish_reason, !sync->parser.tool_calls().empty(), timings.matched_stop_sequence);
                        const std::string stop_seq_json = format_stop_seq_json(stop_r, timings.matched_stop_sequence);
                        send_ev("message_delta",
                                "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" + stop_r +
                                    "\",\"stop_sequence\":" + stop_seq_json + "},\"usage\":{\"output_tokens\":" +
                                    std::to_string(timings.completion_tokens) + "}}");
                        send_ev("message_stop", "{\"type\":\"message_stop\"}");
                        if (!send_sse_end(s, use_chunked_sse)) sync->disconnected.store(true);
                        sync->final_reason = stop_r;
                    }
                }
                std::lock_guard<std::mutex> lk(sync->mu);
                sync->final_error = error;
                sync->final_timings = timings;
                sync->is_done = true;
                sync->cv.notify_one();
            }
            return !sync->disconnected.load();
        };
    } else {
        req->on_event = [sync, map_stop_reason](
                            const std::string& delta, bool finished,
                            const std::string& finish_reason,
                            const RequestTimings& timings,
                            const std::string& error) -> bool {
            if (!delta.empty()) sync->parser.feed(delta);
            if (finished) {
                sync->parser.finish();
                std::lock_guard<std::mutex> lk(sync->mu);
                sync->final_reason = map_stop_reason(
                    finish_reason, !sync->parser.tool_calls().empty(), timings.matched_stop_sequence);
                sync->final_error = error;
                sync->final_timings = timings;
                sync->is_done = true;
                sync->cv.notify_one();
            }
            return true;
        };
    }

    scheduler_.enqueue(req);

    {
        std::unique_lock<std::mutex> lk(sync->mu);
        while (!sync->is_done) {
            if (sync->cv.wait_for(lk, std::chrono::milliseconds(50), [&]() { return sync->is_done; })) {
                break;
            }
            if (is_client_socket_disconnected(s)) {
                sync->disconnected.store(true);
                req->cancelled.store(true);
            }
        }
    }

    int final_http_status = 200;
    bool conn_ok = !sync->disconnected.load();
    const auto& ft = sync->final_timings;
    const int eval_prompt = std::max(0, ft.prompt_tokens - ft.reused_tokens);
    const double p_tps = (ft.prompt_ms > 0.0) ? (eval_prompt * 1000.0 / ft.prompt_ms) : 0.0;
    const double d_tps = (ft.predicted_ms > 0.0 && ft.completion_tokens > 1)
                             ? ((ft.completion_tokens - 1) * 1000.0 / ft.predicted_ms)
                             : 0.0;

    if (!is_stream && !sync->disconnected.load()) {
        if (!sync->final_error.empty()) {
            final_http_status = 500;
            conn_ok = send_anth_err(500, "Internal Server Error", "api_error", sync->final_error);
        } else {
            int in_tok = 0, cc_tok = 0, cr_tok = 0;
            compute_anth_usage(ft, in_tok, cc_tok, cr_tok);
            const std::string& th = sync->parser.full_thinking();
            const std::string& tx = sync->parser.full_text();
            const auto& tcs = sync->parser.tool_calls();

            std::ostringstream oss;
            oss << "{\"id\":\"" << msg_id_str << "\",\"type\":\"message\",\"role\":\"assistant\","
                << "\"model\":\"" << model_esc << "\",\"content\":[";
            bool first_blk = true;
            if (!th.empty()) {
                oss << "{\"type\":\"thinking\",\"thinking\":\"" << json_escape(th) << "\",\"signature\":\"ink4060\"}";
                first_blk = false;
            }
            if (!tx.empty() || (th.empty() && tcs.empty())) {
                if (!first_blk) oss << ",";
                oss << "{\"type\":\"text\",\"text\":\"" << json_escape(tx) << "\"}";
                first_blk = false;
            }
            for (const auto& tc : tcs) {
                if (!first_blk) oss << ",";
                oss << "{\"type\":\"tool_use\",\"id\":\"" << json_escape(tc.id)
                    << "\",\"name\":\"" << json_escape(tc.name)
                    << "\",\"input\":" << (tc.arguments_json.empty() ? "{}" : tc.arguments_json) << "}";
                first_blk = false;
            }
            const std::string stop_seq_json = format_stop_seq_json(sync->final_reason, ft.matched_stop_sequence);
            oss << "],\"stop_reason\":\"" << json_escape(sync->final_reason)
                << "\",\"stop_sequence\":" << stop_seq_json << ","
                << "\"usage\":{\"input_tokens\":" << in_tok
                << ",\"cache_creation_input_tokens\":" << cc_tok
                << ",\"cache_read_input_tokens\":" << cr_tok
                << ",\"output_tokens\":" << ft.completion_tokens << "}}";
            conn_ok = send_http_json(s, 200, "OK", oss.str(), keep_alive);
        }
    }

    if (log_store_ && log_store_->is_open()) {
        LoggedRequestInput lin{};
        lin.id = msg_id_str;
        lin.protocol = "anthropic";
        lin.endpoint = "/v1/messages";
        lin.model = resp_model;
        lin.stream = is_stream;
        lin.http_status = sync->final_error.empty() ? final_http_status : (final_http_status == 200 ? 499 : final_http_status);
        lin.finish_reason = sync->final_reason;
        lin.error = sync->final_error;
        lin.canonical_messages_json = std::move(log_messages);
        lin.tools_json = tools_declare_json;
        lin.response_thinking = sync->parser.full_thinking();
        lin.response_content = sync->parser.full_text();
        for (const auto& tc : sync->parser.tool_calls()) {
            lin.response_tool_calls.push_back(LoggedToolCall{tc.id, tc.name, tc.arguments_json});
        }
        lin.image_files = std::move(log_image_files);
        lin.prompt_tokens = ft.prompt_tokens;
        lin.cached_tokens = ft.reused_tokens;
        lin.completion_tokens = ft.completion_tokens;
        lin.prompt_ms = ft.prompt_ms;
        lin.predicted_ms = ft.predicted_ms;
        lin.prefill_tps = p_tps;
        lin.decode_tps = d_tps;
        lin.draft_proposed = ft.draft_proposed;
        lin.draft_accepted = ft.draft_accepted;
        log_store_->log_request(lin);
    }
    return conn_ok && (!is_stream || use_chunked_sse);
}

}  // namespace ink4060
