#include "server/http_server.hpp"
#include "server/stream_socket.hpp"
#include "engine/graph_budget.hpp"
#include "engine/launch_counters.hpp"
#include "engine/spec_scratch.hpp"
#include "server/web_ui.hpp"

#include <cuda_runtime.h>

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
#include <dxgi1_4.h>
using SockType = SOCKET;
constexpr SockType kInvalidSock = INVALID_SOCKET;
static void close_sock(SockType s) {
    if (s != INVALID_SOCKET) closesocket(s);
}
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
using SockType = int;
constexpr SockType kInvalidSock = -1;
static void close_sock(SockType s) {
    if (s >= 0) ::close(s);
}
#endif

namespace ink4060 {

namespace {

namespace fs = std::filesystem;

// =============================================================================
// Socket & HTTP Framing Helpers (HTTP/1.1 Keep-Alive + Chunked SSE)
// =============================================================================
// Blocking write on a client socket (bounded by its send timeout, see server/stream_socket.hpp).
bool send_all(SockType s, const char* data, size_t len) {
    return send_all_status(static_cast<intptr_t>(s), data, len) == SendStatus::Ok;
}

// Bytes of one SSE payload on the wire (a chunk of the chunked transfer encoding, or the payload itself).
std::string sse_frame(bool chunked, const std::string& payload) {
    if (payload.empty() || !chunked) return payload;
    // One frame per chunk (size line + payload + CRLF).
    char hdr[32];
    int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve(static_cast<size_t>(hlen) + payload.size() + 2);
    frame.append(hdr, static_cast<size_t>(hlen));
    frame.append(payload);
    frame.append("\r\n", 2);
    return frame;
}

// Last bytes of a chunked response stream.
std::string sse_end_frame(bool chunked) {
    return chunked ? std::string("0\r\n\r\n", 5) : std::string();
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
    return out;
}

void query_gpu_vram_mib(double& used_mib, double& total_mib) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        constexpr double MiB = 1024.0 * 1024.0;
        total_mib = total_b / MiB;
        used_mib = (total_b - free_b) / MiB;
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

#if defined(_WIN32)
// Adapter-wide memory from NVML (the value that nvidia-smi shows). false when NVML is not there.
bool query_nvml_memory(double& total_mib, double& used_mib, double& free_mib) {
    struct NvmlMemory { unsigned long long total, free, used; };
    using fn_init_t = int (*)();
    using fn_get_handle_t = int (*)(unsigned int, void**);
    using fn_get_mem_t = int (*)(void*, NvmlMemory*);
    struct Lib { void* dev = nullptr; fn_get_mem_t get_mem = nullptr; };
    static const Lib lib = []() {
        Lib l{};
        HMODULE h = LoadLibraryA("nvml.dll");
        if (!h) h = LoadLibraryA("C:\\Windows\\System32\\nvml.dll");
        if (!h) return l;
        auto init_fn = reinterpret_cast<fn_init_t>(GetProcAddress(h, "nvmlInit_v2"));
        if (!init_fn) init_fn = reinterpret_cast<fn_init_t>(GetProcAddress(h, "nvmlInit"));
        auto h_fn = reinterpret_cast<fn_get_handle_t>(GetProcAddress(h, "nvmlDeviceGetHandleByIndex_v2"));
        if (!h_fn) h_fn = reinterpret_cast<fn_get_handle_t>(GetProcAddress(h, "nvmlDeviceGetHandleByIndex"));
        if (init_fn && h_fn && init_fn() == 0 && h_fn(0, &l.dev) == 0) {
            l.get_mem = reinterpret_cast<fn_get_mem_t>(GetProcAddress(h, "nvmlDeviceGetMemoryInfo"));
        }
        return l;
    }();
    NvmlMemory m{};
    if (!lib.dev || !lib.get_mem || lib.get_mem(lib.dev, &m) != 0) return false;
    constexpr double MiB = 1024.0 * 1024.0;
    total_mib = m.total / MiB;
    used_mib = m.used / MiB;
    free_mib = m.free / MiB;
    return true;
}

// Memory of this process on the NVIDIA adapter from DXGI: local = dedicated (VRAM), non-local = shared.
bool query_dxgi_process_memory(GpuMemoryView& v) {
    static std::mutex mu;
    static IDXGIAdapter3* adapter = nullptr;
    static bool tried = false;
    std::lock_guard<std::mutex> lk(mu);
    if (!tried) {
        tried = true;
        IDXGIFactory1* f = nullptr;
        if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&f))) && f) {
            IDXGIAdapter1* a = nullptr;
            for (UINT i = 0; !adapter && f->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i) {
                DXGI_ADAPTER_DESC1 d{};
                if (SUCCEEDED(a->GetDesc1(&d)) && d.VendorId == 0x10DE) {
                    a->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter));
                }
                a->Release();
            }
            f->Release();
        }
    }
    if (!adapter) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO loc{}, non{};
    if (FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &loc)) ||
        FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &non))) {
        return false;
    }
    constexpr double MiB = 1024.0 * 1024.0;
    v.process_dedicated_mib = loc.CurrentUsage / MiB;
    v.process_dedicated_budget_mib = loc.Budget / MiB;
    v.process_shared_mib = non.CurrentUsage / MiB;
    v.process_shared_budget_mib = non.Budget / MiB;
    return true;
}
#endif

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

// /metrics lines of the graph byte budget, the bounded depth rule and the prompt-lookup drafts.
static std::string spec_cache_metrics(const DSparkStats& st) {
    const DecodeCudaGraph::BudgetInfo b = DecodeCudaGraph::budget_info();
    const DSparkSpecCounters c = dspark_spec_counters();
    return graph_cache_metrics(b.limit_bytes, b.used_bytes, b.peak_bytes, b.graphs, b.evictions, b.alive_graphs, b.alive_nodes) +
           spec_rule_metrics(c.mode_switches, c.round_shapes, st.lookup_rounds, st.lookup_drafted, st.lookup_accepted);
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

GpuMemoryView query_gpu_memory_view() {
    GpuMemoryView v{};
#if defined(_WIN32)
    v.has_physical = query_nvml_memory(v.physical_total_mib, v.physical_used_mib, v.physical_free_mib);
    v.has_process = query_dxgi_process_memory(v);
#endif
    return v;
}

// JSON object of the start-time sizing report and of the memory view of this moment (/api/status).
static std::string vram_config_json(const VramConfigReport& r) {
    std::ostringstream o;
    o << "{\"physical_free_at_sizing_mib\":" << r.physical_free_at_sizing_mib
      << ",\"physical_total_mib\":" << r.physical_total_mib
      << ",\"budget_free_at_sizing_mib\":" << r.budget_free_at_sizing_mib
      << ",\"reserved_mib\":" << r.reserved_mib
      << ",\"headroom_flag_mib\":" << r.headroom_flag_mib
      << ",\"headroom_mib\":" << r.headroom_mib
      << ",\"moe_pf_batch\":" << (r.moe_pf_batch ? "true" : "false")
      << ",\"moe_pf_batch_scratch_mib\":" << r.moe_pf_batch_scratch_mib
      << ",\"pool_tokens\":" << r.pool_tokens
      << ",\"pool_kv_mib\":" << r.pool_kv_mib
      << ",\"scratch_mib\":" << r.scratch_mib << "}";
    return o.str();
}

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
    int dspark_window_seqs) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        free_b = 2048ULL * 1024ULL * 1024ULL;
        total_b = 16384ULL * 1024ULL * 1024ULL;
    }
    return compute_auto_context_budget_for(free_b, total_b, ModelRunner::moe_prefill_batch_env(), cfg, enable_dspark,
                                           resident_local_slots, max_prefill_chunk, explicit_max_total_tokens,
                                           explicit_kv_mib, wddm_headroom_mib, use_k4v4, host_kv_mib, global_k3v3,
                                           dspark_kv_window, dspark_window_seqs, ModelRunner::spec_depth_env(),
                                           graph_cache_charged(std::getenv("INK4060_GRAPH_CACHE_CHARGE"))
                                               ? ModelRunner::graph_cache_limit_bytes(max_prefill_chunk, enable_dspark) : 0,
                                           ModelRunner::spec_small_env());
}

AutoContextBudget compute_auto_context_budget_for(
    size_t free_b,
    size_t total_b,
    bool moe_pf_batch,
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
    int spec_drafts,
    size_t graph_cache_bytes,
    int spec_small) {
    AutoContextBudget res{};
    res.free_vram_before_pool_bytes = free_b;
    res.total_vram_bytes = total_b;

    const KvLayout layout = KvLayout::from_config(cfg, use_k4v4, global_k3v3);
    const size_t per_local_slot = layout.local_ring_full_bytes() + 2ULL * layout.conv_state_bytes;
    const size_t local_slots_bytes = static_cast<size_t>(std::max(1, resident_local_slots)) * per_local_slot;

    // Draft counts that size the buffers: the depth in force, raised by INK4060_SPEC_SMALL (not with a prefill chunk
    // below kSpecMinChunk, which keeps the default buffers).
    const int small_mode = max_prefill_chunk >= kSpecMinChunk ? spec_small : 0;
    const int runner_drafts = std::max(spec_depth_for_chunk(spec_drafts, max_prefill_chunk), spec_small_runner_drafts(small_mode));
    const int markov_drafts = std::max(spec_depth_for_chunk(spec_drafts, max_prefill_chunk), spec_small_markov_drafts(small_mode));
    // INK4060_MOE_PF_BATCH=1: the pair prefill scratch of the runner comes out of the KV pool.
    const size_t moe_pf_batch_extra =
        moe_pf_batch ? ModelRunner::moe_prefill_batch_extra_bytes(cfg, max_prefill_chunk, enable_dspark, runner_drafts) : 0ULL;
    // INK4060_SPEC_DEPTH: the row buffers of the runner and the Markov head buffers of the drafter for more than
    // 3 drafts for each stream come out of the KV pool (exact, engine/spec_scratch.hpp).
    // INK4060_SPEC_SMALL: the runner holds the rows of spec_small_runner_drafts for each stream and the Markov head
    // the rows of spec_small_markov_drafts (0.2 MiB with "1"; 3.8 MiB with "16" at chunk 1024).
    const size_t spec_extra = spec_depth_extra_bytes2(cfg, max_prefill_chunk, enable_dspark, runner_drafts, markov_drafts);
    const size_t runner_scratch_est =
        16ULL * 1024ULL * 1024ULL +
        static_cast<size_t>(std::max(1, max_prefill_chunk)) * 124ULL * 1024ULL +
        (enable_dspark ? (18ULL * 1024ULL * 1024ULL + static_cast<size_t>(std::max(1, max_prefill_chunk)) * 18ULL * 1024ULL) : 0ULL) +
        moe_pf_batch_extra + spec_extra;

    // Note: drafter->init() releases ~18.6 MiB of init-only drafter weights right after folding Markov LM head,
    // and DSpark scratch uses a disjoint ingest/draft union (~15 MiB total), so net permanent DSpark fixed overhead
    // above pre-init free_b is ~50 MiB + 8 MiB per resident local slot + 4 KiB per prefill chunk token.
    const size_t dspark_fixed_est =
        enable_dspark ? (50ULL * 1024ULL * 1024ULL +
                         static_cast<size_t>(std::max(1, resident_local_slots)) * 8ULL * 1024ULL * 1024ULL +
                         static_cast<size_t>(std::max(1, max_prefill_chunk)) * 4ULL * 1024ULL) : 0ULL;
    const size_t eff_headroom_mib = (wddm_headroom_mib == 512) ? 215ULL : wddm_headroom_mib;
    const size_t wddm_headroom = eff_headroom_mib * 1024ULL * 1024ULL;

    // The decode CUDA graphs hold device memory that no other item of the reserve counts. `graph_cache_bytes` is
    // their byte budget (engine/graph_budget.hpp) only with INK4060_GRAPH_CACHE_CHARGE=1, and it then comes out of
    // the KV pool; else it is 0 and the graphs use the headroom.
    res.reserved_headroom_bytes = local_slots_bytes + runner_scratch_est + dspark_fixed_est + wddm_headroom + graph_cache_bytes;
    res.graph_cache_bytes = graph_cache_bytes;
    res.headroom_mib_in_force = eff_headroom_mib;
    res.moe_pf_batch_extra_bytes = moe_pf_batch_extra;
    res.spec_depth_extra_bytes = spec_extra;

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
      << ",\"rr_prefill_no_decoder\":" << p.rr_prefill_no_decoder
      << ",\"jobs_no_fused\":" << p.jobs_no_fused
      << ",\"fused_evict_calls\":" << p.fused_evict_calls
      << ",\"fused_evict_blocks\":" << p.fused_evict_blocks
      << ",\"multi_decode_tokens_fused\":" << p.multi_decode_tokens_fused
      << ",\"multi_decode_tokens_single\":" << p.multi_decode_tokens_single
      << ",\"single_decode_steps_multi\":" << p.single_decode_steps_multi
      << ",\"victim_pauses\":" << p.victim_pauses
      << ",\"headroom_evict_calls\":" << p.headroom_evict_calls
      << ",\"headroom_evict_blocks\":" << p.headroom_evict_blocks
      << ",\"prefill_pair_steps\":" << p.prefill_pair_steps
      << ",\"prefill_pair_fallbacks\":" << p.prefill_pair_fallbacks
      << ",\"prefill_self_pair_steps\":" << p.prefill_self_pair_steps
      << ",\"async_restores\":" << p.async_restores
      << ",\"restore_sync_fallbacks\":" << p.restore_sync_fallbacks
      << ",\"restore_preempts\":" << p.restore_preempts
      << ",\"gate_holds\":" << p.gate_holds
      << ",\"short_first_steps\":" << p.short_first_steps
      << ",\"pf_burst_steps\":" << p.pf_burst_steps
      << ",\"pf_width_holds\":" << p.pf_width_holds
      << ",\"queue_gate_holds\":" << p.queue_gate_holds
      << ",\"policy\":\"" << sched_policy_text(p.policy) << "\""
      << ",\"admit_ms_sum\":" << p.admit_ms
      << ",\"finish_ms_sum\":" << p.finish_ms
      << ",\"finishes\":" << p.finishes
      << ",\"graph_captures\":" << p.graph_captures
      << ",\"graph_capture_ms_sum\":" << p.graph_capture_ms
      << ",\"host\":" << host_times_json(p.host, p.runner_host, p.cache_host, p.has_dspark_turn ? &p.dspark_turn : nullptr) << "}";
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
      max_active_requests_(std::max(0, scfg.max_active_requests)),
      restore_runner_(pcache, [this]() {
          {
              std::lock_guard<std::mutex> lk(mu_);
              restore_wake_ = true;
          }
          cv_.notify_all();
      }) {
    const size_t pool_cap = pool_.stats().max_tokens_capacity();
    max_context_tokens_ = (scfg_.max_total_context_tokens > 0)
                              ? std::min<size_t>(static_cast<size_t>(scfg_.max_total_context_tokens), pool_cap)
                              : pool_cap;
    max_pool_blocks_ = max_context_tokens_ / kKvBlockTokens;
    runner_.set_prefix_cache(&pcache_);
    // The SSD writer thread of the cache wakes the scheduler loop as the restore I/O thread does.
    pcache_.set_persist_notify([this]() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            restore_wake_ = true;
        }
        cv_.notify_all();
    });
    if (const char* e = std::getenv("INK4060_SCHED_LEGACY"); e && std::string(e) == "1") {
        sched_legacy_ = true;
        std::printf("[SCHED] INK4060_SCHED_LEGACY=1: legacy fused-path rules\n");
    }
    if (const char* e = std::getenv("INK4060_FUSE_EVICT"); e && std::string(e) == "0") {
        fuse_evict_ = false;
        std::printf("[SCHED] INK4060_FUSE_EVICT=0: fused rounds do not free prefix-cache blocks\n");
    }
    moe_pf_batch_ = ModelRunner::moe_prefill_batch_env() && runner_.moe_prefill_batch_ready();
    {
        GpuWarmup::Options wo{};
        wo.enabled = GpuWarmup::env_enabled();
        std::string werr;
        if (!wo.enabled) {
            std::printf("[SCHED] INK4060_ADMIT_WARMUP=0: no GPU clock warm-up at admission\n");
        } else if (!admit_warmup_.start(wo, &werr)) {
            std::printf("[SCHED] GPU clock warm-up at admission is off: %s\n", werr.c_str());
        }
    }
    if (const char* e = std::getenv("INK4060_RESTORE_ASYNC"); e && std::string(e) == "0") {
        restore_async_ = false;
        std::printf("[SCHED] INK4060_RESTORE_ASYNC=0: cache hits with SSD data use the synchronous acquire\n");
    }
    // The two draft rules as they are in force for this runner (the row class guard, engine/row_class.hpp).
    std::printf("%s\n", draft_rules_start_line(drafter_ ? drafter_->spec_small_for(runner_) : 0,
                                               drafter_ ? drafter_->conf_rule_for(runner_) : 0,
                                               row_class_split(runner_.row_class_inputs())).c_str());
    if (turn_fast_env() != kTurnFastDefault) {
        std::printf("[SCHED] INK4060_TURN_FAST mask in force: %d (default %d; 0 = the turn-start host paths of before)\n",
                    turn_fast_env(), kTurnFastDefault);
    }
    if (const char* e = std::getenv("INK4060_ROUND_PROFILE"); e && std::string(e) == "1" && drafter_) {
        rprof_ = std::make_unique<RoundProfiler>();
        runner_.set_round_profiler(rprof_.get());
        drafter_->set_round_profiler(rprof_.get());
        std::printf("[SCHED] INK4060_ROUND_PROFILE=1: per-round profile (adds one event sync per round)\n");
    }
    trace_t0_ = std::chrono::steady_clock::now();
    if (const char* e = std::getenv("INK4060_SCHED_TRACE"); e && *e) {
        sched_trace_ = std::fopen(e, "w");
        if (sched_trace_) {
            std::fprintf(sched_trace_, "t_ms kind ways gpu_ms post_ms prefill_ms single_ms finish_ms admit_ms iter_ms emitted active prefilling captures ctx_tokens pump_ms prefill_steps single_steps finishes gate_held\n");
            std::printf("[SCHED] per-iteration trace -> %s\n", e);
        }
    }
    {
        const char* ref = std::getenv("INK4060_REFERENCE_KERNELS");
        policy_ = sched_policy_parse(std::getenv("INK4060_SCHED_DECODE_ROUNDS"), std::getenv("INK4060_SCHED_DECODE_PCT"),
                                     std::getenv("INK4060_SCHED_SHORT_FIRST"), std::getenv("INK4060_SCHED_PF_BURST"), ref,
                                     std::getenv("INK4060_SCHED_PF_WIDTH"), std::getenv("INK4060_SCHED_QUEUE_ROUNDS"),
                                     moe_pf_batch_ ? std::getenv("INK4060_PF_SELF") : nullptr);
        if (const char* e = std::getenv("INK4060_SCHED_CTL"); e && *e && !sched_reference_forced(ref)) {
            sched_ctl_path_ = e;
        }
        sched_.policy = policy_;
        if (policy_.any() || policy_.pf_self > 0 || !sched_ctl_path_.empty()) {
            std::printf("[SCHED] interleave policy: %s%s%s\n", sched_policy_text(policy_).c_str(),
                        sched_ctl_path_.empty() ? "" : " | INK4060_SCHED_CTL=", sched_ctl_path_.c_str());
        }
    }
}

ContinuousScheduler::~ContinuousScheduler() {
    stop();
    pcache_.set_persist_notify(nullptr);  // the writer thread of the cache must not call into this object again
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
    admit_warmup_.stop();
    // INK4060_TURN_FAST bit 8: the drafter checkpoint file of the last turn is complete before the caller flushes
    // the SSD store and reports the end of the shutdown.
    if (drafter_) drafter_->drain_ssd_writes();
}

void ContinuousScheduler::set_max_active_requests(int n) {
    max_active_requests_.store(std::max(0, n));
    cv_.notify_all();
}

uint64_t ContinuousScheduler::enqueue(std::shared_ptr<InferenceRequest> req) {
    if (req->id == 0) req->id = next_req_id_.fetch_add(1);
    const uint64_t id = req->id;
    req->t_enqueue = std::chrono::steady_clock::now();
    trace_event(id, "enq", static_cast<long long>(req->prompt_ids.size()), req->max_tokens, 0.0);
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
        snap.gpu_load_samples = gpu_load_samples_;
        snap.gpu_load_clock_sm_mhz = gpu_load_clock_sm_mhz_;
        snap.gpu_load_clock_mem_mhz = gpu_load_clock_mem_mhz_;
        snap.gpu_load_power_w = gpu_load_power_w_;
    }
    snap.sched.graph_captures = DecodeCudaGraph::total_captures();
    snap.sched.graph_capture_ms = DecodeCudaGraph::total_capture_ms();
    snap.sched.runner_host = ModelRunner::host_times();
    snap.sched.cache_host = pcache_.host_stats();
    if (drafter_) {
        snap.sched.dspark_turn = drafter_->turn_stats();
        snap.sched.has_dspark_turn = true;
    }
    snap.kv_stats = pool_.stats();
    snap.prefix_stats = pcache_.stats();
    query_gpu_vram_mib(snap.vram_used_mib, snap.vram_total_mib);
    snap.gpu_mem = query_gpu_memory_view();
    snap.admit_warmup_enabled = admit_warmup_.enabled();
    snap.admit_warmup_starts = admit_warmup_.starts();
    snap.admit_warmup_kernels = admit_warmup_.kernels();
    query_gpu_telemetry(snap);
    return snap;
}

void ContinuousScheduler::sample_gpu_under_load() {
    ServerMetricsSnapshot t{};
    query_gpu_telemetry(t);
    if (!gpu_load_reading_ok(t.gpu_clock_sm_mhz) || t.gpu_clock_mem_mhz <= 0) return;   // no reading of the work state
    std::lock_guard<std::mutex> mlk(metrics_mu_);
    ++gpu_load_samples_;
    gpu_load_clock_sm_mhz_ = t.gpu_clock_sm_mhz;
    gpu_load_clock_mem_mhz_ = t.gpu_clock_mem_mhz;
    gpu_load_power_w_ = t.gpu_power_w;
}

void ContinuousScheduler::trace_event(uint64_t id, const char* ev, long long a, long long b, double ms) const {
    if (!sched_trace_) return;
    std::fprintf(sched_trace_, "J %.3f %llu %s %lld %lld %.3f\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - trace_t0_).count(),
                 static_cast<unsigned long long>(id), ev, a, b, ms);
}

// INK4060_SCHED_CTL (measurement aid): the policy line of the file, read again while no request is active.
void ContinuousScheduler::reload_sched_ctl() {
    if (sched_ctl_path_.empty()) return;
    std::ifstream in(sched_ctl_path_);
    if (!in) return;
    std::string line;
    std::getline(in, line);
    if (line == sched_ctl_seen_) return;
    sched_ctl_seen_ = line;
    policy_ = sched_policy_from_text(line, nullptr);
    gate_ = SchedGateState{};
    std::printf("[SCHED] INK4060_SCHED_CTL: %s\n", sched_policy_text(policy_).c_str());
    std::fflush(stdout);
    trace_event(0, "ctl", policy_.decode_rounds * 1000LL + policy_.decode_pct,
                policy_.short_first * 100LL + policy_.pf_burst, 0.0);
    std::lock_guard<std::mutex> mlk(metrics_mu_);
    sched_.policy = policy_;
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

void ContinuousScheduler::try_admit(std::vector<std::unique_ptr<ActiveJob>>& active,
                                    std::deque<std::unique_ptr<ActiveJob>>& paused) {
    // One admission pass admits all requests that can start now, as one call did when the cache acquire blocked
    // this thread. A pass with a cache restore in progress continues in the next calls. The jobs of a pass start
    // together at its end (as before); the streams that are active already keep their rounds in the meantime.
    if (!admit_pass(active, paused)) return;
    for (auto& j : admit_batch_) {
        trace_event(j->req->id, "act", static_cast<long long>(active.size() + 1), j->prefill_cursor, 0.0);
        active.push_back(std::move(j));
    }
    admit_batch_.clear();
}

bool ContinuousScheduler::admit_pass(std::vector<std::unique_ptr<ActiveJob>>& active,
                                     std::deque<std::unique_ptr<ActiveJob>>& paused) {
    // Jobs that hold pool blocks: the active jobs and the jobs admitted in this pass.
    auto num_admitted = [&]() { return active.size() + admit_batch_.size(); };
    auto active_reserved_blocks = [&]() -> size_t {
        size_t sum = 0;
        for (const auto& j : active) sum += reserved_blocks_for_job(*j);
        for (const auto& j : admit_batch_) sum += reserved_blocks_for_job(*j);
        return sum;
    };

    // 0. A cache restore in progress: move the data that is ready into VRAM. Until it has ended no other request
    //    is admitted (as before, when the acquire blocked this thread), so the admission order does not change.
    if (restoring_job_) {
        if (restoring_job_->req->cancelled.load()) restore_runner_.cancel();
        const bool was_cancelled = restore_runner_.cancelled();
        const uint64_t fallbacks0 = restore_runner_.sync_fallbacks();
        PrefixAcquireResult acq{};
        if (!restore_runner_.poll(acq)) return false;
        auto job = std::move(restoring_job_);
        const bool client_gone = job->req->cancelled.load();
        {
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            ++sched_.async_restores;
            sched_.restore_sync_fallbacks += restore_runner_.sync_fallbacks() - fallbacks0;
            if (was_cancelled && !client_gone) ++sched_.restore_preempts;
        }
        if (!was_cancelled) {
            complete_admit(std::move(job), acq);
        } else if (client_gone) {
            finish_job(*job, "error", "client_disconnected");
        } else {
            // ensure_vram_headroom took the reserved blocks for an active stream: admit the job again later.
            job->seq.release_all(pool_);
            paused.push_front(std::move(job));
            return true;
        }
    }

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
        if (num_admitted() >= max_active) return true;
        const auto& pj = paused.front();
        const size_t need_blks = reserved_blocks_for_job(*pj);
        const size_t cur_blks = active_reserved_blocks();
        if (num_admitted() > 0 && cur_blks + need_blks > max_pool_blocks_) {
            return true;
        }
        auto job = std::move(paused.front());
        paused.pop_front();

        job->seq.virtual_slot_id = pool_.acquire_virtual_slot();
        if (start_admit(std::move(job))) return false;
    }

    // 2. Admit newly pending requests. mu_ is held only to read and to pop the queue head (only this thread
    //    removes entries), so enqueue() and metrics() never wait for an admission.
    for (;;) {
        std::shared_ptr<InferenceRequest> req;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (pending_.empty()) break;
            req = pending_.front();
        }
        auto pop_pending = [&]() {
            std::lock_guard<std::mutex> lk(mu_);
            pending_.pop_front();
        };
        if (req->cancelled.load()) {
            pop_pending();
            if (req->on_event) {
                RequestTimings empty{};
                req->on_event("", true, "error", empty, "client_disconnected");
            }
            continue;
        }
        if (num_admitted() >= max_active) break;
        const size_t prompt_len = req->prompt_ids.size();
        if (prompt_len == 0 || prompt_len + 16 > max_context_tokens_) {
            pop_pending();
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
        if (num_admitted() > 0 && cur_blks + req_blks > max_pool_blocks_) {
            break;
        }

        pop_pending();

        auto job = std::make_unique<ActiveJob>();
        job->req = req;
        job->seq.seq_id = req->id;
        job->seq.virtual_slot_id = pool_.acquire_virtual_slot();
        job->use_dspark = req->use_dspark && (drafter_ != nullptr) && drafter_->is_ready();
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
        job->t_pop = job->prefill_t0;
        trace_event(req->id, "pop", static_cast<long long>(prompt_len), static_cast<long long>(num_admitted()),
                    std::chrono::duration<double, std::milli>(job->t_pop - req->t_enqueue).count());

        if (start_admit(std::move(job))) return false;
    }
    return true;
}

bool ContinuousScheduler::start_admit(std::unique_ptr<ActiveJob> job) {
    const size_t target_len = job->resuming_prefill
                                  ? (job->all_tokens.size() > 1 ? job->all_tokens.size() - 1 : 0)
                                  : job->req->prompt_ids.size();
    const auto& key_src = job->resuming_prefill ? job->all_cache_keys
                           : (job->req->cache_key_ids.empty() ? job->req->prompt_ids : job->req->cache_key_ids);
    PrefixAcquireResult acq{};
    if (target_len > 1 && key_src.size() >= target_len - 1) {
        std::vector<int32_t> probe(key_src.begin(), key_src.begin() + static_cast<ptrdiff_t>(target_len - 1));
        if (!restore_async_) {
            acq = pcache_.acquire_prefix(probe, job->seq);   // the path before the asynchronous restore
        } else if (restore_runner_.start(std::move(probe), job->seq, acq)) {
            restoring_job_ = std::move(job);
            return true;
        }
    }
    complete_admit(std::move(job), acq);
    return false;
}

void ContinuousScheduler::complete_admit(std::unique_ptr<ActiveJob> job, const PrefixAcquireResult& acq) {
    const bool fresh = job->fresh;
    job->fresh = false;
    job->prefill_cursor = acq.reused_tokens;
    if (fresh) {
        const size_t prompt_len = job->req->prompt_ids.size();
        job->timings.reused_tokens = acq.reused_tokens;
        if (job->use_dspark) {
            bool restored_dspark = false;
            if (acq.reused_tokens > 0 && job->all_cache_keys.size() >= static_cast<size_t>(acq.reused_tokens)) {
                const uint64_t ph = DSparkDrafter::hash_prefix_tokens(job->all_cache_keys.data(), static_cast<size_t>(acq.reused_tokens));
                ScopedMs dspark_timer(host_times_.admit_dspark_ms);
                ++host_times_.admit_dspark_restores;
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
    } else {
        const size_t target_len = job->resuming_prefill
                                      ? (job->all_tokens.size() > 1 ? job->all_tokens.size() - 1 : 0)
                                      : job->req->prompt_ids.size();
        const auto& key_src = job->resuming_prefill ? job->all_cache_keys
                           : (job->req->cache_key_ids.empty() ? job->req->prompt_ids : job->req->cache_key_ids);
        if (job->use_dspark && drafter_) {
            bool restored_dspark = false;
            if (acq.reused_tokens > 0 && key_src.size() >= static_cast<size_t>(acq.reused_tokens)) {
                const uint64_t ph = DSparkDrafter::hash_prefix_tokens(key_src.data(), static_cast<size_t>(acq.reused_tokens));
                ScopedMs dspark_timer(host_times_.admit_dspark_ms);
                ++host_times_.admit_dspark_restores;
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
    }
    trace_event(job->req->id, "adm", acq.reused_tokens, fresh ? 1 : 0,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job->t_pop).count());
    admit_batch_.push_back(std::move(job));
}

bool ContinuousScheduler::ensure_vram_headroom(std::vector<std::unique_ptr<ActiveJob>>& active,
                                               std::deque<std::unique_ptr<ActiveJob>>& paused,
                                               size_t& active_idx,
                                               size_t need_blocks) {
    if (need_blocks == 0) return true;
    auto free_blks = [&]() { return pool_.stats().free_blocks(); };
    if (free_blks() >= need_blocks) return true;

    {
        const size_t got = pcache_.evict_vram_to_ram(need_blocks - free_blks(), nullptr);
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        ++sched_.headroom_evict_calls;
        sched_.headroom_evict_blocks += got;
    }
    if (free_blks() >= need_blocks) return true;

    // An admission pass in progress: its cache restore holds reserved blocks and is the newest claim on the
    // pool, so take these blocks first (admit_pass then puts the job in `paused` and admits it again later).
    // The jobs that the pass has admitted start now, so that the rule below can pause them as before.
    if (restoring_job_ || !admit_batch_.empty()) {
        if (restoring_job_ && !restore_runner_.cancelled()) {
            restore_runner_.cancel();
            // The cache blocks that the restore held are idle again: move them out too, before a stream stops.
            if (free_blks() < need_blocks) {
                const size_t got = pcache_.evict_vram_to_ram(need_blocks - free_blks(), nullptr);
                std::lock_guard<std::mutex> mlk(metrics_mu_);
                ++sched_.headroom_evict_calls;
                sched_.headroom_evict_blocks += got;
            }
        }
        for (auto& j : admit_batch_) active.push_back(std::move(j));
        admit_batch_.clear();
        if (free_blks() >= need_blocks) return true;
    }

    while (free_blks() < need_blocks && active.size() > 1) {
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
        {
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            ++sched_.victim_pauses;
        }

        if (free_blks() < need_blocks) {
            const size_t got = pcache_.evict_vram_to_ram(need_blocks - free_blks(), nullptr);
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            ++sched_.headroom_evict_calls;
            sched_.headroom_evict_blocks += got;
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

// The end of the next chunk of a normal (not resumed) prefill. Read-only: prefill_prepare sets sys_ckpt_saved.
ContinuousScheduler::PrefillTarget ContinuousScheduler::prefill_target(const ActiveJob& job) const {
    return prefill_target_at(job, job.prefill_cursor);
}

// The same for a chunk that starts at `cursor` (INK4060_PF_SELF: the chunk after the next one).
ContinuousScheduler::PrefillTarget ContinuousScheduler::prefill_target_at(const ActiveJob& job, int cursor) const {
    PrefillTarget t{};
    const int total_p = static_cast<int>(job.req->prompt_ids.size());
    int target_end = std::min(total_p, cursor + scfg_.prefill_chunk_tokens);
    bool do_ckpt = false;
    const int prompt_aligned = ((total_p - 1) / kKvBlockTokens) * kKvBlockTokens;
    if (!job.sys_ckpt_saved && job.req->system_prefix_aligned >= kKvBlockTokens &&
        job.req->system_prefix_aligned < total_p &&
        cursor < job.req->system_prefix_aligned &&
        target_end >= job.req->system_prefix_aligned) {
        target_end = job.req->system_prefix_aligned;
        do_ckpt = true;
        t.sys_ckpt = true;
    } else if (prompt_aligned >= kKvBlockTokens &&
               prompt_aligned < total_p &&
               cursor < prompt_aligned &&
               target_end >= prompt_aligned) {
        target_end = prompt_aligned;
        do_ckpt = true;
    }
    t.target_end = target_end;
    t.do_ckpt = do_ckpt;
    return t;
}

// Everything of a prefill step before the runner call. true with st.run == false: nothing to run.
bool ContinuousScheduler::prefill_prepare(ActiveJob& job, PrefillStep& st, std::string& err) {
    ScopedMs prepare_timer(host_times_.prepare_ms);
    st = PrefillStep{};
    st.t0 = std::chrono::steady_clock::now();
    if (job.req->cancelled.load()) {
        err = "client_disconnected";
        return false;
    }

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

        if (job.use_dspark && drafter_) {
            const size_t dneed = static_cast<size_t>((chunk + kDsparkBlockTokens - 1) / kDsparkBlockTokens) + 1ULL;
            if (drafter_->free_global_blocks() < dneed) {
                drafter_->release_seq(job.dseq);
                job.use_dspark = false;
            }
        }
        st.run = true;
        st.resume = true;
        st.pos0 = job.prefill_cursor;
        st.tokens = toks.data() + job.prefill_cursor;
        st.chunk = chunk;
        st.target_end = target_end;
        st.img = img_ptr;
        return true;
    }

    const auto& pids = job.req->prompt_ids;
    const int total_p = static_cast<int>(pids.size());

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

    const PrefillTarget tgt = prefill_target(job);
    const int target_end = tgt.target_end;
    if (tgt.sys_ckpt) job.sys_ckpt_saved = true;

    const int chunk = target_end - job.prefill_cursor;
    const bool is_final_chunk = (target_end == total_p);
    const bool need_logits = is_final_chunk && job.req->sampling.needs_host_sampling();

    if (job.use_dspark && drafter_) {
        const size_t dneed = static_cast<size_t>((chunk + kDsparkBlockTokens - 1) / kDsparkBlockTokens) + 1ULL;
        if (drafter_->free_global_blocks() < dneed) {
            drafter_->release_seq(job.dseq);
            job.use_dspark = false;
            job.timings.used_dspark = false;
        }
    }
    st.run = true;
    st.pos0 = job.prefill_cursor;
    st.tokens = pids.data() + job.prefill_cursor;
    st.chunk = chunk;
    st.target_end = target_end;
    st.is_final = is_final_chunk;
    st.need_logits = need_logits;
    st.do_ckpt = tgt.do_ckpt;
    st.img = img_ptr;
    return true;
}

// The DSpark tap ingest of the chunk; empty when the job does not use the drafter.
ModelRunner::TapChunkCallback ContinuousScheduler::prefill_tap_cb(ActiveJob& job, const PrefillStep& st) {
    if (!(job.use_dspark && (drafter_ || !st.resume))) return ModelRunner::TapChunkCallback{};
    ActiveJob* jp = &job;
    const int target_end = st.target_end;
    return [this, jp, target_end](const __nv_bfloat16* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
        // Always update f_rnn at chunk end (~0.01ms) so even mid-prefill cancel preserves DSpark checkpoint!
        const bool need_f_rnn = (pos0 + cnt == target_end);
        ScopedMs tap_timer(host_times_.tap_ms);
        ++host_times_.taps;
        return drafter_->ingest_context_taps(jp->dseq, d_taps, pos0, cnt, need_f_rnn, cerr);
    };
}

bool ContinuousScheduler::prefill_run(ActiveJob& job, PrefillStep& st, std::string& err) {
    ScopedMs run_timer(host_times_.run_ms);
    ++host_times_.prefill_calls;
    const ModelRunner::TapChunkCallback tap_cb = prefill_tap_cb(job, st);
    if (st.resume) {
        return runner_.prefill_with_taps(job.seq, st.tokens, st.chunk, false, tap_cb, nullptr, nullptr, &err, st.img);
    }
    return runner_.prefill_with_taps(job.seq, st.tokens, st.chunk, st.is_final, tap_cb, &job.next_token,
                                     st.need_logits ? &st.logits : nullptr, &err, st.img);
}

// Everything of a prefill step after a successful runner call.
bool ContinuousScheduler::prefill_commit(ActiveJob& job, PrefillStep& st, std::string& err) {
    ScopedMs commit_timer(host_times_.commit_ms);
    const int target_end = st.target_end;
    if (st.resume) {
        job.prefill_cursor = target_end;
        const int target_total = (job.all_tokens.size() > 1) ? static_cast<int>(job.all_tokens.size() - 1) : 0;
        if (target_end == target_total) job.resuming_prefill = false;
        return true;
    }
    job.prefill_cursor = target_end;

    if (st.do_ckpt && job.all_cache_keys.size() >= static_cast<size_t>(target_end)) {
        const auto ck0 = std::chrono::steady_clock::now();
        std::vector<int32_t> ckpt_slice(job.all_cache_keys.begin(), job.all_cache_keys.begin() + target_end);
        {
            ScopedMs ckpt_timer(host_times_.ckpt_ms);
            ++host_times_.ckpt_inserts;
            pcache_.insert_checkpoint(ckpt_slice, job.seq);
        }
        if (job.use_dspark && drafter_ && job.dseq.has_f_rnn &&
            job.dseq.ctx_origin == 0 && job.dseq.abs_len() == target_end) {
            ScopedMs dspark_timer(host_times_.dspark_ckpt_ms);
            ++host_times_.dspark_ckpt_saves;
            std::unordered_set<uint64_t> prot_packs;
            uint64_t prot_ckpt = 0;
            pcache_.collect_prefix_ssd_protection(ckpt_slice, prot_packs, prot_ckpt);
            const uint64_t ph = DSparkDrafter::hash_prefix_tokens(ckpt_slice.data(), ckpt_slice.size());
            (void)drafter_->save_prefix_checkpoint(ph, job.dseq, 512ULL * 1024 * 1024, target_end,
                                                   &prot_packs, prot_ckpt);
            pcache_.reconcile_ssd_evictions();
        }
        trace_event(job.req->id, "ck", target_end, 0,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ck0).count());
    }

    if (st.is_final) {
        if (st.need_logits) {
            job.next_token = ModelRunner::sample_logits_host(
                st.logits.data(), cfg_.unpadded_vocab_size, job.req->sampling, 0,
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
    }
    return true;
}


bool ContinuousScheduler::step_prefill(ActiveJob& job, std::string& err) {
    PrefillStep st;
    if (!prefill_prepare(job, st, err)) return false;
    if (!st.run) return true;
    if (!prefill_run(job, st, err)) return false;
    const bool ok = prefill_commit(job, st, err);
    trace_event(job.req->id, st.is_final ? "pfF" : (st.resume ? "pfR" : "pf"), st.chunk, st.pos0,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st.t0).count());
    return ok;
}

// Read-only look at the next chunk of a job (INK4060_MOE_PF_BATCH pairing rule, src/server/prefill_pairing.hpp).
PrefillPeek ContinuousScheduler::peek_prefill(const ActiveJob& job, bool fused) const {
    PrefillPeek p{};
    p.fused = fused;
    p.prefilling = !job.prefill_done || job.resuming_prefill;
    if (!p.prefilling || job.req->cancelled.load() || !job.req->images.empty()) return p;
    int target_end = 0;
    if (job.resuming_prefill) {
        const int target_total = (job.all_tokens.size() > 1) ? static_cast<int>(job.all_tokens.size() - 1) : 0;
        if (job.prefill_cursor >= target_total) return p;
        target_end = std::min(target_total, job.prefill_cursor + scfg_.prefill_chunk_tokens);
    } else {
        const int total_p = static_cast<int>(job.req->prompt_ids.size());
        if (job.prefill_cursor >= total_p) return p;   // restart from position 0
        target_end = prefill_target(job).target_end;
        p.is_final = (target_end == total_p);
    }
    // The runner starts the chunk at seq.num_tokens: pair only in the usual state.
    if (job.seq.num_tokens != job.prefill_cursor) return p;
    p.plain = true;
    p.rows = target_end - job.prefill_cursor;
    if (job.use_dspark && drafter_) {
        p.dspark_blocks = static_cast<size_t>((p.rows + kDsparkBlockTokens - 1) / kDsparkBlockTokens) + 1ULL;
    }
    return p;
}

// One chunk for each of two jobs that prefill_pair_partner chose. The runner batches the MoE launches of the two
// chunks; all other work of each job is as in step_prefill.
void ContinuousScheduler::step_prefill_pair(ActiveJob& a, ActiveJob& b, bool& ok_a, std::string& err_a,
                                            bool& ok_b, std::string& err_b) {
    PrefillStep sa, sb;
    ok_a = prefill_prepare(a, sa, err_a);
    ok_b = prefill_prepare(b, sb, err_b);
    const bool pair = ok_a && ok_b && sa.run && sb.run && !sa.is_final && !sb.is_final && !sa.img && !sb.img &&
                      ModelRunner::prefill_pair_rows_ok(sa.chunk, sb.chunk, scfg_.prefill_chunk_tokens);
    if (!pair) {
        // Not expected after peek_prefill; each job then runs as in step_prefill, A first.
        if (ok_a && sa.run) ok_a = prefill_run(a, sa, err_a) && prefill_commit(a, sa, err_a);
        if (ok_b && sb.run) ok_b = prefill_run(b, sb, err_b) && prefill_commit(b, sb, err_b);
        return;
    }
    ModelRunner::PrefillPairSlice xa, xb;
    xa.seq = &a.seq; xa.tokens = sa.tokens; xa.num_tokens = sa.chunk; xa.tap_cb = prefill_tap_cb(a, sa);
    xb.seq = &b.seq; xb.tokens = sb.tokens; xb.num_tokens = sb.chunk; xb.tap_cb = prefill_tap_cb(b, sb);
    bool batched = false;
    {
        ScopedMs run_timer(host_times_.run_ms);
        ++host_times_.prefill_calls;
        runner_.prefill_pair_with_taps(xa, xb, &batched);
    }
    {
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        if (batched) ++sched_.prefill_pair_steps;
        else ++sched_.prefill_pair_fallbacks;
    }
    ok_a = xa.ok;
    if (!ok_a) err_a = xa.err;
    ok_b = xb.ok;
    if (!ok_b) err_b = xb.err;
    if (ok_a) ok_a = prefill_commit(a, sa, err_a);
    if (ok_b) ok_b = prefill_commit(b, sb, err_b);
    const double pair_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sa.t0).count();
    trace_event(a.req->id, "pfP", sa.chunk, sa.pos0, pair_ms);
    trace_event(b.req->id, "pfP", sb.chunk, sb.pos0, pair_ms);
}

// INK4060_PF_SELF. The second chunk of a self pair: it starts where the next chunk of the job ends. The first chunk
// must have no checkpoint at its end (prefill_commit takes the checkpoint from the sequence, which is then at the
// end of the second chunk); the second chunk can have one. Neither chunk is the final chunk (logits).
bool ContinuousScheduler::peek_prefill_self(const ActiveJob& job, const PrefillPeek& first, PrefillPeek& second) const {
    second = PrefillPeek{};
    if (!prefill_chunk_pairable(first, scfg_.prefill_chunk_tokens)) return false;
    const int cur2 = job.prefill_cursor + first.rows;
    int end2 = 0;
    if (job.resuming_prefill) {
        const int target_total = (job.all_tokens.size() > 1) ? static_cast<int>(job.all_tokens.size() - 1) : 0;
        if (cur2 >= target_total) return false;
        end2 = std::min(target_total, cur2 + scfg_.prefill_chunk_tokens);
    } else {
        const int total_p = static_cast<int>(job.req->prompt_ids.size());
        if (cur2 >= total_p || prefill_target(job).do_ckpt) return false;
        end2 = prefill_target_at(job, cur2).target_end;
        second.is_final = (end2 == total_p);
    }
    second.prefilling = true;
    second.plain = true;
    second.rows = end2 - cur2;
    if (job.use_dspark && drafter_) {
        second.dspark_blocks = static_cast<size_t>((second.rows + kDsparkBlockTokens - 1) / kDsparkBlockTokens) + 1ULL;
    }
    return prefill_chunk_pairable(second, scfg_.prefill_chunk_tokens);
}

// Two chunks of one job that peek_prefill_self chose. The runner runs them in lockstep and batches their MoE
// launches; all other work of each chunk is as in step_prefill, the first chunk before the second.
bool ContinuousScheduler::step_prefill_self_pair(ActiveJob& job, const PrefillPeek& second, std::string& err) {
    PrefillStep s1;
    if (!prefill_prepare(job, s1, err)) return false;
    if (!s1.run) return true;
    const bool self = !s1.is_final && !s1.do_ckpt && !s1.img && job.seq.num_tokens == s1.pos0 &&
                      ModelRunner::prefill_pair_rows_ok(s1.chunk, second.rows, scfg_.prefill_chunk_tokens);
    if (!self) {
        // Not expected after peek_prefill_self: the job runs its one chunk as in step_prefill.
        return prefill_run(job, s1, err) && prefill_commit(job, s1, err);
    }
    PrefillStep s2;
    s2.t0 = s1.t0;
    s2.run = true;
    s2.resume = s1.resume;
    s2.pos0 = s1.target_end;
    s2.tokens = s1.tokens + s1.chunk;
    s2.chunk = second.rows;
    s2.target_end = s1.target_end + second.rows;
    if (!s1.resume) {
        const PrefillTarget t2 = prefill_target_at(job, s1.target_end);
        s2.do_ckpt = t2.do_ckpt;
        if (t2.sys_ckpt) job.sys_ckpt_saved = true;
    }
    ModelRunner::PrefillPairSlice xa, xb;
    xa.seq = &job.seq; xa.tokens = s1.tokens; xa.num_tokens = s1.chunk; xa.tap_cb = prefill_tap_cb(job, s1);
    xb.seq = &job.seq; xb.tokens = s2.tokens; xb.num_tokens = s2.chunk; xb.tap_cb = prefill_tap_cb(job, s2);
    xb.follows_a = true;
    bool batched = false;
    {
        ScopedMs run_timer(host_times_.run_ms);
        ++host_times_.prefill_calls;
        runner_.prefill_pair_with_taps(xa, xb, &batched);
    }
    {
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        if (batched) ++sched_.prefill_self_pair_steps;
        else ++sched_.prefill_pair_fallbacks;
    }
    bool ok = xa.ok && xb.ok;
    if (!ok) err = !xa.ok ? xa.err : xb.err;
    if (ok) ok = prefill_commit(job, s1, err) && prefill_commit(job, s2, err);
    const double pair_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s1.t0).count();
    trace_event(job.req->id, "pfS", s1.chunk, s1.pos0, pair_ms);
    trace_event(job.req->id, "pfS", s2.chunk, s2.pos0, pair_ms);
    return ok;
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
            drafter_->release_seq(job.dseq);
            job.use_dspark = false;
        }
    }
    // When token penalties are active, use exact per-token decode_step so frequency counts update strictly per token!
    const bool can_dspark = job.use_dspark && !job.req->sampling.has_penalties() &&
                            job.dseq.has_f_rnn && (job.dseq.ctx_origin <= 256) &&
                            (rem_budget >= 2) &&
                            (job.seq.num_tokens + 8 < static_cast<int>(max_context_tokens_));

    if (can_dspark) {
        DSparkStats step_st{};
        if (!drafter_->speculative_step(runner_, job.seq, job.dseq, job.next_token,
                                        job.req->sampling, newly_emitted, &step_st, &err)) {
            return false;
        }
        job.timings.draft_proposed += step_st.total_drafted;
        job.timings.draft_accepted += step_st.total_accepted_drafts;
        {
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            dspark_stats_.total_rounds += step_st.total_rounds;
            dspark_stats_.total_drafted += step_st.total_drafted;
            dspark_stats_.total_accepted_drafts += step_st.total_accepted_drafts;
            dspark_stats_.total_emitted += step_st.total_emitted;
            dspark_stats_.hist.merge(step_st.hist);
        }
    } else {
        int32_t nxt = -1;
        if (!runner_.decode_step(job.seq, job.next_token, job.req->sampling, &nxt, nullptr, &err,
                                 job.req->sampling.has_penalties() ? &job.token_counts : nullptr)) {
            return false;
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
    if (!job.traced_first_round) {
        job.traced_first_round = true;
        trace_event(job.req->id, "d1", 1, job.timings.completion_tokens, job.timings.predicted_ms);
    }
    if (!emit_delta_with_stop_and_utf8(job, finished, finish_reason, err)) {
        return false;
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

bool ContinuousScheduler::step_decode_multi(std::vector<ActiveJob*>& batch_jobs,
                                            std::vector<bool>& fins,
                                            std::vector<std::string>& rsns,
                                            std::vector<std::string>& errs) {
    const int n_streams = static_cast<int>(batch_jobs.size());
    if (n_streams <= 0 || n_streams > 4) return false;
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
    if (!drafter_->speculative_step_multi(runner_, items, n_streams, &multi_err)) {
        for (int s = 0; s < n_streams; ++s) errs[static_cast<size_t>(s)] = multi_err;
        return false;
    }
    const auto round_t1 = std::chrono::steady_clock::now();
    const double round_ms = std::chrono::duration<double, std::milli>(round_t1 - round_t0).count();
    last_multi_gpu_ms_ = round_ms;

    uint64_t sum_rounds = 0, sum_drafted = 0, sum_accepted = 0, sum_emitted = 0, sum_ng_d = 0, sum_ng_a = 0;
    uint64_t sum_lk_r = 0, sum_lk_d = 0, sum_lk_a = 0;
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
        sum_lk_r += sts[s].lookup_rounds;
        sum_lk_d += sts[s].lookup_drafted;
        sum_lk_a += sts[s].lookup_accepted;
    }
    {
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        dspark_stats_.total_rounds += sum_rounds;
        dspark_stats_.total_drafted += sum_drafted;
        dspark_stats_.total_accepted_drafts += sum_accepted;
        dspark_stats_.total_emitted += sum_emitted;
        dspark_stats_.ngram_drafted += sum_ng_d;
        dspark_stats_.ngram_accepted += sum_ng_a;
        dspark_stats_.lookup_rounds += sum_lk_r;
        dspark_stats_.lookup_drafted += sum_lk_d;
        dspark_stats_.lookup_accepted += sum_lk_a;
        for (int s = 0; s < n_streams; ++s) dspark_stats_.hist.merge(sts[s].hist);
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
        if (!job.traced_first_round) {
            job.traced_first_round = true;
            trace_event(job.req->id, "d1", n_streams, job.timings.completion_tokens, job.timings.predicted_ms);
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

void ContinuousScheduler::finish_job(ActiveJob& job, const std::string& finish_reason, const std::string& err_msg) {
    const auto fin_t0 = std::chrono::steady_clock::now();
    trace_event(job.req->id, "fin", job.timings.completion_tokens, job.seq.num_tokens, job.timings.predicted_ms);
    if (job.decode_started && (!job.use_dspark || !drafter_ || job.req->sampling.has_penalties() ||
                               !job.dseq.has_f_rnn || job.dseq.ctx_origin > 256)) {
        std::lock_guard<std::mutex> mlk(metrics_mu_);
        ++sched_.jobs_no_fused;   // same permanent conditions as can_dspark_decode_job
    }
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

    const double before_event_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fin_t0).count();
    if (job.req->on_event) {
        job.req->on_event("", true, finish_reason, job.timings, err_msg);
    }
    trace_event(job.req->id, "rel", err_msg.empty() ? 1 : 0, static_cast<long long>(before_event_ms * 1000.0),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fin_t0).count());
    std::lock_guard<std::mutex> mlk(metrics_mu_);
    if (err_msg.empty()) ++completed_requests_;
    else ++failed_requests_;
}

// One step of the deferred SSD write-through of the prefix cache: copies the next blocks of a pending write into
// its free stage buffers (it does not wait for the disk). It changes no scheduler state.
// `limited`: the call is between decode rounds (INK4060_CKPT_PUMP_BUFS limits its copy work).
void ContinuousScheduler::pump_cache_writes(bool limited) {
    ScopedMs pump_timer(host_times_.pump_ms);
    persist_busy_ = pcache_.persist_pump(limited);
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
    Clk::time_point it_t0{};
    bool have_prev = false;
    char it_kind = 'I';
    int it_ways = 0;
    double it_gpu_ms = 0.0, it_post_ms = 0.0, it_prefill_ms = 0.0, it_finish_ms = 0.0, it_admit_ms = 0.0;
    double it_single_ms = 0.0;
    double trace_pump_ms = 0.0;  // host_times_.pump_ms at the last trace line
    uint64_t it_emitted = 0, it_prefill_steps = 0, it_single_steps = 0, it_finishes = 0, it_single_tokens = 0, it_fused_tokens = 0;
    uint64_t it_short_steps = 0, it_burst_steps = 0;   // interleave policy (src/server/sched_policy.hpp)
    uint64_t it_width_holds = 0;
    bool it_queue_held = false;
    double it_short_ms = 0.0;
    bool it_gate_held = false;
    size_t it_active = 0, it_prefilling = 0, it_ctx = 0;
    int it_rr_reason = 0;  // 0 none, 1 prefill, 2 ineligible, 3 blocks, 4 width
    bool it_interleaved = false;

    auto pump_limited = [&]() {
        size_t prefilling = 0;
        for (const auto& j : active) prefilling += is_prefilling(*j) ? 1 : 0;
        return sched_pump_limited(active.size(), prefilling);
    };
    auto finish_and_readmit = [&](size_t idx, const std::string& reason, const std::string& err_msg) {
        const Clk::time_point f0 = Clk::now();
        finish_job(*active[idx], reason, err_msg);
        active.erase(active.begin() + static_cast<ptrdiff_t>(idx));
        ++it_finishes;
        try_admit(active, paused);
        pump_cache_writes(pump_limited());  // finish_job can insert a checkpoint: start its deferred write now
        {
            size_t tot_toks = 0;
            for (const auto& j : active) tot_toks += static_cast<size_t>(j->seq.num_tokens);
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            active_requests_ = active.size() + admit_batch_.size() + (restoring_job_ ? 1 : 0);
            active_context_tokens_ = tot_toks;
        }
        it_finish_ms += ms_since(f0);
    };

    while (running_.load()) {
        if (active.empty()) {
            // No request is active, and none is in admission: the policy file can change the policy.
            if (!restoring_job_ && admit_batch_.empty() && paused.empty()) reload_sched_ctl();
            if (sched_trace_) std::fflush(sched_trace_);
        }
        {
            std::unique_lock<std::mutex> lk(mu_);
            // kRestore: only a cache restore runs: sleep until its I/O thread has data for this thread (the 50 ms
            // limit is for a cancel of the request). kQueue: nothing to do. kPersist: nothing to do but a deferred
            // SSD write of the cache is pending: its writer thread or a new request ends the sleep.
            const SchedIdleWait idle = sched_idle_wait(active.empty(), restoring_job_ != nullptr, paused.empty(),
                                                       pending_.empty(), persist_busy_);
            if (idle != SchedIdleWait::kNone) {
                cv_.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return sched_idle_wake(idle, running_.load(), restore_wake_, pending_.empty());
                });
                if (!running_.load()) break;
            }
            restore_wake_ = false;
        }
        const Clk::time_point now_t0 = Clk::now();
        const double prev_iter_ms = have_prev ? std::chrono::duration<double, std::milli>(now_t0 - it_t0).count() : 0.0;
        if (have_prev && sched_trace_) {
            std::fprintf(sched_trace_, "%.3f %c %d %.3f %.3f %.3f %.3f %.3f %.3f %.3f %llu %zu %zu %llu %zu %.3f %llu %llu %llu %d\n",
                         std::chrono::duration<double, std::milli>(it_t0 - trace_t0_).count(), it_kind, it_ways,
                         it_gpu_ms, it_post_ms, it_prefill_ms, it_single_ms, it_finish_ms, it_admit_ms, prev_iter_ms,
                         static_cast<unsigned long long>(it_emitted), it_active, it_prefilling,
                         static_cast<unsigned long long>(DecodeCudaGraph::total_captures()), it_ctx,
                         host_times_.pump_ms - trace_pump_ms, static_cast<unsigned long long>(it_prefill_steps),
                         static_cast<unsigned long long>(it_single_steps), static_cast<unsigned long long>(it_finishes),
                         it_gate_held ? 1 : 0);
            trace_pump_ms = host_times_.pump_ms;
            if ((sched_.iterations & 63ULL) == 0) std::fflush(sched_trace_);
        }
        it_t0 = now_t0;

        try_admit(active, paused);
        // Admission time of this iteration ends here: the pump call below has its own timer (host.pump_ms). With the
        // pump inside this interval, admit_ms_sum of a cold 4 x 72K group read 268 ms in place of about 3 ms.
        const double admit_only_ms = ms_since(now_t0);
        pump_cache_writes(pump_limited());

        // GPU clock warm-up: model work of this iteration starts now (the warm-up launches nothing more), or the
        // scheduler is idle. While only a cache restore runs, keep the clock up for the first chunk after it.
        if (!active.empty()) {
            admit_warmup_.work_begin();
        } else {
            admit_warmup_.work_end();
            if (restoring_job_) admit_warmup_.kick();
        }

        {
            size_t tot_toks = 0;
            for (const auto& j : active) tot_toks += static_cast<size_t>(j->seq.num_tokens);
            it_ctx = tot_toks;
            if (have_prev) {
                sched_gate_after_iteration(gate_, it_prefill_steps > it_short_steps, it_prefill_ms - it_short_ms,
                                           it_kind == 'F' || it_single_steps > 0, it_gpu_ms + it_single_ms);
                if (it_single_steps > 0) last_single_ms_ = it_single_ms / static_cast<double>(it_single_steps);
            }
            std::lock_guard<std::mutex> mlk(metrics_mu_);
            active_requests_ = active.size() + admit_batch_.size() + (restoring_job_ ? 1 : 0);
            active_context_tokens_ = tot_toks;
            // Publish the previous iteration.
            if (have_prev) {
                SchedProfileStats& sp = sched_;
                ++sp.iterations;
                if (it_kind == 'F' && it_ways >= 2 && it_ways <= 4) {
                    ++sp.fused_rounds[it_ways];
                    sp.fused_gpu_ms[it_ways] += it_gpu_ms;
                    sp.fused_post_ms[it_ways] += it_post_ms;
                    sp.fused_iter_ms[it_ways] += prev_iter_ms;
                    if (it_ways == 4) {
                        static const double kEdges[SchedProfileStats::kHistBins - 1] = {90, 110, 130, 150, 200, 300, 500};
                        int b = 0;
                        while (b < SchedProfileStats::kHistBins - 1 && prev_iter_ms >= kEdges[b]) ++b;
                        ++sp.fused_iter_hist[b];
                        sp.fused_iter_max_ms = std::max(sp.fused_iter_max_ms, prev_iter_ms);
                    }
                }
                sp.single_decode_steps += it_single_steps;
                sp.single_decode_ms += it_single_ms;
                if (it_kind == 'F') sp.multi_decode_tokens_fused += it_fused_tokens;
                if (it_active >= it_prefilling + 2) {   // >= 2 streams were in decode in this iteration
                    sp.multi_decode_tokens_single += it_single_tokens;
                    sp.single_decode_steps_multi += it_single_steps;
                }
                sp.prefill_steps += it_prefill_steps;
                sp.prefill_ms += it_prefill_ms;
                if (it_interleaved) sp.prefill_steps_interleaved += it_prefill_steps;
                if (it_kind == 'R' && it_active >= 2) {
                    ++sp.rr_iters_multi;
                    if (it_rr_reason == 1) {
                        ++sp.rr_reason_prefill;
                        if (it_active == it_prefilling) ++sp.rr_prefill_no_decoder;
                    }
                    else if (it_rr_reason == 2) ++sp.rr_reason_ineligible;
                    else if (it_rr_reason == 3) ++sp.rr_reason_blocks;
                    else if (it_rr_reason == 4) ++sp.rr_reason_width;
                }
                sp.admit_ms += it_admit_ms;
                sp.finish_ms += it_finish_ms;
                sp.finishes += it_finishes;
                sp.gate_holds += it_gate_held ? 1 : 0;
                sp.short_first_steps += it_short_steps;
                sp.pf_burst_steps += it_burst_steps;
                sp.pf_width_holds += it_width_holds;
                sp.queue_gate_holds += it_queue_held ? 1 : 0;
            }
            sched_.host = host_times_;
        }
        it_kind = active.empty() ? 'I' : 'R';
        it_ways = 0;
        it_gpu_ms = it_post_ms = it_prefill_ms = it_finish_ms = it_single_ms = 0.0;
        it_emitted = it_prefill_steps = it_single_steps = it_finishes = it_single_tokens = it_fused_tokens = 0;
        it_short_steps = it_burst_steps = 0;
        it_width_holds = 0;
        it_queue_held = false;
        it_short_ms = 0.0;
        it_gate_held = false;
        it_rr_reason = 0;
        it_interleaved = false;
        it_active = active.size();
        it_prefilling = 0;
        for (const auto& j : active) it_prefilling += is_prefilling(*j) ? 1 : 0;
        have_prev = !active.empty();
        it_admit_ms = admit_only_ms;

        const size_t res_slots = std::max<size_t>(1, pool_.stats().max_local_slots);
        // When a fused round ran, the round-robin pass below only serves the jobs that were not in it
        // (prefill chunks, or decode jobs that cannot use the fused DSpark path this iteration).
        bool rest_only = false;
        std::vector<const ActiveJob*> fused_set;
        // Adaptive 2~4-Way Fused Joint Speculative Batching fast path (N concurrent decode requests -> N x 4 <= 16 rows!)
        if (active.size() >= 2 && res_slots >= 2) {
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
            // The fused round allocates its new KV blocks itself. Idle prefix-cache blocks can hold all free VRAM
            // blocks (the prefill frees only what it needs), so the block rule moves some of them to RAM first.
            // Without this the scheduler uses the slower single-stream steps at each block boundary. Active
            // sequences are not touched here: only cache blocks with no other owner are moved.
            bool blocks_ok = false;
            if (shape_ok && batch_jobs.size() >= 2) {
                bool ev_called = false;
                size_t ev_freed = 0;
                blocks_ok = fused_blocks_ready(
                    total_need_blks, kFusedBlockReserve, fuse_evict_, [&]() { return pool_.stats().free_blocks(); },
                    [&](size_t want) { return pcache_.evict_vram_to_ram(want, nullptr); }, &ev_called, &ev_freed);
                if (ev_called) {
                    std::lock_guard<std::mutex> mlk(metrics_mu_);
                    ++sched_.fused_evict_calls;
                    sched_.fused_evict_blocks += ev_freed;
                }
            }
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
                // Tokens given to the requests (the same measure as it_single_tokens), not the drafter count.
                auto batch_tokens = [&]() {
                    uint64_t n = 0;
                    for (const ActiveJob* j : batch_jobs) n += static_cast<uint64_t>(j->timings.completion_tokens);
                    return n;
                };
                const uint64_t fused_tok0 = batch_tokens();
                (void)step_decode_multi(batch_jobs, fins, rsns, errs);
                it_fused_tokens = batch_tokens() - fused_tok0;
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
                if (!shape_ok) {
                    it_rr_reason = (n_ready_ineligible > 0) ? ((batch_jobs.size() == max_ways) ? 4 : 2) : 1;
                } else if (batch_jobs.size() < 2) {
                    it_rr_reason = (n_prefilling > 0) ? 1 : 2;
                } else {
                    it_rr_reason = 3;
                }
            }
        }

        const int quantum = (!rest_only && active.size() > res_slots) ? 8 : 1;
        // New KV blocks of the next prefill chunk of a job (upper limit: a full chunk).
        auto prefill_need_blks = [&](const ActiveJob& job) -> size_t {
            const int cur_len = job.seq.num_tokens;
            const int target_total = job.resuming_prefill
                                         ? ((job.all_tokens.size() > 1) ? static_cast<int>(job.all_tokens.size() - 1) : cur_len)
                                         : static_cast<int>(job.req->prompt_ids.size());
            const int next_end = std::min(std::max(cur_len, target_total), cur_len + scfg_.prefill_chunk_tokens);
            const size_t tot_blks = static_cast<size_t>((next_end + kKvBlockTokens - 1) / kKvBlockTokens);
            return (tot_blks > job.seq.global_blocks.size()) ? (tot_blks - job.seq.global_blocks.size()) : 0;
        };
        // Interleave policy (src/server/sched_policy.hpp). With the default policy the gate is open, the pass runs
        // one time and no job is passed over: the loop of before.
        size_t decoders_now = 0, prefilling_now = 0;
        for (const auto& j : active) (is_prefilling(*j) ? prefilling_now : decoders_now) += 1;
        // INK4060_SCHED_QUEUE_ROUNDS: a request is in the queue after the admission of this iteration, so it has no
        // place (or no KV blocks) now. A cache restore in progress is not such a wait: it ends on its own.
        bool queue_waits = false;
        if (policy_.queue_rounds > 1 && decoders_now > 0 && !restoring_job_) {
            std::lock_guard<std::mutex> lk(mu_);
            queue_waits = !pending_.empty();
        }
        const double gate_round_ms = (it_kind == 'F') ? it_gpu_ms : last_single_ms_;
        const bool gate_open = sched_prefill_gate_open(policy_, gate_, decoders_now, gate_round_ms, queue_waits);
        const int pf_passes = sched_prefill_passes(policy_, gate_open, decoders_now);
        it_gate_held = !gate_open && prefilling_now > 0;
        it_queue_held = it_gate_held && queue_waits && sched_prefill_gate_open(policy_, gate_, decoders_now, gate_round_ms, false);
        // Short-turn-first: a job with a short rest of its prompt runs all its chunks now. It takes no other
        // action in this iteration (it joins the decode round of the next one).
        std::vector<const ActiveJob*> short_done;
        if (policy_.short_first > 0 && quantum == 1) {
            auto remaining = [&](const ActiveJob& j) -> int {
                if (!is_prefilling(j) || j.req->cancelled.load()) return 0;
                if (std::find(short_done.begin(), short_done.end(), &j) != short_done.end()) return 0;
                const int total = j.resuming_prefill
                                      ? ((j.all_tokens.size() > 1) ? static_cast<int>(j.all_tokens.size() - 1) : 0)
                                      : static_cast<int>(j.req->prompt_ids.size());
                return total - j.prefill_cursor;
            };
            while (running_.load()) {
                std::vector<int> rem;
                rem.reserve(active.size());
                for (const auto& j : active) rem.push_back(remaining(*j));
                size_t si = sched_short_pick(policy_, rem);
                if (si == kNoShortJob) break;
                std::string err;
                bool ok = true, finished = false;
                std::string finish_reason = "stop";
                while (ok && !finished && running_.load() && is_prefilling(*active[si])) {
                    if (active[si]->req->cancelled.load()) {
                        err = "client_disconnected";
                        ok = false;
                        break;
                    }
                    const size_t need_blks = prefill_need_blks(*active[si]);
                    if (need_blks > 0 && !ensure_vram_headroom(active, paused, si, need_blks)) {
                        err = "DynamicKvPool exhausted";
                        ok = false;
                        break;
                    }
                    ActiveJob& cur_job = *active[si];
                    const Clk::time_point st0 = Clk::now();
                    ok = step_prefill(cur_job, err);
                    ++it_prefill_steps;
                    ++it_short_steps;
                    const double short_step_ms = ms_since(st0);
                    it_prefill_ms += short_step_ms;
                    it_short_ms += short_step_ms;
                    pump_cache_writes(false);
                    if (ok && cur_job.prefill_done && !cur_job.resuming_prefill &&
                        (cur_job.next_token == cfg_.eos_token_id ||
                         cur_job.timings.completion_tokens >= cur_job.req->max_tokens)) {
                        finished = true;
                        finish_reason = (cur_job.next_token == cfg_.eos_token_id) ? "stop" : "length";
                    }
                }
                if (!ok || finished) {
                    finish_and_readmit(si, ok ? finish_reason : "error", ok ? "" : err);
                } else {
                    short_done.push_back(active[si].get());
                }
            }
        }
        // INK4060_SCHED_PF_WIDTH: the jobs in prefill that this pass holds back (rule in src/server/sched_policy.hpp).
        // Empty with the switch off, with the gate closed (no job in prefill runs then) and in the quantum mode. A
        // cancelled job is not held: its end frees its KV blocks and its place.
        std::vector<const ActiveJob*> width_hold;
        auto pick_width_hold = [&]() {
            width_hold.clear();
            if (policy_.pf_width <= 0 || !gate_open || quantum != 1) return;
            std::vector<int> rem, held;
            rem.reserve(active.size());
            held.reserve(active.size());
            for (const auto& j : active) {
                const bool acts = is_prefilling(*j) && !j->req->cancelled.load() &&
                                  std::find(short_done.begin(), short_done.end(), j.get()) == short_done.end();
                const int total = j->resuming_prefill
                                      ? ((j->all_tokens.size() > 1) ? static_cast<int>(j->all_tokens.size() - 1) : 0)
                                      : static_cast<int>(j->req->prompt_ids.size());
                // A job in prefill with no token left to count (a restart) still takes its action: count 1.
                rem.push_back(acts ? std::max(1, total - j->prefill_cursor) : 0);
                held.push_back(j->pf_width_held);
            }
            const std::vector<char> take = sched_pf_width_pick(policy_, rem, held);
            for (size_t k = 0; k < active.size(); ++k) {
                if (rem[k] <= 0) continue;
                if (take[k]) {
                    active[k]->pf_width_held = 0;
                } else {
                    ++active[k]->pf_width_held;
                    ++it_width_holds;
                    width_hold.push_back(active[k].get());
                }
            }
        };
        pick_width_hold();
        int pf_pass = 0;
        for (size_t i = 0; running_.load();) {
            if (i >= active.size()) {
                // End of a pass. INK4060_SCHED_PF_BURST: more passes, for the jobs in prefill only.
                bool more = false;
                if (++pf_pass < pf_passes) {
                    for (const auto& j : active) more = more || is_prefilling(*j);
                }
                if (!more) break;
                i = 0;
                pick_width_hold();
                continue;
            }
            if (rest_only && std::find(fused_set.begin(), fused_set.end(), active[i].get()) != fused_set.end()) {
                ++i;
                continue;
            }
            if (policy_.any()) {
                const ActiveJob* const pj = active[i].get();
                const bool pf = is_prefilling(*pj);
                // A cancelled job is not held by the gate: its end frees its KV blocks and its place.
                if ((pf && !gate_open && !pj->req->cancelled.load()) || (!pf && pf_pass > 0) ||
                    std::find(short_done.begin(), short_done.end(), pj) != short_done.end() ||
                    std::find(width_hold.begin(), width_hold.end(), pj) != width_hold.end()) {
                    ++i;
                    continue;
                }
            }
            // INK4060_MOE_PF_BATCH: this job and the next job of the pass run their prefill chunks as a pair
            // (rules in src/server/prefill_pairing.hpp). Each job gets its one chunk in this pass, as without the
            // switch; only the MoE expert launches of the two chunks are shared.
            if (moe_pf_batch_ && quantum == 1) {
                std::vector<PrefillPeek> peeks;
                peeks.reserve(active.size());
                for (const auto& j : active) {
                    // A job that takes no action in this pass is passed over as a job of the fused round is.
                    const bool no_action =
                        (rest_only && std::find(fused_set.begin(), fused_set.end(), j.get()) != fused_set.end()) ||
                        (policy_.any() && ((pf_pass > 0 && !is_prefilling(*j)) ||
                                           std::find(short_done.begin(), short_done.end(), j.get()) != short_done.end() ||
                                           std::find(width_hold.begin(), width_hold.end(), j.get()) != width_hold.end()));
                    peeks.push_back(peek_prefill(*j, no_action));
                }
                const size_t k = prefill_pair_partner(peeks, i, scfg_.prefill_chunk_tokens, true,
                                                      drafter_ ? drafter_->free_global_blocks() : 0);
                if (k != kNoPrefillPartner) {
                    ActiveJob* const ja = active[i].get();
                    ActiveJob* const jb = active[k].get();
                    // KV blocks for the two chunks together. Idle prefix-cache blocks can move to RAM for a pair; no
                    // job is paused for a pair: without the blocks, job i takes the single-job path below (with its
                    // own headroom rule, as without the switch) and the partner is looked at again at its turn.
                    const size_t need = prefill_need_blks(*ja) + prefill_need_blks(*jb);
                    if (pool_.stats().free_blocks() < need) {
                        const size_t got = pcache_.evict_vram_to_ram(need - pool_.stats().free_blocks(), nullptr);
                        std::lock_guard<std::mutex> mlk(metrics_mu_);
                        ++sched_.headroom_evict_calls;
                        sched_.headroom_evict_blocks += got;
                    }
                    const size_t ia = i, ib = k;
                    if (pool_.stats().free_blocks() >= need) {
                        std::string err_a, err_b;
                        bool ok_a = true, ok_b = true;
                        const Clk::time_point st0 = Clk::now();
                        step_prefill_pair(*ja, *jb, ok_a, err_a, ok_b, err_b);
                        it_prefill_steps += 2;
                        if (pf_pass > 0) it_burst_steps += 2;
                        it_prefill_ms += ms_since(st0);
                        pump_cache_writes(false);
                        int removed = 0;
                        // The higher index first, so that the lower index stays valid.
                        const std::pair<size_t, ActiveJob*> ends[2] = {{ib, jb}, {ia, ja}};
                        for (const auto& e : ends) {
                            const bool ok = (e.second == ja) ? ok_a : ok_b;
                            const std::string& er = (e.second == ja) ? err_a : err_b;
                            const ActiveJob& j = *e.second;
                            const bool fin = ok && j.prefill_done && !j.resuming_prefill &&
                                             (j.next_token == cfg_.eos_token_id ||
                                              j.timings.completion_tokens >= j.req->max_tokens);
                            if (!ok || fin) {
                                const std::string reason =
                                    !ok ? "error" : ((j.next_token == cfg_.eos_token_id) ? "stop" : "length");
                                finish_and_readmit(e.first, reason, ok ? "" : er);
                                ++removed;
                            }
                        }
                        i = prefill_pair_next_index(ib, removed);
                        continue;
                    }
                } else if (sched_pf_self_now(policy_, decoders_now)) {
                    // INK4060_PF_SELF: no partner job for this job in the pass: its next two chunks as a self pair.
                    ActiveJob* const js = active[i].get();
                    PrefillPeek second;
                    if (peek_prefill_self(*js, peeks[i], second) &&
                        peeks[i].dspark_blocks + second.dspark_blocks <= (drafter_ ? drafter_->free_global_blocks() : 0)) {
                        // KV blocks for the two chunks together, by the rule of a pair of two jobs.
                        const int end2 = js->seq.num_tokens + peeks[i].rows + second.rows;
                        const size_t tot = static_cast<size_t>((end2 + kKvBlockTokens - 1) / kKvBlockTokens);
                        const size_t need = (tot > js->seq.global_blocks.size()) ? (tot - js->seq.global_blocks.size()) : 0;
                        if (pool_.stats().free_blocks() < need) {
                            const size_t got = pcache_.evict_vram_to_ram(need - pool_.stats().free_blocks(), nullptr);
                            std::lock_guard<std::mutex> mlk(metrics_mu_);
                            ++sched_.headroom_evict_calls;
                            sched_.headroom_evict_blocks += got;
                        }
                        if (pool_.stats().free_blocks() >= need) {
                            std::string err_s;
                            const Clk::time_point st0 = Clk::now();
                            const bool ok_s = step_prefill_self_pair(*js, second, err_s);
                            it_prefill_steps += 2;
                            if (pf_pass > 0) it_burst_steps += 2;
                            it_prefill_ms += ms_since(st0);
                            pump_cache_writes(false);
                            if (!ok_s) finish_and_readmit(i, "error", err_s);
                            else ++i;
                            continue;
                        }
                    }
                }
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
                    need_blks = prefill_need_blks(job);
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
                    ok = step_prefill(cur_job, err);
                    ++it_prefill_steps;
                    if (pf_pass > 0) ++it_burst_steps;
                    it_prefill_ms += ms_since(st0);
                    pump_cache_writes(false);
                    if (ok && cur_job.prefill_done && !cur_job.resuming_prefill &&
                        (cur_job.next_token == cfg_.eos_token_id ||
                         cur_job.timings.completion_tokens >= cur_job.req->max_tokens)) {
                        finished = true;
                        finish_reason = (cur_job.next_token == cfg_.eos_token_id) ? "stop" : "length";
                    }
                } else {
                    const int ct0 = cur_job.timings.completion_tokens;
                    ok = step_decode(cur_job, finished, finish_reason, err);
                    ++it_single_steps;
                    if (cur_job.timings.completion_tokens > ct0) it_single_tokens += static_cast<uint64_t>(cur_job.timings.completion_tokens - ct0);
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

    if (restoring_job_) {
        restore_runner_.abort_and_wait();
        finish_job(*restoring_job_, "error", "server_shutting_down");
        restoring_job_.reset();
    }
    for (auto& j : admit_batch_) finish_job(*j, "error", "server_shutting_down");
    admit_batch_.clear();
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

        configure_client_socket(static_cast<intptr_t>(cs), kClientRecvTimeoutMs, kClientSendTimeoutMs);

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
        << ",\"vram_physical_free_mib\":" << m.gpu_mem.physical_free_mib
        << ",\"vram_physical_used_mib\":" << m.gpu_mem.physical_used_mib
        << ",\"vram_physical_total_mib\":" << m.gpu_mem.physical_total_mib
        << ",\"gpu_process_dedicated_mib\":" << m.gpu_mem.process_dedicated_mib
        << ",\"gpu_process_dedicated_budget_mib\":" << m.gpu_mem.process_dedicated_budget_mib
        << ",\"gpu_process_shared_mib\":" << m.gpu_mem.process_shared_mib
        << ",\"vram_config\":" << vram_config_json(sc.vram)
        << ",\"admit_warmup\":" << (m.admit_warmup_enabled ? "true" : "false")
        << ",\"admit_warmup_starts\":" << m.admit_warmup_starts
        << ",\"stream_client_disconnects\":" << client_disconnects_.load()
        << ",\"gpu_util_pct\":" << m.gpu_util_pct
        << ",\"mem_util_pct\":" << m.mem_util_pct
        << ",\"gpu_temp_c\":" << m.gpu_temp_c
        << ",\"gpu_power_w\":" << m.gpu_power_w
        << ",\"gpu_power_limit_w\":" << m.gpu_power_limit_w
        << ",\"gpu_clock_sm_mhz\":" << m.gpu_clock_sm_mhz
        << ",\"gpu_clock_mem_mhz\":" << m.gpu_clock_mem_mhz
        << ",\"gpu_load_samples\":" << m.gpu_load_samples
        << ",\"gpu_load_clock_sm_mhz\":" << m.gpu_load_clock_sm_mhz
        << ",\"gpu_load_clock_mem_mhz\":" << m.gpu_load_clock_mem_mhz
        << ",\"gpu_load_power_w\":" << m.gpu_load_power_w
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
    std::string launch_counter_lines;   // every fast-path launch counter (engine/launch_counters.hpp)
    for (const LaunchCounter& c : launch_counters()) {
        launch_counter_lines += std::string("ink4060_") + c.name + "_" + c.unit + "_total " + std::to_string(c.value) + "\n";
    }
    std::ostringstream oss;
    oss << "# ink4060 RTX 4060 Ti / 5060 Ti 16 GB Native C++20 Engine Metrics\n"
        << "ink4060_requests_total " << m.total_requests << "\n"
        << "ink4060_requests_completed " << m.completed_requests << "\n"
        << "ink4060_requests_failed " << m.failed_requests << "\n"
        << "ink4060_active_requests " << m.active_requests << "\n"
        << "ink4060_max_active_requests " << scheduler_.max_active_requests() << "\n"
        << "ink4060_queued_requests " << m.queued_requests << "\n"
        << "ink4060_stream_slow_client_cancels_total " << slow_client_cancels_.load() << "\n"
        << "ink4060_stream_client_disconnects_total " << client_disconnects_.load() << "\n"
        << "ink4060_admit_warmup_starts_total " << m.admit_warmup_starts << "\n"
        << "ink4060_admit_warmup_kernels_total " << m.admit_warmup_kernels << "\n"
        << "ink4060_context_pool_active_tokens " << m.active_context_tokens << "\n"
        << "ink4060_context_pool_max_tokens " << m.max_context_tokens << "\n"
        << "ink4060_kv_vram_blocks_used " << m.kv_stats.used_vram_blocks << "\n"
        << "ink4060_kv_vram_blocks_total " << m.kv_stats.total_vram_blocks << "\n"
        << "ink4060_kv_host_blocks_used " << m.kv_stats.used_host_blocks << "\n"
        << "ink4060_kv_host_blocks_total " << m.kv_stats.total_host_blocks << "\n"
        << "ink4060_sched_fused_tokens_total " << m.sched.multi_decode_tokens_fused << "\n"
        << "ink4060_sched_single_tokens_multi_total " << m.sched.multi_decode_tokens_single << "\n"
        << "ink4060_sched_single_decode_steps_total " << m.sched.single_decode_steps << "\n"
        << "ink4060_sched_single_decode_steps_multi_total " << m.sched.single_decode_steps_multi << "\n"
        << "ink4060_sched_rr_reason_prefill_total " << m.sched.rr_reason_prefill << "\n"
        << "ink4060_sched_rr_reason_ineligible_total " << m.sched.rr_reason_ineligible << "\n"
        << "ink4060_sched_rr_reason_blocks_total " << m.sched.rr_reason_blocks << "\n"
        << "ink4060_sched_rr_reason_width_total " << m.sched.rr_reason_width << "\n"
        << "ink4060_sched_rr_prefill_no_decoder_total " << m.sched.rr_prefill_no_decoder << "\n"
        << "ink4060_sched_jobs_no_fused_total " << m.sched.jobs_no_fused << "\n"
        << "ink4060_sched_fused_evict_blocks_total " << m.sched.fused_evict_blocks << "\n"
        << "ink4060_sched_headroom_evict_blocks_total " << m.sched.headroom_evict_blocks << "\n"
        << "ink4060_sched_victim_pauses_total " << m.sched.victim_pauses << "\n"
        << "ink4060_sched_prefill_pair_steps_total " << m.sched.prefill_pair_steps << "\n"
        << "ink4060_sched_prefill_pair_fallbacks_total " << m.sched.prefill_pair_fallbacks << "\n"
        << "ink4060_sched_prefill_self_pair_steps_total " << m.sched.prefill_self_pair_steps << "\n"
        << "ink4060_sched_async_restores_total " << m.sched.async_restores << "\n"
        << "ink4060_sched_restore_sync_fallbacks_total " << m.sched.restore_sync_fallbacks << "\n"
        << "ink4060_sched_restore_preempts_total " << m.sched.restore_preempts << "\n"
        << "ink4060_sched_gate_holds_total " << m.sched.gate_holds << "\n"
        << "ink4060_sched_short_first_steps_total " << m.sched.short_first_steps << "\n"
        << "ink4060_sched_pf_burst_steps_total " << m.sched.pf_burst_steps << "\n"
        << "ink4060_sched_pf_width_holds_total " << m.sched.pf_width_holds << "\n"
        << "ink4060_sched_queue_gate_holds_total " << m.sched.queue_gate_holds << "\n"
        << "ink4060_sched_graph_captures_total " << m.sched.graph_captures << "\n"
        << launch_counter_lines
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
        << draft_depth_metrics(m.dspark_stats.hist)
        << "ink4060_spec_depth " << ModelRunner::spec_depth_env() << "\n"
        << "ink4060_spec_deep_rounds_total " << ModelRunner::spec_deep_rounds() << "\n"
        << "ink4060_spec_split_launches_total " << ModelRunner::spec_split_launches() << "\n"
        << spec_small_metrics(dspark_spec_counters().small_mode, dspark_spec_counters().small_deep2, dspark_spec_counters().small_deep3,
                              dspark_spec_counters().small_switches)
        << conf_rule_metrics(dspark_spec_counters().conf_flags, dspark_spec_counters().conf_steps, dspark_spec_counters().conf_cut,
                             dspark_spec_counters().conf_fused_streams, dspark_spec_counters().conf_fused_cut)
        << spec_cache_metrics(m.dspark_stats)
        << "ink4060_attn_tc_ntile_mask " << attn_tc_ntile_mask() << "\n"
        << "ink4060_attn_tc_ntile_selfcheck " << attn_tc_ntile_selfcheck_state() << "\n"
        << "ink4060_last_total_decode_tps " << m.last_decode_tps << "\n"
        << "ink4060_last_stream_decode_tps " << m.last_stream_decode_tps << "\n"
        << "ink4060_last_decode_ways " << m.last_decode_ways << "\n"
        << "ink4060_vram_used_mib " << m.vram_used_mib << "\n"
        << "ink4060_vram_total_mib " << m.vram_total_mib << "\n"
        << "ink4060_vram_physical_free_mib " << m.gpu_mem.physical_free_mib << "\n"
        << "ink4060_gpu_process_dedicated_mib " << m.gpu_mem.process_dedicated_mib << "\n"
        << "ink4060_gpu_process_shared_mib " << m.gpu_mem.process_shared_mib << "\n"
        << "ink4060_gpu_utilization_percent " << m.gpu_util_pct << "\n"
        << "ink4060_gpu_memory_utilization_percent " << m.mem_util_pct << "\n"
        << "ink4060_gpu_temperature_celsius " << m.gpu_temp_c << "\n"
        << "ink4060_gpu_power_watts " << m.gpu_power_w << "\n"
        << "ink4060_gpu_power_limit_watts " << m.gpu_power_limit_w << "\n"
        << "ink4060_gpu_clock_sm_mhz " << m.gpu_clock_sm_mhz << "\n"
        << "ink4060_gpu_clock_mem_mhz " << m.gpu_clock_mem_mhz << "\n"
        << "ink4060_gpu_load_samples_total " << m.gpu_load_samples << "\n"
        << "ink4060_gpu_load_clock_sm_mhz " << m.gpu_load_clock_sm_mhz << "\n"
        << "ink4060_gpu_load_clock_mem_mhz " << m.gpu_load_clock_mem_mhz << "\n";
    send_http_text(static_cast<SockType>(sock), 200, "OK", oss.str(), keep_alive);
}

// =============================================================================
// OpenAI POST /v1/chat/completions & POST /v1/completions
// =============================================================================
void HttpServer::note_stream_end(uint64_t req_id, StreamEnd how, bool is_stream, double seconds) {
    if (how == StreamEnd::Completed) return;
    const uint64_t n = client_disconnects_.fetch_add(1) + 1;
    std::printf("[CONN] request %llu lost its client after %.1f s: %s (%s response, %llu since start)\n",
                static_cast<unsigned long long>(req_id), seconds, stream_end_name(how),
                is_stream ? "stream" : "one-part", static_cast<unsigned long long>(n));
    std::fflush(stdout);
}

bool HttpServer::handle_chat_or_completion(intptr_t sock, const HttpRequest& hreq, bool is_chat) {
    SockType s = static_cast<SockType>(sock);
    const bool keep_alive = hreq.keep_alive;
    scheduler_.admit_warmup_kick();   // the GPU clock ramps while this thread parses and tokenises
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
        StreamOutbox out{kStreamOutboxMaxBytes};  // response bytes for the connection thread; closed = request done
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
            auto send_chat_delta = [sync, use_chunked_sse, req_id_str, created_ts, model_id_escaped](const std::string& delta_obj) {
                if (sync->disconnected.load()) return;
                std::ostringstream oss;
                oss << "data: {\"id\":\"" << req_id_str << "\",\"object\":\"chat.completion.chunk\","
                    << "\"created\":" << created_ts << ",\"model\":\"" << model_id_escaped << "\","
                    << "\"choices\":[{\"index\":0,\"delta\":" << delta_obj << ",\"finish_reason\":null}]}\n\n";
                if (!sync->out.push(sse_frame(use_chunked_sse, oss.str()))) {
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

    // The callback runs on the scheduler thread. It makes no socket call: stream bytes go to sync->out and the
    // connection thread (below) sends them.
    req->on_event = [sync, is_stream, is_chat, use_chunked_sse, include_stream_usage,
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
                    if (!sync->out.push(sse_frame(use_chunked_sse, oss.str()))) {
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
                        if (!sync->out.push(sse_frame(use_chunked_sse, err_sse) + sse_end_frame(use_chunked_sse))) {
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
                        if (!sync->out.push(sse_frame(use_chunked_sse, oss.str()) + sse_end_frame(use_chunked_sse))) {
                            sync->disconnected.store(true);
                        }
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(sync->mu);
                    sync->final_reason = eff_reason;
                    sync->final_error = error;
                    sync->final_timings = timings;
                }
                sync->out.close();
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
                {
                    std::lock_guard<std::mutex> lk(sync->mu);
                    sync->final_reason = eff_reason;
                    sync->final_error = error;
                    sync->final_timings = timings;
                }
                sync->out.close();
            }
            return true;
        }
    };

    const auto pump_t0 = std::chrono::steady_clock::now();
    scheduler_.enqueue(req);

    // Send the stream bytes and poll the client socket every 50ms (immediate GPU cancellation on disconnect),
    // until the request is done.
    StreamEnd stream_end = StreamEnd::Completed;
    if (pump_stream(sock, sync->out, sync->disconnected, req->cancelled, &stream_end)) slow_client_cancels_.fetch_add(1);
    scheduler_.trace_event(req->id, "http", stream_end == StreamEnd::Completed ? 1 : 0, 0,
                           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pump_t0).count());
    note_stream_end(req->id, stream_end, is_stream,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - pump_t0).count());
    if (sync->final_timings.completion_tokens > 0) scheduler_.sample_gpu_under_load();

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

    if (!count_tokens_only) scheduler_.admit_warmup_kick();   // as in handle_chat_or_completion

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
        StreamOutbox out{kStreamOutboxMaxBytes};  // response bytes for the connection thread; closed = request done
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

        auto send_ev = [sync, use_chunked_sse](const std::string& ev_name, const std::string& data_json) {
            if (sync->disconnected.load()) return;
            std::string frame = "event: " + ev_name + "\ndata: " + data_json + "\n\n";
            if (!sync->out.push(sse_frame(use_chunked_sse, frame))) sync->disconnected.store(true);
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

        // The callback runs on the scheduler thread and makes no socket call (see sync->out).
        req->on_event = [sync, use_chunked_sse, ensure_msg_start, close_open_block, send_ev,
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
                        if (!sync->out.push(sse_end_frame(use_chunked_sse))) sync->disconnected.store(true);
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
                        if (!sync->out.push(sse_end_frame(use_chunked_sse))) sync->disconnected.store(true);
                        sync->final_reason = stop_r;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(sync->mu);
                    sync->final_error = error;
                    sync->final_timings = timings;
                }
                sync->out.close();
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
                {
                    std::lock_guard<std::mutex> lk(sync->mu);
                    sync->final_reason = map_stop_reason(
                        finish_reason, !sync->parser.tool_calls().empty(), timings.matched_stop_sequence);
                    sync->final_error = error;
                    sync->final_timings = timings;
                }
                sync->out.close();
            }
            return true;
        };
    }

    const auto pump_t0 = std::chrono::steady_clock::now();
    scheduler_.enqueue(req);

    StreamEnd stream_end = StreamEnd::Completed;
    if (pump_stream(sock, sync->out, sync->disconnected, req->cancelled, &stream_end)) slow_client_cancels_.fetch_add(1);
    scheduler_.trace_event(req->id, "http", stream_end == StreamEnd::Completed ? 1 : 0, 0,
                           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pump_t0).count());
    note_stream_end(req->id, stream_end, is_stream,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - pump_t0).count());
    if (sync->final_timings.completion_tokens > 0) scheduler_.sample_gpu_under_load();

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
