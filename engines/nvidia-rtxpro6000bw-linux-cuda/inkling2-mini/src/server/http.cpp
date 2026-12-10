#include "server/http.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0  // macOS: SO_NOSIGPIPE is set on the socket instead
#endif

namespace mx {

namespace {
constexpr int kRecvTimeoutMs = 30000;
constexpr int kSendTimeoutMs = 30000;
constexpr size_t kMaxHeadBytes = 64 * 1024;

void set_timeout(int fd, int opt, int ms) {
    timeval tv{};
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, opt, &tv, sizeof(tv));
}
std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r')) --e;
    return s.substr(b, e - b);
}
}  // namespace

const char* http_reason(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "Status";
    }
}

bool parse_http_head(const std::string& head, HttpRequest& r) {
    size_t eol = head.find("\r\n");
    const std::string line = head.substr(0, eol);
    const size_t s1 = line.find(' ');
    const size_t s2 = s1 == std::string::npos ? std::string::npos : line.find(' ', s1 + 1);
    if (s1 == std::string::npos || s2 == std::string::npos || line.compare(s2 + 1, 5, "HTTP/") != 0) return false;
    r.method = line.substr(0, s1);
    const std::string target = line.substr(s1 + 1, s2 - s1 - 1);
    const size_t q = target.find('?');
    r.target = target.substr(0, q);
    r.query = q == std::string::npos ? "" : target.substr(q + 1);
    if (r.method.empty() || r.target.empty() || r.target[0] != '/') return false;
    r.headers.clear();
    while (eol != std::string::npos) {
        const size_t st = eol + 2;
        eol = head.find("\r\n", st);
        const std::string h = head.substr(st, eol == std::string::npos ? std::string::npos : eol - st);
        if (h.empty()) continue;
        const size_t c = h.find(':');
        if (c == std::string::npos || c == 0) return false;
        r.headers[lower(trim(h.substr(0, c)))] = trim(h.substr(c + 1));
    }
    return true;
}

bool HttpConn::send_all(const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd_, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool HttpConn::peer_closed() const {
    pollfd p{};
    p.fd = fd_;
    p.events = POLLIN;
    const int r = ::poll(&p, 1, 0);
    if (r <= 0) return false;
    if (p.revents & (POLLERR | POLLNVAL)) return true;
    char b = 0;
    const ssize_t n = ::recv(fd_, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0) return !(errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR);
    return false;  // data (a pipelined request): not closed
}

bool HttpConn::respond(int status, const std::string& content_type, const std::string& body) {
    std::string h = "HTTP/1.1 " + std::to_string(status) + " " + http_reason(status) + "\r\n";
    h += "Content-Type: " + content_type + "\r\n";
    h += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    h += "Connection: close\r\n\r\n";
    return send_all(h) && send_all(body);
}

bool pump_outbox(HttpConn& c, StreamOutbox& out, std::atomic<bool>& cancel, int poll_ms) {
    auto gone = [&]() {
        cancel.store(true);
        return false;
    };
    return out.drain([&](const char* d, size_t n) { return c.send_all(d, n) ? true : gone(); },
                     [&]() { return c.peer_closed() ? gone() : true; }, std::chrono::milliseconds(poll_ms));
}

HttpServer::~HttpServer() { stop(); }

void HttpServer::start(const std::string& host, int port) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
    addrinfo* res = nullptr;
    const std::string ps = std::to_string(port);
    if (getaddrinfo(host.c_str(), ps.c_str(), &hints, &res) != 0 || !res) throw std::runtime_error("cannot resolve " + host);
    int fd = -1;
    for (addrinfo* a = res; a; a = a->ai_next) {
        fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) continue;
        int on = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
        if (::bind(fd, a->ai_addr, a->ai_addrlen) == 0 && ::listen(fd, 256) == 0) break;
        ::close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) throw std::runtime_error("cannot bind " + host + ":" + ps);
    sockaddr_storage ss{};
    socklen_t sl = sizeof(ss);
    getsockname(fd, reinterpret_cast<sockaddr*>(&ss), &sl);
    port_ = ss.ss_family == AF_INET6 ? ntohs(reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port)
                                     : ntohs(reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
    listen_fd_ = fd;
    stopping_ = false;
    accept_th_ = std::thread([this]() {
        while (!stopping_) {
            pollfd p{};
            p.fd = listen_fd_;
            p.events = POLLIN;
            if (::poll(&p, 1, 100) <= 0) continue;
            const int cfd = ::accept(listen_fd_, nullptr, nullptr);
            if (cfd < 0) continue;
            ++conns_;
            ++live_;
            std::thread([this, cfd]() {
                serve(cfd);
                ::close(cfd);
                --live_;
            }).detach();
        }
    });
}

void HttpServer::stop() {
    if (listen_fd_ < 0) return;
    stopping_ = true;
    if (accept_th_.joinable()) accept_th_.join();
    ::close(listen_fd_);
    listen_fd_ = -1;
    // Connection threads end when their requests end (the owner stops the scheduler first, which ends them).
    for (int i = 0; i < 500 && live_.load() > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

void HttpServer::serve(int fd) {
    int on = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
#endif
    set_timeout(fd, SO_RCVTIMEO, kRecvTimeoutMs);
    set_timeout(fd, SO_SNDTIMEO, kSendTimeoutMs);
    HttpConn conn(fd);
    std::string buf;
    size_t head_end = std::string::npos;
    char tmp[16384];
    while ((head_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > kMaxHeadBytes) { ++bad_; conn.respond(413, "text/plain", "head too large\n"); return; }
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return;
        buf.append(tmp, static_cast<size_t>(n));
    }
    HttpRequest req;
    if (!parse_http_head(buf.substr(0, head_end), req)) {
        ++bad_;
        conn.respond(400, "text/plain", "malformed request\n");
        return;
    }
    size_t want = 0;
    auto cl = req.headers.find("content-length");
    if (cl != req.headers.end()) {
        char* e = nullptr;
        const unsigned long long v = std::strtoull(cl->second.c_str(), &e, 10);
        if (e == cl->second.c_str() || *e != '\0') { ++bad_; conn.respond(400, "text/plain", "bad content-length\n"); return; }
        if (v > max_body_bytes) { ++bad_; conn.respond(413, "text/plain", "body too large\n"); return; }
        want = static_cast<size_t>(v);
    } else if (req.headers.count("transfer-encoding")) {
        ++bad_;
        conn.respond(400, "text/plain", "chunked request bodies are not supported\n");
        return;
    }
    req.body = buf.substr(head_end + 4);
    while (req.body.size() < want) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return;
        req.body.append(tmp, static_cast<size_t>(n));
    }
    req.body.resize(want);
    try {
        handler_(req, conn);
    } catch (const std::exception& e) {
        conn.respond(500, "text/plain", std::string("internal error: ") + e.what() + "\n");
    }
}

}  // namespace mx
