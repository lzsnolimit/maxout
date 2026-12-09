// Minimal HTTP/1.1 server on POSIX sockets (Linux and macOS): one accept thread, one thread per connection,
// one request per connection (the response has "Connection: close"). Bodies need Content-Length (no chunked
// request bodies). The handler writes the response itself, so a streamed response can stay open.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <thread>

#include "server/stream_outbox.hpp"

namespace mx {

struct HttpRequest {
    std::string method;
    std::string target;   // path without the query
    std::string query;
    std::map<std::string, std::string> headers;  // lower-case names
    std::string body;
};

// Parses the request head (up to and without the empty line). false: malformed.
bool parse_http_head(const std::string& head, HttpRequest& r);

class HttpConn {
public:
    explicit HttpConn(int fd) : fd_(fd) {}
    int fd() const { return fd_; }
    bool send_all(const char* data, size_t len);
    bool send_all(const std::string& s) { return send_all(s.data(), s.size()); }
    bool peer_closed() const;   // non-blocking check: the client has closed or the socket has an error
    // Complete response with a body.
    bool respond(int status, const std::string& content_type, const std::string& body);

private:
    int fd_;
};

const char* http_reason(int status);

// Sends the bytes of `out` until the producer closes it; checks the client every `poll_ms`. When the client goes
// away or a send fails, it sets `cancel` at once (so the producer ends the request and closes the outbox) and
// returns false after the close.
bool pump_outbox(HttpConn& c, StreamOutbox& out, std::atomic<bool>& cancel, int poll_ms = 50);

class HttpServer {
public:
    using Handler = std::function<void(HttpRequest&, HttpConn&)>;
    explicit HttpServer(Handler h) : handler_(std::move(h)) {}
    ~HttpServer();
    // Binds host:port (port 0: the system picks one) and starts the accept thread. Throws on failure.
    void start(const std::string& host, int port);
    int port() const { return port_; }
    void stop();
    int64_t connections() const { return conns_.load(); }
    int64_t bad_requests() const { return bad_.load(); }
    size_t max_body_bytes = 64u * 1024u * 1024u;

private:
    void serve(int fd);
    Handler handler_;
    int listen_fd_ = -1;
    int port_ = 0;
    std::atomic<bool> stopping_{false};
    std::atomic<int64_t> conns_{0}, bad_{0}, live_{0};
    std::thread accept_th_;
};

}  // namespace mx
