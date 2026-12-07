#include "server/stream_socket.hpp"

#include <algorithm>
#include <chrono>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <mstcpip.h>
using SockType = SOCKET;
static bool sock_would_block() {
    int e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINTR || e == WSAETIMEDOUT;
}
static bool sock_send_timed_out() {
    return WSAGetLastError() == WSAETIMEDOUT;
}
#else
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using SockType = int;
static bool sock_would_block() {
    return errno == EWOULDBLOCK || errno == EAGAIN || errno == EINTR;
}
static bool sock_send_timed_out() {
    return errno == EWOULDBLOCK || errno == EAGAIN;
}
#endif

namespace ink4060 {

namespace {

void set_sock_timeout_ms(SockType s, int optname, int ms) {
#if defined(_WIN32)
    DWORD tv = static_cast<DWORD>(ms);
    setsockopt(s, SOL_SOCKET, optname, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
    struct timeval tv{};
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    setsockopt(s, SOL_SOCKET, optname, &tv, sizeof(tv));
#endif
}

}  // namespace

void configure_client_socket(intptr_t sock, int recv_timeout_ms, int send_timeout_ms) {
    const SockType s = static_cast<SockType>(sock);
    int nodelay = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
    set_sock_timeout_ms(s, SO_RCVTIMEO, recv_timeout_ms);
    set_sock_timeout_ms(s, SO_SNDTIMEO, send_timeout_ms);
    (void)set_client_keepalive(sock, kClientKeepaliveIdleMs, kClientKeepaliveIntervalMs, kClientKeepaliveProbes);
}

bool set_client_keepalive(intptr_t sock, int idle_ms, int interval_ms, int probes) {
    const SockType s = static_cast<SockType>(sock);
#if defined(_WIN32)
    // SIO_KEEPALIVE_VALS turns keepalive on and sets both times; the probe count is fixed at 10 by the system.
    (void)probes;
    tcp_keepalive ka{};
    ka.onoff = 1;
    ka.keepalivetime = static_cast<ULONG>(idle_ms);
    ka.keepaliveinterval = static_cast<ULONG>(interval_ms);
    DWORD got = 0;
    return WSAIoctl(s, SIO_KEEPALIVE_VALS, &ka, sizeof(ka), nullptr, 0, &got, nullptr, nullptr) == 0;
#else
    int on = 1;
    bool ok = setsockopt(s, SOL_SOCKET, SO_KEEPALIVE, &on, sizeof(on)) == 0;
    int idle_s = std::max(1, idle_ms / 1000), intvl_s = std::max(1, interval_ms / 1000);
#if defined(TCP_KEEPIDLE)
    ok = (setsockopt(s, IPPROTO_TCP, TCP_KEEPIDLE, &idle_s, sizeof(idle_s)) == 0) && ok;
#elif defined(TCP_KEEPALIVE)
    ok = (setsockopt(s, IPPROTO_TCP, TCP_KEEPALIVE, &idle_s, sizeof(idle_s)) == 0) && ok;
#endif
    ok = (setsockopt(s, IPPROTO_TCP, TCP_KEEPINTVL, &intvl_s, sizeof(intvl_s)) == 0) && ok;
    ok = (setsockopt(s, IPPROTO_TCP, TCP_KEEPCNT, &probes, sizeof(probes)) == 0) && ok;
    return ok;
#endif
}

const char* stream_end_name(StreamEnd e) {
    switch (e) {
        case StreamEnd::Completed: return "completed";
        case StreamEnd::ClientClosed: return "client_closed";
        case StreamEnd::SendFailed: return "send_failed";
        case StreamEnd::SendTimedOut: return "send_timeout";
        case StreamEnd::OutboxFull: return "outbox_full";
    }
    return "unknown";
}

SendStatus send_all_status(intptr_t sock, const char* data, size_t len) {
    const SockType s = static_cast<SockType>(sock);
    size_t sent = 0;
    while (sent < len) {
        const size_t chunk = std::min<size_t>(len - sent, kSendChunkBytes);
#if defined(_WIN32)
        int n = send(s, data + sent, static_cast<int>(chunk), 0);
#else
        ssize_t n = ::send(s, data + sent, chunk, 0);
#endif
        if (n <= 0) return (n < 0 && sock_send_timed_out()) ? SendStatus::TimedOut : SendStatus::Failed;
        sent += static_cast<size_t>(n);
    }
    return SendStatus::Ok;
}

bool is_client_socket_disconnected(intptr_t sock) {
    const SockType s = static_cast<SockType>(sock);
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(s, &rfds);
    struct timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 0;
#if defined(_WIN32)
    int sel = select(0, &rfds, nullptr, nullptr, &tv);
#else
    int sel = select(s + 1, &rfds, nullptr, nullptr, &tv);
#endif
    if (sel <= 0) return false;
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

bool pump_stream(intptr_t sock, StreamOutbox& out, std::atomic<bool>& disconnected,
                 std::atomic<bool>& cancel_request, StreamEnd* end) {
    bool send_timed_out = false;
    StreamEnd how = StreamEnd::Completed;
    auto drop = [&]() {
        disconnected.store(true);
        cancel_request.store(true);
        return false;
    };
    (void)out.drain(
        [&](const char* data, size_t len) {
            const SendStatus st = send_all_status(sock, data, len);
            if (st == SendStatus::Ok) return true;
            send_timed_out = (st == SendStatus::TimedOut);
            how = send_timed_out ? StreamEnd::SendTimedOut : StreamEnd::SendFailed;
            return drop();
        },
        [&]() {
            if (!is_client_socket_disconnected(sock)) return true;
            how = StreamEnd::ClientClosed;
            return drop();
        },
        std::chrono::milliseconds(50));
    if (out.overflowed()) {
        // The full outbox is the cause, also when a waiting send() timed out after it.
        disconnected.store(true);
        how = StreamEnd::OutboxFull;
    }
    if (end) *end = how;
    return out.overflowed() || send_timed_out;
}

}  // namespace ink4060
