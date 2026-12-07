#include "server/stream_socket.hpp"

#include <algorithm>
#include <chrono>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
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
                 std::atomic<bool>& cancel_request) {
    bool send_timed_out = false;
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
            return drop();
        },
        [&]() { return is_client_socket_disconnected(sock) ? drop() : true; },
        std::chrono::milliseconds(50));
    if (out.overflowed()) disconnected.store(true);
    return out.overflowed() || send_timed_out;
}

}  // namespace ink4060
