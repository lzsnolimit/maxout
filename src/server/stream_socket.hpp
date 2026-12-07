#pragma once

#include "server/stream_outbox.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace ink4060 {

// Limits that keep a slow or dead client from holding server resources without end.
// A client socket has a send timeout: a send() call that the client does not take within this time fails and
// the connection is closed. Data is sent in chunks of kSendChunkBytes, so the limit is "one chunk in 30 s" on
// Windows (a blocking send returns when the full chunk is taken) and "no byte in 30 s" on POSIX (send returns
// with a part). The bytes of a response stream wait in a StreamOutbox of at most kStreamOutboxMaxBytes; a stream
// whose client is that far behind is cancelled.
constexpr int kClientRecvTimeoutMs = 30000;  // 30s idle keep-alive timeout
constexpr int kClientSendTimeoutMs = 30000;
constexpr size_t kSendChunkBytes = 64 * 1024;
constexpr size_t kStreamOutboxMaxBytes = 4ULL * 1024ULL * 1024ULL;
// TCP keepalive of a client connection: first probe after 60 s without traffic, then one probe each 15 s; the
// connection is ended after 10 probes without an answer (Windows: fixed count; POSIX: set to 10). The probe
// phase alone is 150 s, so a connection lives through a network drop of up to 150 s at any moment (drops of
// 45..130 s were seen on the host). A client whose path is gone for good is seen after 150..210 s. Without
// keepalive it was seen only when the server sent data, so a request in a long prefill or restore kept its slot.
constexpr int kClientKeepaliveIdleMs = 60000;
constexpr int kClientKeepaliveIntervalMs = 15000;
constexpr int kClientKeepaliveProbes = 10;

enum class SendStatus { Ok = 0, Failed = 1, TimedOut = 2 };

// How the connection thread of one request ended. Completed: the scheduler closed the outbox and all bytes went
// out. The other values are a connection that died while the request ran.
enum class StreamEnd { Completed = 0, ClientClosed = 1, SendFailed = 2, SendTimedOut = 3, OutboxFull = 4 };
const char* stream_end_name(StreamEnd e);

// Options of a client connection: TCP_NODELAY, receive timeout, send timeout and TCP keepalive (constants
// above). `sock` is the native socket.
void configure_client_socket(intptr_t sock, int recv_timeout_ms, int send_timeout_ms);

// Turns TCP keepalive on with the given idle time and probe interval. false when the socket refuses an option.
bool set_client_keepalive(intptr_t sock, int idle_ms, int interval_ms, int probes);

// Blocking write of all bytes, in chunks of kSendChunkBytes. TimedOut: a send() call ended with the send
// timeout of the socket.
SendStatus send_all_status(intptr_t sock, const char* data, size_t len);

// true when the client has closed the connection or the socket has an error. It does not block.
bool is_client_socket_disconnected(intptr_t sock);

// Connection-thread loop of one request: sends the bytes of `out` to the socket and looks every 50 ms for a
// closed client, until the scheduler closes `out`. On a send failure, a send timeout or a closed client it sets
// `disconnected` and `cancel_request` (the scheduler then cancels the request and frees its slot and KV).
// Returns true when the request was cancelled because of a slow client: send timeout or full outbox.
// `end` (optional) gets the way the stream ended.
bool pump_stream(intptr_t sock, StreamOutbox& out, std::atomic<bool>& disconnected,
                 std::atomic<bool>& cancel_request, StreamEnd* end = nullptr);

}  // namespace ink4060
