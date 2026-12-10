// SSE path: outbox rules (order, close, byte limit, failed consumer), and the service in this process on an
// ephemeral loopback port with the fake engine and the mini tokenizer: SSE framing of a stream, usage, finish
// reasons, stream false, stop strings, cancel on client disconnect, the GET routes and the HTTP errors.
// usage: test_srv_sse DATA_DIR
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "mini_test.hpp"
#include "sched/fake_engine.hpp"
#include "sched/scheduler.hpp"
#include "server/api.hpp"
#include "server/http.hpp"
#include "server/stream_outbox.hpp"

using namespace mx;

namespace {

int connect_local(int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

void send_req(int fd, const std::string& method, const std::string& path, const std::string& body) {
    std::string r = method + " " + path + " HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n";
    r += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    (void)::send(fd, r.data(), r.size(), 0);
}

std::string read_all(int fd) {
    std::string out;
    char b[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, b, sizeof(b), 0);
        if (n <= 0) break;
        out.append(b, static_cast<size_t>(n));
    }
    return out;
}

std::string http(int port, const std::string& method, const std::string& path, const std::string& body = "") {
    const int fd = connect_local(port);
    if (fd < 0) return "";
    send_req(fd, method, path, body);
    std::string r = read_all(fd);
    ::close(fd);
    return r;
}

std::string body_of(const std::string& resp) {
    const size_t p = resp.find("\r\n\r\n");
    return p == std::string::npos ? "" : resp.substr(p + 4);
}

std::vector<Json> sse_events(const std::string& body, bool& framing_ok, bool& done_last) {
    std::vector<Json> ev;
    framing_ok = true;
    done_last = false;
    size_t i = 0;
    while (i < body.size()) {
        const size_t e = body.find("\n\n", i);
        if (e == std::string::npos) { framing_ok = false; break; }
        const std::string frame = body.substr(i, e - i);
        i = e + 2;
        if (frame.rfind("data: ", 0) != 0 || frame.find('\n') != std::string::npos) { framing_ok = false; continue; }
        const std::string payload = frame.substr(6);
        if (payload == "[DONE]") { done_last = (i == body.size()); continue; }
        try {
            ev.push_back(Json::parse(payload));
        } catch (const std::exception&) {
            framing_ok = false;
        }
    }
    return ev;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string data = argc > 1 ? argv[1] : "tests/data";

    // Outbox.
    {
        StreamOutbox o(10);
        CHECK(o.push("abc") && o.push("def"));
        CHECK(!o.push("too long text"));  // limit hit: the stream fails
        CHECK(o.failed() && o.overflowed());
        CHECK(!o.push("x"));
        o.close();
        StreamOutbox p(1000);
        p.push("a");
        p.push("b");
        std::string got;
        std::thread prod([&]() {
            for (int i = 0; i < 50; ++i) p.push(std::to_string(i % 10));
            p.close();
        });
        const bool ok = p.drain([&](const char* d, size_t n) { got.append(d, n); return true; }, []() { return true; },
                                std::chrono::milliseconds(5));
        prod.join();
        CHECK(ok);
        std::string want = "ab";
        for (int i = 0; i < 50; ++i) want += std::to_string(i % 10);
        CHECK(got == want);
        StreamOutbox q(1000);
        q.push("a");
        std::thread prod2([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            q.push("b");
            q.close();
        });
        const bool ok2 = q.drain([](const char*, size_t) { return false; }, []() { return true; }, std::chrono::milliseconds(5));
        prod2.join();
        CHECK(!ok2 && q.failed());
    }

    // Service in this process.
    BpeTokenizer tok;
    CHECK(tok.load_from_file(data + "/mini_tokenizer.json"));
    FakeEngineConfig fc;
    fc.slots = 4;
    fc.script = {200001, 200008, 'h', 'm', 200010, 200001, 200004};
    fc.text_ids = {'a', 'b', ' ', 'c'};
    fc.round_us = 500;
    FakeEngine eng(fc);
    CountingKvPool pool(1000000);
    SchedConfig sc;
    sc.max_streams = 4;
    Scheduler sched(sc, eng, pool);
    ApiConfig ac;
    ac.model_id = "test-model";
    ac.max_context = 1000000;
    ApiServer api(ac, tok, sched);
    HttpServer srv([&](HttpRequest& r, HttpConn& c) { api.handle(r, c); });
    sched.start();
    srv.start("127.0.0.1", 0);
    const int port = srv.port();
    CHECK(port > 0);

    // Stream true with usage.
    {
        const std::string r = http(port, "POST", "/v1/chat/completions",
                                   "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"max_tokens\":20,"
                                   "\"stream_options\":{\"include_usage\":true}}");
        CHECK(r.rfind("HTTP/1.1 200", 0) == 0);
        CHECK(r.find("Content-Type: text/event-stream") != std::string::npos);
        bool framing = false, done_last = false;
        const auto ev = sse_events(body_of(r), framing, done_last);
        CHECK(framing && done_last);
        CHECK(ev.size() >= 4);
        std::string content, reasoning, finish;
        int64_t usage_ct = -1, usage_pt = -1;
        for (const Json& e : ev) {
            CHECK(e.get("id") && e.get("model")->str() == "test-model");
            if (const Json* u = e.get("usage")) {
                usage_ct = u->get("completion_tokens")->as_int();
                usage_pt = u->get("prompt_tokens")->as_int();
                continue;
            }
            const Json& ch = e.get("choices")->items()[0];
            const Json& d = *ch.get("delta");
            if (const Json* c = d.get("content")) content += c->str();
            if (const Json* rc = d.get("reasoning_content")) reasoning += rc->str();
            if (!ch.get("finish_reason")->is_null()) finish = ch.get("finish_reason")->str();
        }
        CHECK(ev.front().get("choices")->items()[0].get("delta")->get("role")->str() == "assistant");
        CHECK(reasoning == "hm");
        CHECK(content.size() == 20 - 7);
        CHECK(finish == "length");
        CHECK(usage_ct == 20 && usage_pt > 10);
        CHECK(ev.back().get("usage") != nullptr);
    }
    // Stream false; stop string ends with "stop"; eos ends with "stop" unless ignore_eos.
    {
        const std::string r = http(port, "POST", "/v1/chat/completions",
                                   "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":12}");
        CHECK(r.rfind("HTTP/1.1 200", 0) == 0);
        const Json j = Json::parse(body_of(r));
        const Json& ch = j.get("choices")->items()[0];
        CHECK(ch.get("message")->get("reasoning_content")->str() == "hm");
        CHECK(ch.get("message")->get("content")->str().size() == 5);
        CHECK(ch.get("finish_reason")->str() == "length");
        CHECK(j.get("usage")->get("completion_tokens")->as_int() == 12);
        const std::string first = ch.get("message")->get("content")->str();
        const std::string stop = first.substr(2, 2);
        const std::string r2 = http(port, "POST", "/v1/chat/completions",
                                    "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":12,\"stop\":" +
                                        Json::string(stop).dump() + "}");
        const Json j2 = Json::parse(body_of(r2));
        CHECK(j2.get("choices")->items()[0].get("finish_reason")->str() == "stop");
        CHECK(j2.get("choices")->items()[0].get("message")->get("content")->str() == first.substr(0, first.find(stop)));
    }
    // Cancel on client disconnect: the stream leaves the scheduler and frees its slot.
    {
        const int64_t before = sched.counters().cancelled;
        const int fd = connect_local(port);
        send_req(fd, "POST", "/v1/chat/completions",
                 "{\"messages\":[{\"role\":\"user\",\"content\":\"long\"}],\"stream\":true,\"max_tokens\":100000}");
        char b[256];
        CHECK(::recv(fd, b, sizeof(b), 0) > 0);
        ::close(fd);
        bool seen = false;
        for (int i = 0; i < 300 && !seen; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            const auto c = sched.counters();
            seen = c.cancelled == before + 1 && c.decoding == 0;
        }
        CHECK(seen);
        CHECK(pool.tokens_free() == pool.tokens_total());
    }
    // GET routes and errors.
    {
        CHECK(body_of(http(port, "GET", "/health")) == "{\"status\":\"ok\"}");
        const Json m = Json::parse(body_of(http(port, "GET", "/v1/models")));
        CHECK(m.get("data")->items()[0].get("id")->str() == "test-model");
        const Json s = Json::parse(body_of(http(port, "GET", "/api/status")));
        CHECK(s.get("scheduler")->get("finished_length")->as_int() >= 2);
        CHECK(s.get("phase_ms")->get("decode")->as_double() > 0.0);
        CHECK(s.get("config")->get("max_streams")->as_int() == 4);
        CHECK(s.get("http")->get("client_gone")->as_int() == 1);
        CHECK(http(port, "GET", "/nope").rfind("HTTP/1.1 404", 0) == 0);
        CHECK(http(port, "GET", "/v1/chat/completions").rfind("HTTP/1.1 405", 0) == 0);
        CHECK(http(port, "POST", "/v1/chat/completions", "{bad").rfind("HTTP/1.1 400", 0) == 0);
        CHECK(http(port, "POST", "/v1/chat/completions",
                   "{\"messages\":[{\"role\":\"robot\",\"content\":\"x\"}]}").rfind("HTTP/1.1 400", 0) == 0);
        CHECK(http(port, "POST", "/v1/chat/completions",
                   "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":2000000}").rfind("HTTP/1.1 400", 0) == 0);
        const int fd = connect_local(port);
        const std::string raw = "BROKEN\r\n\r\n";
        (void)::send(fd, raw.data(), raw.size(), 0);
        CHECK(read_all(fd).rfind("HTTP/1.1 400", 0) == 0);
        ::close(fd);
        CHECK(srv.bad_requests() >= 1 && srv.connections() >= 10);
    }
    sched.stop();
    srv.stop();
    return test_result("srv_sse");
}
