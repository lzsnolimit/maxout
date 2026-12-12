#include "server/api.hpp"

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>

namespace mx {

namespace {

int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// State of one chat request, shared by the connection thread and the scheduler callbacks.
struct ChatCtx {
    ChatCtx(size_t outbox_bytes, OutputParser p) : out(outbox_bytes), parser(std::move(p)) {}
    StreamOutbox out;
    OutputParser parser;
    ResponseIds rid;
    bool stream = false;
    bool include_usage = false;
    int tools_sent = 0;
    OutputDelta all;          // stream false: the whole answer
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    FinishInfo fi;
    std::string finish_reason;

    void add(const OutputDelta& d) {
        all.content += d.content;
        all.reasoning += d.reasoning;
        all.tool_calls.insert(all.tool_calls.end(), d.tool_calls.begin(), d.tool_calls.end());
    }
};

std::string reason_text(const FinishInfo& fi, bool any_tool) {
    switch (fi.reason) {
        case FinishReason::Length: return "length";
        case FinishReason::Stop: return any_tool ? "tool_calls" : "stop";
        case FinishReason::Cancelled: return "cancelled";
        case FinishReason::Error: return "error";
    }
    return "stop";
}

}  // namespace

ApiServer::ApiServer(ApiConfig cfg, const BpeTokenizer& tok, Scheduler& sched)
    : cfg_(std::move(cfg)), tok_(tok), sched_(sched), started_unix_(unix_now()) {
    auto id = [&](const char* s, int32_t def) {
        const int32_t v = tok_.token_to_id(s);
        return v >= 0 ? v : def;
    };
    ids_.message_model = id("<|message_model|>", ids_.message_model);
    ids_.content_text = id("<|content_text|>", ids_.content_text);
    ids_.eos = id("<|content_model_end_sampling|>", ids_.eos);
    ids_.content_thinking = id("<|content_thinking|>", ids_.content_thinking);
    ids_.end_message = id("<|end_message|>", ids_.end_message);
    ids_.content_tool_error = id("<|content_tool_error|>", ids_.content_tool_error);
    ids_.content_invoke_tool_json = id("<|content_invoke_tool_json|>", ids_.content_invoke_tool_json);
    ids_.content_invoke_tool_text = id("<|content_invoke_tool_text|>", ids_.content_invoke_tool_text);
}

void ApiServer::handle(HttpRequest& req, HttpConn& conn) {
    ++n_.requests;
    const std::string& p = req.target;
    if (p == "/v1/chat/completions") {
        if (req.method != "POST") {
            conn.respond(405, "application/json", error_json("use POST", "invalid_request_error", 405));
            return;
        }
        chat(req, conn);
        return;
    }
    if (req.method != "GET") {
        ++n_.not_found;
        conn.respond(404, "application/json", error_json("not found", "invalid_request_error", 404));
        return;
    }
    if (p == "/health") {
        conn.respond(200, "application/json", "{\"status\":\"ok\"}");
    } else if (p == "/v1/models") {
        Json m = Json::object();
        m.set("id", Json::string(cfg_.model_id));
        m.set("object", Json::string("model"));
        m.set("created", Json::integer(started_unix_));
        m.set("owned_by", Json::string("maxout"));
        m.set("max_model_len", Json::integer(cfg_.max_context));
        Json data = Json::array();
        data.push(std::move(m));
        Json j = Json::object();
        j.set("object", Json::string("list"));
        j.set("data", std::move(data));
        conn.respond(200, "application/json", j.dump());
    } else if (p == "/api/status") {
        conn.respond(200, "application/json", status_json());
    } else {
        ++n_.not_found;
        conn.respond(404, "application/json", error_json("not found", "invalid_request_error", 404));
    }
}

void ApiServer::chat(HttpRequest& req, HttpConn& conn) {
    ++n_.chat;
    auto bad = [&](int code, const std::string& msg) {
        ++(code == 400 ? n_.bad_request : n_.refused);
        conn.respond(code, "application/json", error_json(msg, code == 400 ? "invalid_request_error" : "server_busy", code));
    };
    ChatRequest cr;
    std::string err;
    if (!parse_chat_request(req.body, cfg_.limits, cr, err)) return bad(400, err);
    std::string prompt_text;
    if (!render_chat_template(cr.tmpl, prompt_text, &err)) return bad(400, "chat template: " + err);
    std::vector<int32_t> prompt = tok_.encode(prompt_text, true);
    if (prompt.empty()) return bad(400, "empty prompt");
    if (static_cast<int64_t>(prompt.size()) + cr.max_tokens > cfg_.max_context)
        return bad(400, "prompt (" + std::to_string(prompt.size()) + " tokens) + max_tokens is larger than the context limit " +
                            std::to_string(cfg_.max_context));

    const BpeTokenizer* tk = &tok_;
    OutputParser parser(
        ids_, [tk](int32_t t) { return tk->decode_token(t, true); }, [tk](int32_t t) { return tk->is_special_token(t); },
        cr.stop, cr.ignore_eos);
    auto ctx = std::make_shared<ChatCtx>(cfg_.outbox_max_bytes, std::move(parser));
    ctx->stream = cr.stream;
    ctx->include_usage = cr.include_usage;
    ctx->rid.id = "chatcmpl-" + std::to_string(started_unix_) + "-" + std::to_string(seq_.fetch_add(1));
    ctx->rid.created = unix_now();
    ctx->rid.model = cr.model.empty() ? cfg_.model_id : cr.model;

    auto sr = std::make_shared<StreamRequest>();
    sr->prompt = std::move(prompt);
    sr->max_tokens = cr.max_tokens;
    sr->sp = cr.sp;
    StreamRequest* srp = sr.get();
    // Scheduler thread: parse the token, push the bytes. No socket call here.
    sr->on_token = [ctx, srp](int32_t tok) {
        OutputDelta d;
        const bool end = ctx->parser.push(tok, d);
        if (ctx->stream) {
            if (!d.empty()) {
                if (!ctx->out.push(sse_frame(chunk_delta(ctx->rid, d, ctx->tools_sent)))) srp->cancel.store(true);
                ctx->tools_sent += static_cast<int>(d.tool_calls.size());
            }
        } else {
            ctx->add(d);
        }
        return !end;
    };
    sr->on_finish = [ctx](const FinishInfo& fi) {
        OutputDelta d;
        ctx->parser.finish(d);
        const bool any_tool = ctx->tools_sent > 0 || !ctx->all.tool_calls.empty() || !d.tool_calls.empty();
        const std::string reason = reason_text(fi, any_tool);
        if (ctx->stream) {
            if (fi.reason == FinishReason::Error) {
                ctx->out.push(sse_frame(error_json(fi.error, "engine_error", 500)));
            } else if (fi.reason != FinishReason::Cancelled) {
                if (!d.empty()) ctx->out.push(sse_frame(chunk_delta(ctx->rid, d, ctx->tools_sent)));
                ctx->out.push(sse_frame(chunk_finish(ctx->rid, reason)));
                if (ctx->include_usage) ctx->out.push(sse_frame(chunk_usage(ctx->rid, fi.prompt_tokens, fi.completion_tokens, fi.cached_tokens)));
            }
            ctx->out.push(sse_done());
            ctx->out.close();
        } else {
            ctx->add(d);
        }
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            ctx->fi = fi;
            ctx->finish_reason = reason;
            ctx->done = true;
        }
        ctx->cv.notify_all();
    };

    if (cr.stream) {
        ++n_.chat_stream;
        // The role chunk goes first; the headers go before the request is submitted, so that an early token
        // cannot overtake them.
        ctx->out.push(sse_frame(chunk_role(ctx->rid)));
    }
    switch (sched_.submit(sr)) {
        case Scheduler::Submit::Ok: break;
        case Scheduler::Submit::TooLarge: return bad(400, "prompt + max_tokens is larger than the KV pool");
        case Scheduler::Submit::QueueFull: return bad(503, "queue full");
        case Scheduler::Submit::BadRequest: return bad(400, "bad request");
        case Scheduler::Submit::Stopped: return bad(503, "server is stopping");
    }

    if (cr.stream) {
        const std::string head =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if (!conn.send_all(head)) sr->cancel.store(true);
        if (!pump_outbox(conn, ctx->out, sr->cancel)) ++n_.client_gone;
        else ++n_.completed;
        std::unique_lock<std::mutex> lk(ctx->mu);
        ctx->cv.wait(lk, [&]() { return ctx->done; });
        return;
    }
    // stream false: wait for the end; look for a closed client meanwhile.
    std::unique_lock<std::mutex> lk(ctx->mu);
    while (!ctx->done) {
        ctx->cv.wait_for(lk, std::chrono::milliseconds(50));
        if (!ctx->done && conn.peer_closed()) sr->cancel.store(true);
    }
    const FinishInfo fi = ctx->fi;
    lk.unlock();
    if (fi.reason == FinishReason::Cancelled) {
        ++n_.client_gone;
        return;
    }
    if (fi.reason == FinishReason::Error) {
        conn.respond(500, "application/json", error_json(fi.error, "engine_error", 500));
        return;
    }
    ++n_.completed;
    conn.respond(200, "application/json",
                 completion_json(ctx->rid, ctx->all, ctx->finish_reason, fi.prompt_tokens, fi.completion_tokens, fi.cached_tokens));
}

std::string ApiServer::status_json() const {
    const SchedCounters c = sched_.counters();
    const SchedConfig& sc = sched_.config();
    Json cfg = Json::object();
    cfg.set("max_streams", Json::integer(sc.max_streams));
    cfg.set("chunk_tokens", Json::integer(sc.chunk_tokens));
    cfg.set("chunk_tokens_idle", Json::integer(sc.chunk_tokens_idle));   // S1 hook (prefill node S1)
    cfg.set("chunk_idle_busy", Json::integer(sc.chunk_idle_busy ? 1 : 0));
    cfg.set("chunks_per_step", Json::integer(sc.chunks_per_step));
    cfg.set("first_burst", Json::integer(sc.first_burst));
    cfg.set("prefix_cache", Json::integer(sc.prefix_cache ? 1 : 0));
    cfg.set("max_queue", Json::integer(sc.max_queue));
    cfg.set("max_new_per_row", Json::integer(sc.max_new_per_row));
    Json s = Json::object();
    auto put = [&](const char* k, int64_t v) { s.set(k, Json::integer(v)); };
    put("steps", c.steps);
    put("rounds", c.rounds);
    put("rows", c.rows);
    put("decode_tokens", c.decode_tokens);
    put("prefill_chunks", c.prefill_chunks);
    put("prefill_tokens", c.prefill_tokens);
    put("prefill_idle_chunks", c.prefill_idle_chunks);   // S1 hook (prefill node S1)
    put("prefill_idle_tokens", c.prefill_idle_tokens);
    put("prefill_busy_chunks", c.prefill_busy_chunks);
    put("submitted", c.submitted);
    put("admitted", c.admitted);
    put("refused", c.refused);
    put("finished_length", c.finished_length);
    put("finished_stop", c.finished_stop);
    put("cancelled", c.cancelled);
    put("errors", c.errors);
    put("admit_waits", c.admit_waits);
    put("queue_peak", c.queue_peak);
    put("active_peak", c.active_peak);
    put("queued", c.queued);
    put("prefilling", c.prefilling);
    put("decoding", c.decoding);
    put("kv_free_tokens", c.kv_free);
    put("kv_total_tokens", c.kv_total);
    put("parked", c.parked);
    put("cache_parks", c.cache_parks);
    put("cache_hits", c.cache_hits);
    put("cache_hit_tokens", c.cache_hit_tokens);
    put("cache_evictions", c.cache_evictions);
    Json hist = Json::object();
    for (int i = 1; i <= kMaxStreams; ++i)
        if (c.rows_hist[i]) hist.set(std::to_string(i), Json::integer(c.rows_hist[i]));
    s.set("rounds_by_rows", std::move(hist));
    Json t = Json::object();
    auto ms = [&](const char* k, int64_t ns) { t.set(k, Json::number(static_cast<double>(ns) / 1e6)); };
    ms("intake", c.ns_intake);
    ms("cancel", c.ns_cancel);
    ms("admit", c.ns_admit);
    ms("prefill", c.ns_prefill);
    ms("decode", c.ns_decode);
    ms("emit", c.ns_emit);
    ms("other", c.ns_other);
    ms("idle", c.ns_idle);
    Json h = Json::object();
    h.set("requests", Json::integer(n_.requests.load()));
    h.set("chat", Json::integer(n_.chat.load()));
    h.set("chat_stream", Json::integer(n_.chat_stream.load()));
    h.set("bad_request", Json::integer(n_.bad_request.load()));
    h.set("refused", Json::integer(n_.refused.load()));
    h.set("not_found", Json::integer(n_.not_found.load()));
    h.set("client_gone", Json::integer(n_.client_gone.load()));
    h.set("completed", Json::integer(n_.completed.load()));
    Json j = Json::object();
    j.set("model", Json::string(cfg_.model_id));
    j.set("engine", Json::string(cfg_.engine_name));
    j.set("uptime_s", Json::integer(unix_now() - started_unix_));
    j.set("config", std::move(cfg));
    j.set("scheduler", std::move(s));
    j.set("phase_ms", std::move(t));
    j.set("http", std::move(h));
    return j.dump();
}

}  // namespace mx
