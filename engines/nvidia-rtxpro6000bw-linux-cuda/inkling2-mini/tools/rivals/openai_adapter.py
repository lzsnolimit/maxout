#!/usr/bin/env python3
"""Thin OpenAI-compatible HTTP adapter over the Python API of an engine that has no HTTP service.

PROTOCOL.md section 1: "An engine without an OpenAI-compatible HTTP service gets a thin adapter that is listed
with its code; its numbers are marked 'adapter'." This file is that adapter. Standard library only, except the
engine itself (HFEngine imports torch and transformers when it is made).

Endpoints:
  GET  /health                 200 {"status": "ok"}
  GET  /v1/models              the one served model id
  POST /v1/chat/completions    stream true: SSE chunks (role, content deltas, finish, usage when
                               stream_options.include_usage, [DONE]); stream false: one JSON object

Concurrency model (the request of the task: "plain generate; batch of N"): static batches. The scheduler takes
the first waiting request, waits up to --batch-window-ms for more (at most --max-batch), and runs them as one
model.generate() call with left padding. A request that arrives while a batch runs waits for the next batch.
Only greedy decoding (temperature 0 or absent) is served. "ignore_eos": true makes the row run to max_tokens.

Engine interface (any object with):
  model_id: str; eos_ids: set of int
  encode_chat(messages) -> list of int        prompt token ids with the generation prompt
  decode(ids) -> str
  run_batch(rows, on_token) -> None           rows: list of (prompt_ids, max_tokens, ignore_eos); call
                                              on_token(row_index, token_id) for each new token of each row in
                                              order; on_token returns True when every row is done (the engine
                                              may then stop early)

Usage on the VM (see transformers/serve.sh):
  python openai_adapter.py --model-path SNAPSHOT_DIR --model-id thinkingmachines/Inkling-2-Mini --port 8103
"""

import argparse
import http.server
import json
import queue
import sys
import threading
import time
import uuid

ADAPTER_VERSION = "openai_adapter 1"


class Request:
    def __init__(self, prompt_ids, max_tokens, ignore_eos):
        self.prompt_ids = list(prompt_ids)
        self.max_tokens = int(max_tokens)
        self.ignore_eos = bool(ignore_eos)
        self.q = queue.Queue()  # ("tok", id) | ("end", finish_reason) | ("err", text)


class Scheduler(threading.Thread):
    """Collects requests into static batches and runs them on the engine, one batch at a time."""

    def __init__(self, engine, max_batch=16, window_s=0.2):
        super().__init__(daemon=True)
        self.engine = engine
        self.max_batch = max(1, int(max_batch))
        self.window_s = max(0.0, float(window_s))
        self.pending = queue.Queue()
        self.batches = []  # sizes of the batches that ran (for the log and the tests)
        self._stop_ev = threading.Event()

    def submit(self, req):
        self.pending.put(req)

    def stop(self):
        self._stop_ev.set()
        self.pending.put(None)

    def collect(self):
        """One batch: block for the first request, then up to window_s for more. None when stopped."""
        first = self.pending.get()
        if first is None:
            return None
        batch = [first]
        deadline = time.monotonic() + self.window_s
        while len(batch) < self.max_batch:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                r = self.pending.get(timeout=left)
            except queue.Empty:
                break
            if r is None:
                self._stop_ev.set()
                break
            batch.append(r)
        return batch

    def run_batch(self, batch):
        n = len(batch)
        done = [False] * n
        counts = [0] * n
        eos = self.engine.eos_ids

        def on_token(i, tok):
            if not done[i]:
                r = batch[i]
                if tok in eos and not r.ignore_eos:
                    done[i] = True
                    r.q.put(("end", "stop"))
                else:
                    r.q.put(("tok", tok))
                    counts[i] += 1
                    if counts[i] >= r.max_tokens:
                        done[i] = True
                        r.q.put(("end", "length"))
            return all(done)

        self.batches.append(n)
        try:
            self.engine.run_batch([(r.prompt_ids, r.max_tokens, r.ignore_eos) for r in batch], on_token)
        except Exception as e:  # noqa: BLE001 - every waiting request gets the error text
            for i, r in enumerate(batch):
                if not done[i]:
                    done[i] = True
                    r.q.put(("err", "%s: %s" % (type(e).__name__, e)))
        for i, r in enumerate(batch):  # the engine ended before max_tokens (every row met EOS)
            if not done[i]:
                r.q.put(("end", "stop"))

    def run(self):
        while not self._stop_ev.is_set():
            batch = self.collect()
            if batch is None:
                break
            self.run_batch(batch)


class Detok:
    """Incremental text of a token list: the delta since the last call; holds back an incomplete UTF-8 tail."""

    def __init__(self, decode):
        self.decode = decode
        self.ids = []
        self.sent = ""

    def add(self, tok):
        self.ids.append(tok)
        text = self.decode(self.ids)
        if text.endswith("\ufffd"):
            return ""
        delta = text[len(self.sent):] if text.startswith(self.sent) else text
        self.sent = text
        return delta


def sse(obj):
    return ("data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n").encode("utf-8")


def make_handler(engine, scheduler, request_timeout):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # one short line per request on stderr
            sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

        def send_json(self, code, obj):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def error(self, code, msg):
            self.send_json(code, {"error": {"message": msg, "type": "invalid_request_error", "code": code}})

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"status": "ok", "adapter": ADAPTER_VERSION})
            elif self.path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [
                    {"id": engine.model_id, "object": "model", "owned_by": "adapter"}]})
            else:
                self.error(404, "unknown path %s" % self.path)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path != "/v1/chat/completions":
                self.error(404, "unknown path %s" % self.path)
                return
            try:
                body = json.loads(raw.decode("utf-8"))
                msgs = body["messages"]
                if not isinstance(msgs, list) or not msgs:
                    raise ValueError("messages must be a non-empty list")
            except (ValueError, KeyError, TypeError) as e:
                self.error(400, "bad request: %s" % e)
                return
            if float(body.get("temperature") or 0.0) != 0.0:
                self.error(400, "this adapter serves greedy decoding only (temperature 0)")
                return
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
            try:
                prompt = engine.encode_chat(msgs)
            except Exception as e:  # noqa: BLE001 - the chat template refused the messages
                self.error(400, "chat template: %s: %s" % (type(e).__name__, e))
                return
            req = Request(prompt, max_tokens, body.get("ignore_eos", False))
            scheduler.submit(req)
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            if body.get("stream"):
                usage = bool((body.get("stream_options") or {}).get("include_usage"))
                self.stream(req, cid, created, usage)
            else:
                self.whole(req, cid, created)

        def chunk(self, cid, created, delta, finish=None):
            return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": engine.model_id,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        def usage(self, req, ntok):
            p = len(req.prompt_ids)
            return {"prompt_tokens": p, "completion_tokens": ntok, "total_tokens": p + ntok}

        def stream(self, req, cid, created, want_usage):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            det = Detok(engine.decode)
            ntok = 0
            try:
                self.wfile.write(sse(self.chunk(cid, created, {"role": "assistant", "content": ""})))
                while True:
                    kind, val = req.q.get(timeout=request_timeout)
                    if kind == "tok":
                        ntok += 1
                        d = det.add(val)
                        if d:
                            self.wfile.write(sse(self.chunk(cid, created, {"content": d})))
                            self.wfile.flush()
                    elif kind == "end":
                        self.wfile.write(sse(self.chunk(cid, created, {}, val)))
                        break
                    else:
                        self.wfile.write(sse({"error": {"message": val, "type": "engine_error"}}))
                        break
                if want_usage:
                    self.wfile.write(sse({"id": cid, "object": "chat.completion.chunk", "created": created,
                                          "model": engine.model_id, "choices": [], "usage": self.usage(req, ntok)}))
                self.wfile.write(sse("[DONE]"))
                self.wfile.flush()
            except queue.Empty:
                self.wfile.write(sse({"error": {"message": "no token for %s s" % request_timeout,
                                                "type": "timeout"}}))
            except OSError:  # the client went away; the batch row runs on, its tokens are dropped
                pass

        def whole(self, req, cid, created):
            ids, finish = [], None
            try:
                while finish is None:
                    kind, val = req.q.get(timeout=request_timeout)
                    if kind == "tok":
                        ids.append(val)
                    elif kind == "end":
                        finish = val
                    else:
                        self.send_json(500, {"error": {"message": val, "type": "engine_error"}})
                        return
            except queue.Empty:
                self.send_json(504, {"error": {"message": "no token for %s s" % request_timeout, "type": "timeout"}})
                return
            self.send_json(200, {"id": cid, "object": "chat.completion", "created": created, "model": engine.model_id,
                                 "choices": [{"index": 0, "finish_reason": finish,
                                              "message": {"role": "assistant", "content": engine.decode(ids)}}],
                                 "usage": self.usage(req, len(ids))})

    return Handler


class _AllDone(Exception):
    pass


class _RowStreamer:
    """transformers streamer: put() gets the prompt first, then one tensor of new tokens (one per row) per step."""

    def __init__(self, on_token):
        self.on_token = on_token
        self.first = True

    def put(self, value):
        if self.first:
            self.first = False
            return
        toks = value.tolist()
        all_done = False
        for i, t in enumerate(toks):
            if isinstance(t, list):
                t = t[-1]
            all_done = self.on_token(i, int(t))
        if all_done:
            raise _AllDone()

    def end(self):
        pass


class HFEngine:
    """Hugging Face transformers: model.generate() on a left-padded batch, greedy (the model card example class)."""

    def __init__(self, model_path, model_id, device="cuda:0", dtype="bfloat16", attn_implementation="",
                 memory_fraction=0.0):
        import torch
        import transformers
        self.torch = torch
        if memory_fraction > 0:  # a cap of the caching allocator (a card shared with other jobs)
            torch.cuda.set_per_process_memory_fraction(memory_fraction, torch.device(device))
        self.device = device
        self.model_id = model_id
        self.tok = transformers.AutoTokenizer.from_pretrained(model_path)
        cls = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForCausalLM
        kw = {"dtype": getattr(torch, dtype), "device_map": device}
        if attn_implementation:
            kw["attn_implementation"] = attn_implementation
        self.model = cls.from_pretrained(model_path, **kw)
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos]))
        pad = self.tok.pad_token_id
        self.pad_id = pad if pad is not None else (min(self.eos_ids) if self.eos_ids else 0)
        self.model_class = type(self.model).__name__

    def encode_chat(self, messages):
        try:
            out = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        except Exception:  # noqa: BLE001 - some multimodal templates want a list of parts as content
            parts = [dict(m, content=[{"type": "text", "text": m["content"]}]) if isinstance(m.get("content"), str)
                     else m for m in messages]
            out = self.tok.apply_chat_template(parts, add_generation_prompt=True, tokenize=True)
        if hasattr(out, "keys"):
            out = out["input_ids"]
        if out and isinstance(out[0], list):
            out = out[0]
        return [int(t) for t in out]

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def run_batch(self, rows, on_token):
        torch = self.torch
        width = max(len(p) for p, _, _ in rows)
        ids = [[self.pad_id] * (width - len(p)) + list(p) for p, _, _ in rows]
        mask = [[0] * (width - len(p)) + [1] * len(p) for p, _, _ in rows]
        max_new = max(m for _, m, _ in rows)
        kw = {"input_ids": torch.tensor(ids, device=self.device),
              "attention_mask": torch.tensor(mask, device=self.device),
              "max_new_tokens": max_new, "do_sample": False, "pad_token_id": self.pad_id,
              "streamer": _RowStreamer(on_token)}
        if any(ig for _, _, ig in rows):
            kw["min_new_tokens"] = max_new  # EOS is suppressed until max_new; rows without the flag end in on_token
        try:
            with torch.inference_mode():
                self.model.generate(**kw)
        except _AllDone:
            pass


def build_server(engine, host, port, max_batch, window_s, request_timeout):
    sched = Scheduler(engine, max_batch, window_s)
    srv = http.server.ThreadingHTTPServer((host, port), make_handler(engine, sched, request_timeout))
    srv.daemon_threads = True
    return srv, sched


def main(argv=None, engine_factory=None, ready=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-path", required=True, help="checkpoint directory (the snapshot in HF_HOME)")
    ap.add_argument("--model-id", default="thinkingmachines/Inkling-2-Mini", help="id served on /v1/models")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8103)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--batch-window-ms", type=float, default=200.0)
    ap.add_argument("--request-timeout", type=float, default=3600.0, help="seconds without a token before an error")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--attn-implementation", default="", help="for example sdpa or flash_attention_2")
    ap.add_argument("--memory-fraction", type=float, default=0.0,
                    help="torch.cuda.set_per_process_memory_fraction of the device (0 = no cap)")
    args = ap.parse_args(argv)
    factory = engine_factory or (lambda a: HFEngine(a.model_path, a.model_id, a.device, a.dtype,
                                                    a.attn_implementation, a.memory_fraction))
    engine = factory(args)
    srv, sched = build_server(engine, args.host, args.port, args.max_batch, args.batch_window_ms / 1000.0,
                              args.request_timeout)
    sched.start()
    print("%s ready on http://%s:%d model %s class %s max_batch %d window_ms %g" % (
        ADAPTER_VERSION, args.host, srv.server_address[1], engine.model_id,
        getattr(engine, "model_class", type(engine).__name__), args.max_batch, args.batch_window_ms), flush=True)
    if ready:
        ready(srv)
    try:
        srv.serve_forever()
    finally:
        sched.stop()
        srv.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
