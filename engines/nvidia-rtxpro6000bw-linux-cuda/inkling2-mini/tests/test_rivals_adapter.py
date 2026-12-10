"""Unit tests of tools/rivals/openai_adapter.py with a fake engine (no GPU, no torch, loopback only).

Requirement (task request and docs/PROTOCOL.md section 1): a thin adapter, Python standard library HTTP server,
that exposes /v1/chat/completions with SSE and usage, /v1/models and /health over the Python API of an engine
without an HTTP service; batch of N as the concurrency model; its numbers are marked "adapter".
"""
import http.client
import json
import pathlib
import sys
import threading
import time
import types

import pytest

RIVALS = pathlib.Path(__file__).resolve().parent.parent / "tools" / "rivals"
if str(RIVALS) not in sys.path:
    sys.path.insert(0, str(RIVALS))

import openai_adapter as oa  # noqa: E402
import bench_http  # noqa: E402  (baselines/, on sys.path through conftest.py)

EOS = 2


class FakeEngine:
    """Token i of a row is 100 + i; a row ends with EOS after `eos_after` tokens when that is set."""

    model_id = "fake/model"
    eos_ids = {EOS}

    def __init__(self, eos_after=None, fail=None, delay=0.0, stop_early=True, max_steps=None):
        self.max_steps = max_steps
        self.eos_after = eos_after
        self.fail = fail
        self.delay = delay
        self.stop_early = stop_early
        self.calls = []

    def encode_chat(self, messages):
        if messages[0].get("content") == "REFUSE":
            raise ValueError("template refused")
        text = " ".join(str(m.get("content")) for m in messages)
        return [10 + (ord(c) % 50) for c in text[:40]]

    def decode(self, ids):
        return "".join(chr(ord("a") + (t - 100) % 26) for t in ids if t != EOS)

    def run_batch(self, rows, on_token):
        self.calls.append([(len(p), m, ig) for p, m, ig in rows])
        if self.fail:
            raise RuntimeError(self.fail)
        steps = self.max_steps or (max(m for _, m, _ in rows) + 2)
        for s in range(steps):
            if self.delay:
                time.sleep(self.delay)
            all_done = False
            for i in range(len(rows)):
                tok = EOS if (self.eos_after is not None and s >= self.eos_after) else 100 + s
                all_done = on_token(i, tok)
            if all_done and self.stop_early:
                return


@pytest.fixture
def adapter():
    made = []

    def make(engine, max_batch=16, window_s=0.05, request_timeout=5.0):
        srv, sched = oa.build_server(engine, "127.0.0.1", 0, max_batch, window_s, request_timeout)
        sched.start()
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        made.append((srv, sched))
        return "http://127.0.0.1:%d" % srv.server_address[1], sched

    yield make
    for srv, sched in made:
        sched.stop()
        srv.shutdown()
        srv.server_close()


def call(url, method, path, body=None, raw=None):
    host, port = url.split("//")[1].split(":")
    c = http.client.HTTPConnection(host, int(port), timeout=10)
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    c.request(method, path, data, {"Content-Type": "application/json"})
    r = c.getresponse()
    out = r.status, r.read().decode()
    c.close()
    return out


def sse_events(text):
    evs = []
    for line in text.splitlines():
        if line.startswith("data: "):
            p = line[6:]
            evs.append(p if p == "[DONE]" else json.loads(p))
    return evs


def test_health_models_and_unknown_paths(adapter):
    url, _ = adapter(FakeEngine())
    st, body = call(url, "GET", "/health")
    assert st == 200 and json.loads(body)["status"] == "ok"
    st, body = call(url, "GET", "/v1/models")
    assert st == 200 and json.loads(body)["data"][0]["id"] == "fake/model"
    assert call(url, "GET", "/nope")[0] == 404
    assert call(url, "POST", "/v1/other", {"x": 1})[0] == 404


def test_bad_requests(adapter):
    url, _ = adapter(FakeEngine())
    assert call(url, "POST", "/v1/chat/completions", raw=b"{not json")[0] == 400
    assert call(url, "POST", "/v1/chat/completions", {"messages": []})[0] == 400
    assert call(url, "POST", "/v1/chat/completions", {"nomessages": 1})[0] == 400
    st, body = call(url, "POST", "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "x"}], "temperature": 0.7})
    assert st == 400 and "greedy" in body
    st, body = call(url, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "REFUSE"}]})
    assert st == 400 and "chat template" in body


def test_stream_with_usage_and_ignore_eos(adapter):
    eng = FakeEngine(eos_after=3)
    url, _ = adapter(eng)
    st, text = call(url, "POST", "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hello"}], "stream": True, "max_tokens": 6,
                     "ignore_eos": True, "stream_options": {"include_usage": True}})
    assert st == 200
    evs = sse_events(text)
    assert evs[-1] == "[DONE]"
    assert evs[0]["choices"][0]["delta"]["role"] == "assistant"
    content = "".join(e["choices"][0]["delta"].get("content", "") for e in evs[1:-1] if e.get("choices"))
    # ignore_eos: the EOS tokens (after 3 steps) are kept as tokens; decode drops their text
    assert content == "abc"
    fin = [e["choices"][0]["finish_reason"] for e in evs[1:-1] if e.get("choices")]
    assert fin[-1] == "length"
    usage = [e["usage"] for e in evs[1:-1] if e.get("usage")][0]
    assert usage == {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11}


def test_stream_stops_at_eos_without_usage(adapter):
    url, _ = adapter(FakeEngine(eos_after=2))
    st, text = call(url, "POST", "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 50})
    evs = sse_events(text)
    assert not any(e.get("usage") for e in evs if isinstance(e, dict))
    assert [e["choices"][0]["finish_reason"] for e in evs[1:-1]][-1] == "stop"
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in evs[1:-1]) == "ab"


def test_non_stream_and_engine_end_without_eos(adapter):
    # stop_early False and every row hits EOS: rows end with "stop"
    url, _ = adapter(FakeEngine(eos_after=1, stop_early=False))
    st, body = call(url, "POST", "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 4})
    d = json.loads(body)
    assert st == 200 and d["choices"][0]["finish_reason"] == "stop"
    assert d["choices"][0]["message"]["content"] == "a" and d["usage"]["completion_tokens"] == 1

    url2, _ = adapter(FakeEngine())
    st, body = call(url2, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
    d = json.loads(body)
    assert d["usage"]["completion_tokens"] == 256 and d["choices"][0]["finish_reason"] == "length"

    # the engine ends before max_tokens without EOS on the row: the row ends with "stop"
    url3, _ = adapter(FakeEngine(max_steps=2))
    st, body = call(url3, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                            "max_tokens": 5})
    d = json.loads(body)
    assert d["choices"][0]["finish_reason"] == "stop" and d["usage"]["completion_tokens"] == 2


def test_engine_error_stream_and_non_stream(adapter):
    url, _ = adapter(FakeEngine(fail="out of memory"))
    st, text = call(url, "POST", "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "x"}], "stream": True})
    errs = [e for e in sse_events(text) if isinstance(e, dict) and e.get("error")]
    assert "out of memory" in errs[0]["error"]["message"]
    st, body = call(url, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]})
    assert st == 500 and "out of memory" in body


def test_request_timeouts(adapter):
    url, _ = adapter(FakeEngine(delay=0.5), request_timeout=0.2)
    st, text = call(url, "POST", "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "x"}], "stream": True, "max_tokens": 3})
    assert any(isinstance(e, dict) and (e.get("error") or {}).get("type") == "timeout" for e in sse_events(text))
    st, body = call(url, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}],
                                                           "max_tokens": 3})
    assert st == 504


def test_batching_of_concurrent_requests_with_bench_client(adapter):
    """16 streams of bench_http.py (the protocol client) end up in static batches; tokens come from usage."""
    eng = FakeEngine(delay=0.01)
    url, sched = adapter(eng, max_batch=16, window_s=0.3)
    rows = [None] * 16
    barrier = threading.Barrier(16)

    def one(i):
        barrier.wait()
        body = {"model": "fake/model", "messages": [{"role": "user", "content": "q%d" % i}], "stream": True,
                "max_tokens": 8, "temperature": 0, "ignore_eos": True, "stream_options": {"include_usage": True}}
        rows[i] = bench_http.finalize(bench_http.stream_chat(url, "", body, 10, time.monotonic()))

    th = [threading.Thread(target=one, args=(i,)) for i in range(16)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert all(r["error"] is None and r["tokens"] == 8 and r["token_source"] == "usage" for r in rows)
    assert sum(sched.batches) == 16 and max(sched.batches) > 1
    assert all(len(c) <= 16 for c in eng.calls)


def test_max_batch_and_client_disconnect(adapter):
    eng = FakeEngine(delay=0.02)
    url, sched = adapter(eng, max_batch=2, window_s=0.2)
    host, port = url.split("//")[1].split(":")
    # a client that goes away after the headers: the server must not fail
    c = http.client.HTTPConnection(host, int(port), timeout=5)
    c.request("POST", "/v1/chat/completions", json.dumps(
        {"messages": [{"role": "user", "content": "x"}], "stream": True, "max_tokens": 40}),
        {"Content-Type": "application/json"})
    r = c.getresponse()
    r.read(10)
    r.close()  # the response owns the socket (Connection: close)
    c.close()
    out = []
    th = [threading.Thread(target=lambda: out.append(call(url, "POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "y"}], "max_tokens": 2}))) for _ in range(3)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert [s for s, _ in out] == [200, 200, 200]
    assert max(sched.batches) <= 2


def test_detok_holds_incomplete_tail():
    d = oa.Detok(lambda ids: {1: "a", 2: "a\ufffd", 3: "ab"}[len(ids)])
    assert d.add(1) == "a"
    assert d.add(2) == ""
    assert d.add(3) == "b"
    d2 = oa.Detok(lambda ids: ["xy", "Q"][len(ids) - 1])
    assert d2.add(1) == "xy"
    assert d2.add(2) == "Q"  # text that does not extend the sent text is sent whole


def test_scheduler_collect_stop_paths():
    s = oa.Scheduler(FakeEngine(), max_batch=4, window_s=0.0)
    r = oa.Request([1], 1, False)
    s.submit(r)
    assert s.collect() == [r]  # window 0: one request
    s2 = oa.Scheduler(FakeEngine(), max_batch=4, window_s=1.0)
    s2.submit(r)
    s2.pending.put(None)  # stop arrives inside the window
    assert s2.collect() == [r] and s2._stop_ev.is_set()
    s3 = oa.Scheduler(FakeEngine())
    s3.stop()
    s3.run()  # returns at once: stop before any batch
    s4 = oa.Scheduler(FakeEngine(), window_s=0.0)
    s4.start()
    s4.stop()
    s4.join(2)
    assert not s4.is_alive()


# --- HFEngine with fake torch and transformers modules -------------------------------------------------------

class FakeTensor:
    def __init__(self, data, device=None):
        self.data = data
        self.device = device

    def tolist(self):
        return self.data


def fake_modules(monkeypatch, template_fail_first=False, as_dict=False, nested=False, eos=(EOS,), pad=None,
                 multimodal=True, gen_tokens=None):
    seen = {}

    class Tok:
        pad_token_id = pad

        @classmethod
        def from_pretrained(cls, path):
            seen["tok_path"] = path
            return cls()

        def apply_chat_template(self, messages, add_generation_prompt, tokenize):
            seen.setdefault("templates", []).append(messages)
            if template_fail_first and isinstance(messages[0]["content"], str):
                raise TypeError("content must be a list")
            ids = [5, 6, 7]
            if nested:
                ids = [ids]
            return {"input_ids": ids} if as_dict else ids

        def decode(self, ids, skip_special_tokens):
            return "".join("t%d " % i for i in ids)

    class Model:
        def __init__(self):
            self.generation_config = types.SimpleNamespace(eos_token_id=eos)

        @classmethod
        def from_pretrained(cls, path, **kw):
            seen["model_kw"] = kw
            return cls()

        def eval(self):
            seen["eval"] = True

        def generate(self, **kw):
            seen["generate"] = kw
            st = kw["streamer"]
            st.put(kw["input_ids"])
            for step in (gen_tokens or [[[11], [12]], [21, 22], [31, 32]]):
                st.put(FakeTensor(step))
            st.end()

    class Inference:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"
    torch.tensor = lambda data, device=None: FakeTensor(data, device)
    torch.inference_mode = Inference
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = Tok
    if multimodal:
        tf.AutoModelForMultimodalLM = Model
    tf.AutoModelForCausalLM = Model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    return seen


def test_hf_engine_batch_left_padding_and_ignore_eos(monkeypatch):
    seen = fake_modules(monkeypatch)
    e = oa.HFEngine("/snap", "m/id", device="cuda:0", dtype="bfloat16", attn_implementation="sdpa")
    assert seen["model_kw"] == {"dtype": "bf16", "device_map": "cuda:0", "attn_implementation": "sdpa"}
    assert e.eos_ids == {EOS} and e.pad_id == EOS and e.model_class == "Model"
    assert e.encode_chat([{"role": "user", "content": "x"}]) == [5, 6, 7]
    assert e.decode([1, 2]) == "t1 t2 "
    got = []

    def on_token(i, t):
        got.append((i, t))
        return False

    e.run_batch([([1, 2, 3], 3, True), ([4], 2, False)], on_token)
    g = seen["generate"]
    assert g["input_ids"].data == [[1, 2, 3], [EOS, EOS, 4]]
    assert g["attention_mask"].data == [[1, 1, 1], [0, 0, 1]]
    assert g["max_new_tokens"] == 3 and g["min_new_tokens"] == 3 and g["do_sample"] is False
    assert got == [(0, 11), (1, 12), (0, 21), (1, 22), (0, 31), (1, 32)]


def test_hf_engine_all_done_stops_and_template_fallbacks(monkeypatch):
    seen = fake_modules(monkeypatch, template_fail_first=True, as_dict=True, nested=True, eos=7, pad=0,
                        multimodal=False, gen_tokens=[[[11]], [21]])
    e = oa.HFEngine("/snap", "m/id")
    assert "attn_implementation" not in seen["model_kw"]
    assert e.eos_ids == {7} and e.pad_id == 0
    assert e.encode_chat([{"role": "user", "content": "x"}, {"role": "tool", "content": [{"type": "text"}]}]) == [5, 6, 7]
    assert seen["templates"][1][0]["content"] == [{"type": "text", "text": "x"}]
    calls = []
    e.run_batch([([1], 1, False)], lambda i, t: calls.append(t) or True)  # all done after the first step
    assert calls == [11] and "min_new_tokens" not in seen["generate"]


def test_hf_engine_no_eos(monkeypatch):
    fake_modules(monkeypatch, eos=None, pad=None)
    e = oa.HFEngine("/snap", "m/id")
    assert e.eos_ids == set() and e.pad_id == 0


def test_hf_engine_memory_fraction_caps_the_allocator(monkeypatch, capsys):
    fake_modules(monkeypatch)
    torch = sys.modules["torch"]
    caps = []
    torch.device = lambda name: "dev:" + name
    torch.cuda = types.SimpleNamespace(set_per_process_memory_fraction=lambda f, d: caps.append((f, d)))
    oa.HFEngine("/snap", "m/id")  # default 0: no cap
    assert caps == []
    rc = oa.main(["--model-path", "/snap", "--port", "0", "--memory-fraction", "0.41"],
                 ready=lambda srv: threading.Thread(target=srv.shutdown, daemon=True).start())
    assert rc == 0 and caps == [(0.41, "dev:cuda:0")]
    assert "class Model" in capsys.readouterr().out


def test_main_serves_until_shutdown(monkeypatch, capsys):
    holder = {}

    def ready(srv):
        holder["srv"] = srv
        threading.Thread(target=srv.shutdown, daemon=True).start()

    rc = oa.main(["--model-path", "/snap", "--port", "0", "--max-batch", "4", "--batch-window-ms", "10"],
                 engine_factory=lambda a: FakeEngine(), ready=ready)
    assert rc == 0 and "srv" in holder
    assert "ready on http://127.0.0.1:" in capsys.readouterr().out


def test_main_default_factory_uses_hf_engine(monkeypatch, capsys):
    fake_modules(monkeypatch)
    rc = oa.main(["--model-path", "/snap", "--port", "0"], ready=lambda srv: threading.Thread(
        target=srv.shutdown, daemon=True).start())
    assert rc == 0 and "class Model" in capsys.readouterr().out


def test_engine_error_after_one_row_ended():
    """The engine fails after row 0 reached max_tokens: row 0 keeps its normal end, only row 1 gets the error."""

    class FailAfterFirst(FakeEngine):
        def run_batch(self, rows, on_token):
            on_token(0, 100)
            raise RuntimeError("late failure")

    s = oa.Scheduler(FailAfterFirst(), max_batch=4, window_s=0.0)
    a, b = oa.Request([1], 1, False), oa.Request([1], 5, False)
    s.run_batch([a, b])
    assert [a.q.get_nowait(), a.q.get_nowait()] == [("tok", 100), ("end", "length")] and a.q.empty()
    assert b.q.get_nowait() == ("err", "RuntimeError: late failure") and b.q.empty()


def test_main_without_ready_callback(monkeypatch, capsys):
    """main() without the ready callback serves until the server is shut down (here at once by a thread)."""
    real = oa.build_server

    def build_and_stop(*a, **kw):
        srv, sched = real(*a, **kw)
        threading.Thread(target=srv.shutdown, daemon=True).start()
        return srv, sched

    monkeypatch.setattr(oa, "build_server", build_and_stop)
    rc = oa.main(["--model-path", "/snap", "--port", "0"], engine_factory=lambda a: FakeEngine())
    assert rc == 0 and "ready on http://127.0.0.1:" in capsys.readouterr().out
