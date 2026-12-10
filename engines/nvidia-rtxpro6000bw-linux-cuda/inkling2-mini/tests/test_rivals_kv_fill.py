"""Unit tests of tools/rivals/kv_fill_test.py against fake OpenAI-compatible servers with a known KV capacity.

Requirement (task request, protocol cell K of docs/PROTOCOL.md): 16 streams, growing unique prompts in steps,
until the first request waits longer than a stated limit or fails; report the largest total of prompt tokens
held at the same time; standard library only.
"""
import http.server
import json
import pathlib
import sys
import threading
import time

import pytest

RIVALS = pathlib.Path(__file__).resolve().parent.parent / "tools" / "rivals"
if str(RIVALS) not in sys.path:
    sys.path.insert(0, str(RIVALS))

import kv_fill_test as kf  # noqa: E402

CPT = 4.0  # characters per token of the fake servers and of the tests


class FakeKV:
    """A server whose pool holds `capacity` prompt tokens. mode "queue": a request that does not fit waits for
    room (like a scheduler); mode "reject": HTTP 503. Tokens of a prompt = characters / CPT."""

    def __init__(self, capacity, mode="queue", gen_delay=0.004, usage=True, prefill_s=0.0, sse_extra=False):
        self.capacity, self.mode, self.gen_delay, self.usage = capacity, mode, gen_delay, usage
        self.prefill_s, self.sse_extra = prefill_s, sse_extra
        self.used = 0
        self.peak = 0
        self.cv = threading.Condition()
        self.bodies = []
        fake = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                data = json.dumps({"data": [{"id": "fake-kv"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.bodies.append(body)
                need = int(len(body["messages"][0]["content"]) / CPT)
                with fake.cv:
                    if need > fake.capacity or (fake.mode == "reject" and fake.used + need > fake.capacity):
                        data = b'{"error": "no room"}'
                        self.send_response(503)
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    while fake.used + need > fake.capacity:
                        fake.cv.wait()
                    fake.used += need
                    fake.peak = max(fake.peak, fake.used)
                try:
                    time.sleep(fake.prefill_s)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    w = self.wfile.write
                    if fake.sse_extra:
                        w(b": comment\n\ndata: not json\n\n")
                    w(b'data: {"choices": [{"delta": {"role": "assistant"}}]}\n\n')
                    for _ in range(body["max_tokens"]):
                        time.sleep(fake.gen_delay)
                        w(b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n')
                    if fake.usage:
                        w(("data: %s\n\n" % json.dumps({"choices": [], "usage": {
                            "prompt_tokens": need, "completion_tokens": body["max_tokens"]}})).encode())
                    w(b"data: [DONE]\n\n")
                finally:
                    with fake.cv:
                        fake.used -= need
                        fake.cv.notify_all()

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def fake():
    made = []

    def make(*a, **kw):
        f = FakeKV(*a, **kw)
        made.append(f)
        return f

    yield make
    for f in made:
        f.close()


def args_for(url, *extra):
    return ["--url", url, "--streams", "4", "--start-tokens", "100", "--growth", "2", "--gen-tokens", "6",
            "--chars-per-token", str(CPT), "--wait-limit", "5", "--timeout", "10"] + list(extra)


def test_queueing_server_capacity_found(fake, tmp_path, capsys):
    """Capacity 2000 tokens, 4 streams: steps of 100, 200, 400 pass (1600 held), 800 needs 3200 -> queued.
    Bisection then narrows between 400 and 800 per stream (500 passes: 2000; 600 fails)."""
    f = fake(2000)
    out = tmp_path / "k.json"
    rc = kf.main(args_for(f.url, "--refine", "3", "--out", str(out), "--tag", "t1"))
    res = json.loads(out.read_text())
    assert rc == 0
    assert res["held_prompt_tokens"] <= 2000 and res["held_prompt_tokens"] >= 1600
    assert res["largest_passing_size"] >= 400 and res["stop_reason"] == "no_overlap"
    assert res["token_source"] == "usage" and res["model"] == "fake-kv" and res["tag"] == "t1"
    assert f.peak <= 2000
    # every request: unique header, ignore_eos, usage asked
    heads = [b["messages"][0]["content"].split("]")[0] for b in f.bodies]
    assert len(heads) == len(set(heads))
    assert all(b["ignore_eos"] and b["stream_options"]["include_usage"] for b in f.bodies)
    assert "held_prompt_tokens" in capsys.readouterr().out


def test_rejecting_server_error_stop_and_estimate(fake, tmp_path):
    f = fake(1000, mode="reject", usage=False, sse_extra=True)
    out = tmp_path / "k.json"
    kf.main(args_for(f.url, "--refine", "0", "--out", str(out), "--model", "given"))
    res = json.loads(out.read_text())
    assert res["stop_reason"] == "error" and "503" in res["first_failure"]["detail"]
    assert res["largest_passing_size"] == 200 and res["token_source"] == "estimate"
    assert 700 <= res["held_prompt_tokens"] <= 1000 and res["model"] == "given"


def test_wait_limit_stops(fake, tmp_path):
    f = fake(100000, prefill_s=0.3)
    out = tmp_path / "k.json"
    kf.main(args_for(f.url, "--wait-limit", "0.1", "--out", str(out)))
    res = json.loads(out.read_text())
    assert res["stop_reason"] == "wait" and res["largest_passing_size"] is None and res["held_prompt_tokens"] == 0


def test_max_total_and_budget(fake, tmp_path):
    f = fake(100000)
    out = tmp_path / "k.json"
    rc = kf.main(args_for(f.url, "--max-total", "1000", "--refine", "2", "--out", str(out)))
    res = json.loads(out.read_text())
    assert rc == 0 and res["stop_reason"] == "max_total" and res["largest_passing_size"] == 200
    rc = kf.main(args_for(f.url, "--budget-s", "0", "--out", str(out)))
    res = json.loads(out.read_text())
    assert rc == 1 and res["stop_reason"] == "budget"


def test_refine_stops_on_budget_inside_bisection(fake, monkeypatch):
    f = fake(2000)
    args = kf.argparse.Namespace(url=f.url, streams=4, start_tokens=100, growth=2.0, gen_tokens=6,
                                 chars_per_token=CPT, wait_limit=5.0, timeout=10.0, extra_body={}, refine=3,
                                 max_total=10 ** 9, budget_s=10 ** 6)
    real = kf.run_step
    n = {"steps": 0}

    def counted(*a):
        n["steps"] += 1
        if n["steps"] == 4:  # the first failing step (800) has run: no time left for the bisection
            args.budget_s = -1
        return real(*a)

    monkeypatch.setattr(kf, "run_step", counted)
    res = kf.fill(args, "m", "t", log=lambda *a: None)
    assert res["largest_passing_size"] == 400 and [s["reason"] for s in res["steps"]][-1] == "budget"


def test_refine_stops_when_no_gap(monkeypatch):
    def step(args, model, size, tag):  # a pool of exactly 2000 tokens, 4 streams
        ok = size * 4 <= 2000
        return {"size_tokens": size, "ok": ok, "reason": None if ok else "no_overlap", "detail": "", "rows": [],
                "held_prompt_tokens": size * 4, "held_total_tokens": size * 4, "token_source": "usage"}

    monkeypatch.setattr(kf, "run_step", step)
    args = kf.argparse.Namespace(streams=4, start_tokens=499, growth=1.001, refine=3, max_total=10 ** 9,
                                 budget_s=10 ** 6, url="u", gen_tokens=6, wait_limit=5.0, chars_per_token=CPT)
    res = kf.fill(args, "m", "t", log=lambda *a: None)
    # 499 and 500 pass, 501 does not fit: no size between 500 and 501, the bisection ends at once
    assert res["largest_passing_size"] == 500 and res["first_failing_size"] == 501
    assert res["held_prompt_tokens"] == 2000 and len(res["steps"]) == 3


def test_stream_request_errors(fake):
    # connection refused, a stream without tokens, and an SSE error event
    r = kf.stream_request("http://127.0.0.1:1", "m", "x", 1, 2, {}, time.monotonic())
    assert r["error"] and r["t_end"] >= 0
    f = fake(1000)
    r = kf.stream_request(f.url, "m", "x" * 40, 0, 5, {}, time.monotonic())
    assert r["error"] == "no token received"

    class ErrH(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'data: {"error": {"message": "boom"}}\n\n')

    srv = http.server.HTTPServer(("127.0.0.1", 0), ErrH)
    threading.Thread(target=srv.handle_request, daemon=True).start()
    r = kf.stream_request("http://127.0.0.1:%d" % srv.server_address[1], "m", "x", 1, 5, {"seed": 1},
                          time.monotonic())
    srv.server_close()
    assert "boom" in r["error"]

    class CutH(ErrH):  # one token, then the connection closes without [DONE]
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'data: {"choices": [{"delta": {"reasoning_content": "r"}}]}\n\n')

    srv = http.server.HTTPServer(("127.0.0.1", 0), CutH)
    threading.Thread(target=srv.handle_request, daemon=True).start()
    r = kf.stream_request("http://127.0.0.1:%d" % srv.server_address[1], "m", "x", 1, 5, {}, time.monotonic())
    srv.server_close()
    assert r["error"] is None and r["t_first"] is not None and r["prompt_tokens"] is None


def test_make_prompt_size_and_uniqueness():
    a = kf.make_prompt("t", 0, 1000, CPT)
    b = kf.make_prompt("t", 1, 1000, CPT)
    assert abs(len(a) - 4000) < 20 and a != b and a.split("]")[0] != b.split("]")[0]
    assert kf.make_prompt("t", 0, 1000, CPT) == a


def test_bad_arguments():
    with pytest.raises(SystemExit):
        kf.main(["--growth", "1.0"])


def test_main_without_out_file_prints_only(fake, tmp_path, monkeypatch, capsys):
    """Without --out the result is only printed; no file is written."""
    f = fake(100000)
    monkeypatch.chdir(tmp_path)
    rc = kf.main(args_for(f.url, "--budget-s", "0"))
    assert rc == 1 and "stop budget" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
