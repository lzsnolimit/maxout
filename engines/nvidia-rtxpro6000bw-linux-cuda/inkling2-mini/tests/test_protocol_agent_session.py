"""Tests of tools/protocol/agent_session.py (session cell) against a small fake OpenAI streaming server.

Requirement (task request A4, 2026-12-10): N streams at the same time, each with its own conversation that grows
turn by turn (a long first context, then turns that add the earlier answer and a new tool result or user
message); the same token budget for every engine; OpenAI-compatible HTTP only, no engine-specific field; metrics
per turn class (first, warm): TTFT p50 and p95, decode tokens/s in the common window, total session time, total
generated tokens / total wall time, errors; the card process record of bench_http.py version 2.
"""
import argparse
import contextlib
import http.server
import io
import json
import pathlib
import sys
import threading
import time

import pytest

sys.dont_write_bytecode = True
PROTOCOL = pathlib.Path(__file__).resolve().parent.parent / "tools" / "protocol"
if str(PROTOCOL) not in sys.path:
    sys.path.insert(0, str(PROTOCOL))
import agent_session as a  # noqa: E402

DATA_DIR = str(pathlib.Path(__file__).resolve().parent.parent / "baselines" / "data")


def sse(obj):
    return ("data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n").encode()


class Fake:
    """A server with a prefix cache by message lists. mode: ok | reasoning | fail_turn1 | sse_error | no_finish |
    bad_lines | no_done."""

    def __init__(self, mode="ok", gap_s=0.002):
        self.mode, self.gap_s = mode, gap_s
        self.bodies, self.seen, self.lock = [], [], threading.Lock()
        fake = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *x):
                pass

            def do_GET(self):
                body = json.dumps({"data": [{"id": "fake"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                msgs = body["messages"]
                with fake.lock:
                    fake.bodies.append(body)
                    turn = (len(msgs) - 2) // 2
                    cached = 0
                    for s in fake.seen:
                        if len(s) <= len(msgs) and msgs[:len(s)] == s:
                            cached = max(cached, sum(len(m["content"]) for m in s) // 4)
                    fake.seen.append(msgs)
                if fake.mode == "fail_turn1" and turn == 1 and "s0 " in msgs[0]["content"]:
                    self.send_response(500)
                    self.send_header("Content-Length", "4")
                    self.end_headers()
                    self.wfile.write(b"oops")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if fake.mode == "bad_lines":
                    self.wfile.write(b": comment\n\ndata: {not json}\n\n")
                    self.wfile.write(sse({"choices": [{"delta": {"tool_calls": [{"id": "x"}]}}]}))
                n = body["max_tokens"]
                key = "reasoning_content" if fake.mode == "reasoning" else "content"
                for i in range(n):
                    self.wfile.write(sse({"choices": [{"delta": {key: "w%d " % i}}]}))
                    self.wfile.flush()
                    time.sleep(fake.gap_s)
                if fake.mode == "sse_error":
                    self.wfile.write(sse({"error": {"message": "late"}}))
                if fake.mode != "no_finish":
                    self.wfile.write(sse({"choices": [{"delta": {}, "finish_reason": "length"}]}))
                pt = sum(len(m["content"]) for m in msgs) // 4
                self.wfile.write(sse({"choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": n,
                                                               "prompt_tokens_details": {"cached_tokens": cached}}}))
                if fake.mode != "no_done":
                    self.wfile.write(sse("[DONE]"))

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def fake():
    made = []

    def make(**kw):
        f = Fake(**kw)
        made.append(f)
        return f

    yield make
    for f in made:
        f.close()


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = a.main(argv)
    return rc, out.getvalue()


BASE = ["--first", "chat,code", "--turns", "3", "--new-tokens", "6,4", "--add-tokens", "50", "--data-dir", DATA_DIR,
        "--card-procs", "off", "--nvidia-smi", "off", "--run-tag", "T"]


def test_dry_run_plan_and_argument_errors():
    rc, out = run_main(["--dry-run", "--streams", "3", "--run-tag", "T", "--data-dir", DATA_DIR])
    lines = out.strip().splitlines()
    assert rc == 0 and len(lines) == 3
    assert "first agent16k" in lines[0] and "first agent64k" in lines[1] and "first agent16k" in lines[2]
    assert "max_tokens [256, 128, 256, 128, 256]" in lines[0]
    args = argparse.Namespace(first="chat", new_tokens="5", streams=2, turns=3, chars_per_token=3.6, run_tag="R")
    p = a.plan(args, a.bh.Data(DATA_DIR))
    assert p[0]["messages"][0]["content"].startswith("[session R s0 chat]") and p[1]["max_tokens"] == [5, 5, 5]
    assert p[0]["messages"] != p[1]["messages"]
    for argv in (["--streams", "0"], ["--new-tokens", "x"], ["--new-tokens", "0"], ["--first", "nope"], ["--first", ","],
                 ["--server-pids", "a"]):
        with pytest.raises(SystemExit) as e:
            run_main(argv + ["--dry-run"])
        assert e.value.code == 2


def test_session_grows_turn_by_turn_with_the_same_budget(fake, tmp_path):
    f = fake()
    rc, out = run_main(["--url", f.url, "--label", "L", "--streams", "3", "--out-dir", str(tmp_path), "--client-sampling"] + BASE)
    assert rc == 0 and "L: session" in out and "card off" in out
    rec = json.loads((tmp_path / "session_L.json").read_text())
    assert rec["tool"] == a.TOOL_VERSION and rec["bench_tool"] == a.bh.TOOL_VERSION and rec["complete"] is True
    assert "temperature" not in rec["request_fields"] and "seed" not in rec["request_fields"]
    assert rec["request_fields"]["ignore_eos"] is True and rec["card"]["status"] == "off"
    assert len(f.bodies) == 9 and all("temperature" not in b and "seed" not in b for b in f.bodies)
    # Only OpenAI fields (and ignore_eos, as in the protocol cells).
    assert all(set(b) <= {"model", "messages", "stream", "max_tokens", "stream_options", "ignore_eos"} for b in f.bodies)
    by = {}
    for b in f.bodies:
        s = int(b["messages"][0]["content"].split(" s", 1)[1].split(" ", 1)[0])
        by.setdefault(s, []).append(b)
    pool = a.tool_pool(a.bh.Data(DATA_DIR))
    for s, bodies in by.items():
        bodies.sort(key=lambda b: len(b["messages"]))
        assert [b["max_tokens"] for b in bodies] == [6, 4, 6]
        for t in (1, 2):
            prev, cur = bodies[t - 1]["messages"], bodies[t]["messages"]
            assert cur[:len(prev)] == prev and len(cur) == len(prev) + 2
            assert cur[-2]["role"] == "assistant" and cur[-2]["content"].startswith("w0 ")
            assert cur[-1] == {"role": "user", "content": a.added_text(pool, s, t, int(50 * 3.6))}
    sm = rec["summary"]
    assert sm["errors"] == 0 and sm["requests"] == 9 and sm["generated_tokens"] == 3 * (6 + 4 + 6)
    assert sm["generated_tps"] > 0 and sm["session_s"] > 0
    assert sm["first"]["requests"] == 3 and sm["warm"]["requests"] == 6
    assert sm["warm"]["cached_tokens"] > 0 and sm["first"]["cached_tokens"] == 0
    assert sm["first"]["decode_window_tps"] is not None and sm["first"]["ttft_s"]["n"] == 3
    assert [w["turn"] for w in sm["warm"]["windows"]] == [1, 2]
    assert len(rec["rows"]) == 9 and rec["rows"][0]["chunk_t"]
    # The added text is the same in another run (the same plan for every engine).
    f2 = fake()
    rc, _ = run_main(["--url", f2.url, "--label", "L2", "--streams", "3", "--out-dir", str(tmp_path), "--temperature", "0.5"] + BASE)
    assert rc == 0 and all(b["temperature"] == 0.5 and b["seed"] == 1234 for b in f2.bodies)
    u1 = sorted(b["messages"][-1]["content"] for b in f.bodies)
    u2 = sorted(b["messages"][-1]["content"] for b in f2.bodies)
    assert u1 == u2


def test_error_stops_the_stream_and_counts(fake, tmp_path):
    f = fake(mode="fail_turn1")
    rc, out = run_main(["--url", f.url, "--label", "E", "--streams", "2", "--out-dir", str(tmp_path), "--no-ignore-eos"] + BASE)
    rec = json.loads((tmp_path / "session_E.json").read_text())
    assert rc == 1 and rec["summary"]["errors"] == 1 and rec["summary"]["requests"] == 5
    assert "ignore_eos" not in rec["request_fields"]
    assert rec["summary"]["warm"]["errors"] == 1 and "HTTP 500" in [r for r in rec["rows"] if r["error"]][0]["error"]
    # A turn index with a failed stream has no window.
    assert rec["summary"]["warm"]["turns_without_window"] >= 1


def test_reasoning_only_answer_goes_back_as_content(fake, tmp_path):
    f = fake(mode="reasoning")
    rc, _ = run_main(["--url", f.url, "--label", "R", "--streams", "1", "--out-dir", str(tmp_path), "--model", "m"] + BASE)
    assert rc == 0
    last = max(f.bodies, key=lambda b: len(b["messages"]))
    assert last["model"] == "m" and last["messages"][-2] == {"role": "assistant", "content": "w0 w1 w2 w3 "}


def test_stream_client_edge_cases(fake):
    body = {"model": "x", "messages": [{"role": "user", "content": "[session T s0 chat]\nhi"}], "stream": True, "max_tokens": 3}
    r = a.stream_chat_text(fake(mode="bad_lines").url, "", body, 5.0, time.monotonic())
    assert r["error"] is None and r["chunk_kinds"] == {"tool_call": 1, "content": 3} and r["_content"] == "w0 w1 w2 "
    r = a.stream_chat_text(fake(mode="sse_error").url, "k", body, 5.0, time.monotonic())
    assert r["error"].startswith("SSE error")
    r = a.stream_chat_text(fake(mode="no_finish").url, "", body, 5.0, time.monotonic())
    assert r["error"] == "stream ended without finish_reason"
    r = a.stream_chat_text(fake(mode="no_done").url, "", body, 5.0, time.monotonic())
    assert r["error"] is None and r["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 3
    r = a.stream_chat_text("http://127.0.0.1:1", "", body, 2.0, time.monotonic())
    assert r["error"].startswith("ConnectionRefusedError") and r["t_end"] >= r["t_send"]
    assert a.answer_text({"_content": "", "_reasoning": ""}) == ""


def test_class_summary_without_windows_and_empty_rows():
    rows = []
    for s, (c0, stop) in enumerate([((1.0, 1.1, 1.2), 1.3), ((2.0, 2.1, 2.2), 2.3)]):
        r = {"stream": s, "turn": 1, "error": None, "chunk_t": list(c0), "t_send": 0.5, "t_end": stop, "t_finish": stop,
             "usage": {"prompt_tokens": 10, "completion_tokens": 3}}
        rows.append(a.bh.finalize(r))
    cs = a.class_summary(rows, {1})
    assert cs["decode_window_tps"] is None and cs["turns_without_window"] == 1 and cs["prompt_tokens"] == 20
    rows[0]["prompt_tokens"] = None
    assert a.class_summary(rows, {1})["prompt_tokens"] is None
    sm = a.summarize([], 2)
    assert sm["requests"] == 0 and sm["generated_tps"] is None and sm["first"]["decode_window_tps"] is None
    assert "session - s" not in a.line("x", a.summarize(rows, 2))
