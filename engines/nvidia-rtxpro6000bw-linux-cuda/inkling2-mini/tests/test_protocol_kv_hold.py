"""Tests of tools/protocol/kv_hold_test.py (protocol cell K) against small fake OpenAI streaming servers on
127.0.0.1 that hold, queue, stall, preempt (counter) or fail.

Requirement (review of 2026-12-09, finding B1, and the task request): a step passes only when all N streams make
decode progress in one common window after the last stream got its first token, with no gap in that window
long enough for a re-prefill, and without a growing preemption counter when the server has one. A server that
queues streams, stalls a stream or counts a preemption must fail the step.
"""
import argparse
import contextlib
import http.server
import io
import json
import pathlib
import re
import sys
import threading
import time

import pytest

sys.dont_write_bytecode = True
PROTOCOL = pathlib.Path(__file__).resolve().parent.parent / "tools" / "protocol"
if str(PROTOCOL) not in sys.path:
    sys.path.insert(0, str(PROTOCOL))
import kv_hold_test as k  # noqa: E402


def sse(obj):
    return ("data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n").encode()


class Fake:
    """state: pool (tokens or None), prefill_s (serial), gap_s, tpc (tokens per chunk), stall (size, chunk, s),
    preempt_at (size), http400_above (size), finish, usage."""

    def __init__(self, **kw):
        self.st = dict(pool=None, prefill_s=0.0, gap_s=0.01, tpc=1, stall=None, preempt_at=None,
                       http400_above=None, finish=True, usage=True, metrics_code=200, hist=False)
        self.st.update(kw)
        self.used, self.cond, self.prefill_lock = 0, threading.Condition(), threading.Lock()
        self.preemptions, self.bodies, self.finished = 0, [], 0
        fake = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    body, code = json.dumps({"data": [{"id": "fake"}]}).encode(), 200
                elif self.path == "/metrics":
                    code = fake.st["metrics_code"]
                    body = ("# HELP x\n# TYPE vllm:num_preemptions_total counter\n"
                            "vllm:num_preemptions_total{model=\"m\"} %d\nother_total 5\nbad_line\n"
                            "sglang:num_retracted_reqs nan_value\n" % fake.preemptions).encode()
                    if fake.preemptions:
                        body += b"new_swap_total 1\n"
                    if fake.st["hist"]:   # a vLLM histogram: _bucket and _count grow with every finished request
                        body += ('vllm:request_num_preemptions_bucket{le="1.0"} %d\nvllm:request_num_preemptions_count %d\n'
                                 'vllm:request_num_preemptions_sum %d\nvllm:request_num_preemptions_created %.1f\n' % (
                                     fake.finished, fake.finished, fake.preemptions, time.time())).encode()
                else:
                    body, code = b"{}", 404
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.bodies.append(body)
                text = body["messages"][0]["content"]
                m = re.search(r"stream (\d+) size (\d+)\]", text)
                stream, size = int(m.group(1)), int(m.group(2))
                st = fake.st
                if st["http400_above"] is not None and size > st["http400_above"]:
                    msg = b"too long"
                    self.send_response(400)
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)
                    return
                with fake.cond:
                    while st["pool"] is not None and fake.used + size > st["pool"]:
                        fake.cond.wait()
                    fake.used += size
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    with fake.prefill_lock:
                        time.sleep(st["prefill_s"])
                    n = body["max_tokens"] // st["tpc"]
                    if st["preempt_at"] is not None and size >= st["preempt_at"] and stream == 0:
                        fake.preemptions += 1
                    for i in range(n):
                        if st["stall"] and size >= st["stall"][0] and stream == 0 and i == st["stall"][1]:
                            time.sleep(st["stall"][2])
                        self.wfile.write(sse({"choices": [{"delta": {"content": "w"}}]}))
                        self.wfile.flush()
                        time.sleep(st["gap_s"])
                    if st["finish"]:
                        self.wfile.write(sse({"choices": [{"delta": {}, "finish_reason": "length"}]}))
                    if st["usage"]:
                        self.wfile.write(sse({"choices": [], "usage": {"prompt_tokens": size,
                                                                       "completion_tokens": n * st["tpc"]}}))
                    self.wfile.write(sse("[DONE]"))
                finally:
                    with fake.cond:
                        fake.finished += 1
                        fake.used -= size
                        fake.cond.notify_all()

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


def ns(url, **kw):
    base = dict(url=url, streams=3, start_tokens=100, growth=2.0, refine=0, gen_tokens=20, max_gen_tokens=20,
                min_window_chunks=5, stall_factor=20.0, prefill_bound_tps=1000.0, metrics_url="",
                counter_regex=k.COUNTER_RE, max_total=3 * 400, budget_s=600.0, timeout=10.0, chars_per_token=4.0,
                extra_body={})
    base.update(kw)
    return argparse.Namespace(**base)


def quiet(*a):
    pass


def test_make_prompt_unique_and_sized():
    p = k.make_prompt("T", 2, 1000, 4.0)
    assert p.startswith("[kv hold T stream 2 size 1000]") and 4000 <= len(p) < 4020
    assert p == k.make_prompt("T", 2, 1000, 4.0) and p != k.make_prompt("T", 3, 1000, 4.0)


def test_holding_server_passes_until_max_total(fake):
    f = fake()
    res = k.hold(ns(f.url), "fake", "t1", log=quiet)
    assert [s["size_tokens"] for s in res["steps"]] == [100, 200, 400, 800]
    assert [s["ok"] for s in res["steps"]] == [True, True, True, False]
    assert res["stop_reason"] == "max_total" and res["largest_passing_size"] == 400
    assert res["held_prompt_tokens"] == 1200 and res["token_source"] == "usage"
    assert res["held_tokens_at_window_start"] >= 1200 + 3
    # limit = min(20 x ~10 ms, 400 / 1000 s): the stall limit is below the time of a re-prefill
    assert res["reprefill_excluded"] is True and res["counters_checked"] is False
    last = res["steps"][2]
    assert last["window_chunks_min"] >= 5 and last["window_gap_p50_s"] > 0
    assert all(b["ignore_eos"] and b["stream"] and b["temperature"] == 0 for b in f.bodies)


def test_queueing_server_fails_and_refine_finds_the_pool(fake):
    f = fake(pool=3 * 250)
    res = k.hold(ns(f.url, refine=2, max_total=10 ** 6), "fake", "t2", log=quiet)
    sizes = [(s["size_tokens"], s["ok"]) for s in res["steps"]]
    assert sizes == [(100, True), (200, True), (400, False), (300, False), (250, True)]
    # A queued stream gives no common window; under load its first chunk can come just inside the window of
    # the others, and the step then fails as a thin window. Both are the failure that the test needs.
    assert all(s["reason"] in ("no_common_window", "thin_window") for s in res["steps"] if not s["ok"])
    assert all(s["reason"] is None for s in res["steps"] if s["ok"])
    assert res["largest_passing_size"] == 250 and res["held_prompt_tokens"] == 750
    assert res["first_failure"]["size_tokens"] == 300


def test_serial_prefill_raises_gen_tokens_and_passes(fake):
    f = fake(prefill_s=0.15)
    a = ns(f.url, gen_tokens=8, max_gen_tokens=400, max_total=3 * 100)
    res = k.hold(a, "fake", "t3", log=quiet)
    first = res["steps"][0]
    assert first["superseded"] is True and first["reason"] in ("no_common_window", "thin_window")
    assert res["steps"][1]["ok"] is True and res["steps"][1]["gen_tokens"] == first["gen_needed"] > 8
    assert res["largest_passing_size"] == 100 and res["stop_reason"] == "max_total"


def test_gen_raise_holds_for_one_step_only(fake):
    # Defect 2 of res-a2.md: the raised gen_tokens stayed for all later steps. Now each step starts with
    # --gen-tokens and records the value it ran with.
    f = fake(prefill_s=0.15)
    res = k.hold(ns(f.url, gen_tokens=8, max_gen_tokens=400, max_total=3 * 200), "fake", "t3b", log=quiet)
    sizes = [(st["size_tokens"], st.get("gen_tokens"), st.get("superseded", False)) for st in res["steps"]]
    assert sizes[0] == (100, 8, True) and sizes[1][0] == 100 and sizes[1][1] > 8
    assert sizes[2] == (200, 8, True) and sizes[3][0] == 200 and sizes[3][1] > 8
    assert res["largest_passing_size"] == 200 and res["complete"] is True and res["stop_reason"] == "max_total"
    assert {b["max_tokens"] for b in f.bodies} == {8, sizes[1][1], sizes[3][1]}


def test_histogram_series_do_not_fail_a_step(fake):
    # Defect 1 of res-a2.md: the _bucket and _count series of vllm:request_num_preemptions grow with every finished
    # request; they must not fail rule 4. Its _sum series (the preemptions) still does.
    f = fake(hist=True)
    res = k.hold(ns(f.url, metrics_url=f.url + "/metrics", max_total=3 * 200), "fake", "t5b", log=quiet)
    assert [st["ok"] for st in res["steps"]] == [True, True, False] and res["stop_reason"] == "max_total"
    assert res["counters_checked"] is True and res["steps"][1]["counters"] == {"grew": {}}
    c = k.read_counters(f.url + "/metrics", k.COUNTER_RE)
    assert "vllm:request_num_preemptions_sum" in c
    assert not any(n.endswith(("_bucket", "_count", "_created")) or "_bucket{" in n for n in c)
    f2 = fake(hist=True, preempt_at=200)
    res = k.hold(ns(f2.url, metrics_url=f2.url + "/metrics"), "fake", "t5c", log=quiet)
    assert "vllm:request_num_preemptions_sum" in res["steps"][1]["counters"]["grew"]


def test_result_file_after_each_step(fake, tmp_path):
    # Defect 3 of res-a2.md: the result file was written only at the end. Now on_step gets the partial result
    # after each step, and main writes it to --out (complete false until the end).
    f = fake(pool=3 * 100)
    seen = []
    res = k.hold(ns(f.url, refine=1), "fake", "t10", log=quiet, on_step=lambda r: seen.append(json.loads(json.dumps(r))))
    assert [len(r["steps"]) for r in seen] == [1, 2, 3] and all(r["complete"] is False for r in seen)
    assert seen[0]["largest_passing_size"] == 100 and seen[0]["first_failure"] is None
    assert seen[1]["first_failing_size"] == 200 and res["complete"] is True and len(res["steps"]) == 3
    out = tmp_path / "kv.json"
    calls = []
    real = k.json.dump

    def spy(obj, fh, **kw):
        calls.append(obj["complete"])
        return real(obj, fh, **kw)
    k.json.dump = spy
    try:
        rc, _ = run_main(["--url", f.url, "--streams", "3", "--start-tokens", "100", "--growth", "2", "--gen-tokens", "20",
                          "--max-gen-tokens", "20", "--min-window-chunks", "5", "--prefill-bound-tps", "1000",
                          "--refine", "0", "--out", str(out)])
    finally:
        k.json.dump = real
    assert rc == 0 and calls == [False, False, True]
    assert json.loads(out.read_text())["complete"] is True and not (tmp_path / "kv.json.tmp").exists()


def test_stall_after_the_first_token_fails(fake):
    f = fake(stall=(200, 8, 0.6))
    res = k.hold(ns(f.url), "fake", "t4", log=quiet)
    bad = res["first_failure"]
    assert (bad["size_tokens"], bad["reason"]) == (200, "stall") and "gap" in bad["detail"]
    assert res["largest_passing_size"] == 100


def test_preemption_counter_fails(fake):
    f = fake(preempt_at=200)
    res = k.hold(ns(f.url, metrics_url=f.url + "/metrics"), "fake", "t5", log=quiet)
    assert res["steps"][0]["ok"] and res["steps"][0]["counters"] == {"grew": {}}
    bad = res["steps"][1]
    assert bad["reason"] == "preempt_counter"
    assert set(bad["counters"]["grew"]) == {'vllm:num_preemptions_total{model="m"}', "new_swap_total"}
    assert res["counters_checked"] is True


def test_unreadable_metrics_are_recorded_not_failed(fake):
    f = fake(metrics_code=500)
    res = k.hold(ns(f.url, metrics_url=f.url + "/metrics", max_total=3 * 100), "fake", "t6", log=quiet)
    assert res["steps"][0]["ok"] and res["steps"][0]["counters"]["error"].startswith("HTTPError")
    assert res["counters_checked"] is False


def test_read_counters_parsing(fake):
    f = fake()
    c = k.read_counters(f.url + "/metrics", k.COUNTER_RE)
    assert c == {'vllm:num_preemptions_total{model="m"}': 0.0}
    assert k.read_counters(f.url + "/metrics", "other")["other_total"] == 5.0
    assert "_error" in k.read_counters("http://127.0.0.1:1/metrics", "x", timeout=2)


def test_request_errors_fail_the_step(fake):
    f = fake(http400_above=150)
    res = k.hold(ns(f.url, refine=2), "fake", "t7", log=quiet)
    bad = res["steps"][1]
    assert bad["reason"] == "error" and bad["detail"] == "HTTP 400: too long"
    assert [s["size_tokens"] for s in res["steps"]] == [100, 200, 150, 175]
    assert res["steps"][2]["ok"] is True and res["largest_passing_size"] == 150


def test_stream_request_without_finish_or_tokens(fake):
    f = fake(finish=False, usage=False)
    r = k.stream_request(f.url, "m", "[kv hold x stream 0 size 10] hi", 3, 5.0, {}, time.monotonic())
    assert r["error"] == "stream ended without finish_reason" and len(r["chunk_t"]) == 3
    assert r["prompt_tokens"] is None
    r = k.stream_request(f.url, "m", "[kv hold x stream 0 size 10] hi", 0, 5.0, {}, time.monotonic())
    assert r["error"] == "no token received"
    r = k.stream_request("http://127.0.0.1:1", "m", "x", 3, 2.0, {}, time.monotonic())
    assert r["error"].startswith("ConnectionRefusedError")


def test_stream_request_sse_lines():
    base = [b": comment\n\n", b"data: {bad\n\n", sse({"choices": [{"delta": {"reasoning": "r"}}]}),
            sse({"choices": [{"delta": {"tool_calls": [{}]}, "finish_reason": "tool_calls"}]}),
            sse({"choices": [{"delta": {}, "finish_reason": "stop"}]})]
    box = [base]  # first reply: ends without [DONE] (server closes); second reply: an SSE error

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            for e in box[0]:
                self.wfile.write(e)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = "http://127.0.0.1:%d" % srv.server_address[1]
        r = k.stream_request(url, "m", "x", 3, 5.0, {"top_k": 1}, time.monotonic())
        assert len(r["chunk_t"]) == 2 and r["finish_reason"] == "tool_calls" and r["error"] is None
        box[0] = base + [sse({"error": {"m": "x"}})]
        r = k.stream_request(url, "m", "x", 3, 5.0, {}, time.monotonic())
        assert r["error"].startswith("SSE error")
    finally:
        srv.shutdown()
        srv.server_close()


def test_judge_edge_cases():
    a = ns("http://x", min_window_chunks=3)

    def r(ct, fin, pt=100, ct_tok=None):
        return {"error": None, "chunk_t": ct, "t_finish": fin, "finish_reason": "length", "prompt_tokens": pt,
                "completion_tokens": ct_tok, "prompt_chars": 400, "t_send": 0.0, "t_end": fin}

    # one chunk per stream: no gap, no gen estimate, thin window
    s = k.judge(a, 100, [r([1.0], 2.0), r([1.5], 2.5)], 1)
    assert s["reason"] == "thin_window" and s["gen_needed"] is None
    # usage missing: estimated prompt tokens, token count from chunks
    s = k.judge(a, 100, [r([0.0, 0.1, 0.2, 0.3, 0.4], 0.45, pt=None), r([0.0, 0.1, 0.2, 0.3, 0.4], 0.45)], 5)
    assert s["ok"] and s["token_source"] == "estimate" and s["held_prompt_tokens"] == 200
    # two stalled streams: the worse one is reported
    rows = [r([0.0, 0.1, 0.2, 0.3, 1.3, 1.4], 1.45), r([0.0, 0.1, 0.2, 0.3, 2.3, 2.4], 2.45),
            r([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4], 1.45)]
    s = k.judge(a, 100, rows, 5)
    assert s["reason"] == "stall" and s["detail"].startswith("gap 2.000 s")  # stream 1: 0.3 -> 2.3, past the end


def test_budget_and_refine_limits(fake):
    f = fake(pool=3 * 100)
    res = k.hold(ns(f.url, growth=1.001, refine=3), "fake", "t8", log=quiet)
    assert [s["size_tokens"] for s in res["steps"]] == [100, 101]  # mid = 100: no refine step
    res = k.hold(ns(f.url, budget_s=-1.0, refine=3), "fake", "t9", log=quiet)
    assert res["stop_reason"] == "budget" and res["largest_passing_size"] is None
    assert res["held_prompt_tokens"] == 0 and res["reprefill_excluded"] is None


def run_main(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = k.main(argv)
    return rc, out.getvalue()


def test_main(fake, tmp_path, capsys):
    f = fake()
    out = tmp_path / "kv.json"
    rc, text = run_main(["--url", f.url, "--streams", "2", "--start-tokens", "100", "--growth", "2",
                         "--gen-tokens", "20", "--max-gen-tokens", "20", "--min-window-chunks", "5",
                         "--prefill-bound-tps", "1000", "--max-total", "250", "--refine", "0",
                         "--extra-body", "{\"top_p\": 1}", "--out", str(out)])
    assert rc == 0 and "held_prompt_tokens 200 (usage)" in text
    res = json.loads(out.read_text())
    assert res["model"] == "fake" and res["tag"] and res["tool"] == k.TOOL_VERSION
    assert all(b["top_p"] == 1 for b in f.bodies)
    f.st["http400_above"] = 0
    rc, text = run_main(["--url", f.url, "--model", "m", "--streams", "2", "--start-tokens", "100", "--tag", "x"])
    assert rc == 1 and "largest passing size None" in text
    for argv in (["--growth", "1"], ["--extra-body", "[1]"], ["--extra-body", "{x"]):
        with pytest.raises(SystemExit) as e:
            k.main(argv)
        assert e.value.code == 2
    capsys.readouterr()
