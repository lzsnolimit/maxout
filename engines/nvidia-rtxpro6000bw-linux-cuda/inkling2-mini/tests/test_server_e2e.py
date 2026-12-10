"""End-to-end test of tools/mx_server with the fake engine: the benchmark client baselines/bench_http.py at 1, 4,
8 and 16 streams must finish with 0 errors, and the counters of /api/status must show the rounds.

Needs the built mx_server: env MX_SERVER_BIN (ctest sets it; see cmake/server.cmake). The tokenizer is
env MX_TOKENIZER_JSON (the official tokenizer.json) when it exists, else tests/data/mini_tokenizer.json.
The server binds 127.0.0.1 on a port that the system chooses (--port 0 --port-file).
"""
import http.client
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import pytest

ENGINE = pathlib.Path(__file__).resolve().parent.parent
BENCH = ENGINE / "baselines" / "bench_http.py"
SERVER = os.environ.get("MX_SERVER_BIN", "")
TOK = os.environ.get("MX_TOKENIZER_JSON", "")
if not (TOK and os.path.isfile(TOK)):
    TOK = str(ENGINE / "tests" / "data" / "mini_tokenizer.json")

pytestmark = pytest.mark.skipif(not (SERVER and os.path.isfile(SERVER)), reason="MX_SERVER_BIN not set or absent")


def data_dir(tmp):
    """baselines/data, or a copy of the same three files from the 4060 engine (read only there)."""
    d = ENGINE / "baselines" / "data"
    if (d / "pisub.json").exists() and (d / "realistic_mixed_corpus.txt").exists():
        return str(d)
    src = ENGINE.parents[1] / "nvidia-rtx4060ti-win-cuda" / "inkling2-mini" / "tests" / "data"
    if not (src / "realistic_mixed_corpus.txt").exists():
        pytest.skip("no bench data: a tree copy without baselines/data and without the 4060 engine")
    out = tmp / "bench_data"
    out.mkdir()
    for rel in ("realistic_mixed_corpus.txt", "long_context_source.txt", "pi_session/pisub.json"):
        shutil.copy(str(src / rel), str(out))
    return str(out)


def get(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        c.request("GET", path)
        r = c.getresponse()
        return r.status, json.loads(r.read().decode())
    finally:
        c.close()


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mx_server")
    port_file = tmp / "port"
    log = open(str(tmp / "server.log"), "w")
    # Simulated device time: 2 ms per round + 50 us per row, 1 us per prefill token.
    p = subprocess.Popen([SERVER, "--fake-engine", "--tokenizer", TOK, "--host", "127.0.0.1", "--port", "0",
                          "--port-file", str(port_file), "--streams", "16", "--chunk", "2048",
                          "--fake-round-us", "2000", "--fake-row-us", "50", "--fake-prefill-us-per-token", "1"],
                         stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        if port_file.exists() or p.poll() is not None:
            break
        time.sleep(0.05)
    assert p.poll() is None, (tmp / "server.log").read_text()
    port = int(port_file.read_text())
    yield {"port": port, "tmp": tmp}
    p.terminate()
    try:
        assert p.wait(timeout=20) == 0
    finally:
        if p.poll() is None:
            p.kill()
        log.close()


def test_routes(server):
    st, body = get(server["port"], "/health")
    assert st == 200 and body == {"status": "ok"}
    st, body = get(server["port"], "/v1/models")
    assert st == 200 and body["data"][0]["id"] == "inkling-2-mini"


def test_bench_http_1_4_8_16_streams(server, tmp_path):
    out = tmp_path / "bench"
    cmd = [sys.executable, str(BENCH), "--targets", "A=http://127.0.0.1:%d" % server["port"], "--workloads", "chat",
           "--concurrency", "1,4,8,16", "--max-tokens", "64", "--ignore-eos", "--nvidia-smi", "off",
           "--data-dir", data_dir(tmp_path), "--out-dir", str(out), "--run-tag", "e2e"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    seen = set()
    for f in sorted(out.glob("A_rep0_chat_c*_m64.json")):
        rec = json.loads(f.read_text())
        s = rec["cold"]["summary"]
        c = rec["concurrency"]
        seen.add(c)
        assert s["errors"] == 0 and s["ok"] == c, s["error_samples"]
        assert s["token_source"] == ["usage"]
        assert s["completion_tokens_usage_total"] == 64 * c
        assert s["finish_reasons"] == {"length": c}
        for row in rec["cold"]["rows"]:
            assert row["tokens"] == 64 and row["prompt_tokens"] > 100
            assert row["chunk_kinds"].get("reasoning", 0) > 0 and row["chunk_kinds"].get("content", 0) > 0
    assert seen == {1, 4, 8, 16}
    st, status = get(server["port"], "/api/status")
    sch = status["scheduler"]
    assert sch["errors"] == 0 and sch["cancelled"] == 0
    assert sch["active_peak"] == 16
    assert "16" in sch["rounds_by_rows"]
    assert sch["decoding"] == 0 and sch["queued"] == 0
    assert sch["kv_free_tokens"] == sch["kv_total_tokens"]
    # The phase timers and the idle time are counted.
    assert status["phase_ms"]["decode"] > 0 and status["phase_ms"]["idle"] > 0


def test_disconnect_cancels(server):
    port = server["port"]
    before = get(port, "/api/status")[1]["scheduler"]["cancelled"]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    body = {"messages": [{"role": "user", "content": "go"}], "stream": True, "max_tokens": 100000}
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    assert r.status == 200
    assert r.readline().startswith(b"data: ")
    r.close()  # the response holds the socket: close both
    c.close()
    for _ in range(200):
        sch = get(port, "/api/status")[1]["scheduler"]
        if sch["cancelled"] == before + 1 and sch["decoding"] == 0:
            break
        time.sleep(0.02)
    assert sch["cancelled"] == before + 1 and sch["decoding"] == 0


def test_prefix_cache_hit_reports_cached_tokens(tmp_path):
    """--prefix-cache with a fake engine that has checkpoints: the same request again takes the parked slot; its
    usage shows the cached prompt tokens, the text is the same, and no prefill token is added."""
    port_file = tmp_path / "port"
    log = open(str(tmp_path / "server.log"), "w")
    p = subprocess.Popen([SERVER, "--fake-engine", "--fake-checkpoints", "--prefix-cache", "--first-burst", "4",
                          "--tokenizer", TOK, "--port", "0", "--port-file", str(port_file), "--streams", "2"],
                         stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            if port_file.exists() or p.poll() is not None:
                break
            time.sleep(0.05)
        assert p.poll() is None, (tmp_path / "server.log").read_text()
        port = int(port_file.read_text())

        def ask(text, **extra):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            body = dict({"messages": [{"role": "user", "content": text}], "max_tokens": 12, "temperature": 0}, **extra)
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            d = json.loads(r.read().decode())
            c.close()
            return d

        a = ask("alpha beta gamma")
        b = ask("alpha beta gamma")
        other = ask("delta")
        sampled = ask("alpha beta gamma", temperature=0.7)
        assert "prompt_tokens_details" not in a["usage"]
        assert b["usage"]["prompt_tokens_details"]["cached_tokens"] == b["usage"]["prompt_tokens"]
        assert a["choices"][0]["message"] == b["choices"][0]["message"] and b["usage"]["completion_tokens"] == 12
        assert "prompt_tokens_details" not in other["usage"] and "prompt_tokens_details" not in sampled["usage"]
        st, status = get(port, "/api/status")
        sch = status["scheduler"]
        assert status["config"]["prefix_cache"] == 1 and status["config"]["first_burst"] == 4
        assert sch["cache_hits"] == 1 and sch["cache_hit_tokens"] == a["usage"]["prompt_tokens"]
        assert sch["prefill_tokens"] == 2 * a["usage"]["prompt_tokens"] + other["usage"]["prompt_tokens"]
        assert sch["parked"] >= 1 and sch["errors"] == 0
    finally:
        p.terminate()
        try:
            p.wait(timeout=20)
        finally:
            if p.poll() is None:
                p.kill()
            log.close()
