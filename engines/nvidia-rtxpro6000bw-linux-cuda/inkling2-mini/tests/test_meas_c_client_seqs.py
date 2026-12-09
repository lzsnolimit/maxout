"""Unit tests of tools/meas/c_client.py (fake completions server on 127.0.0.1) and tools/meas/c_make_seqs.py
(fake tokenizers and bench_http modules)."""
import hashlib
import http.server
import json
import random
import runpy
import string
import sys
import threading
import time
import types

import pytest

from test_meas_fakes import MEAS

CLIENT = str(MEAS / "c_client.py")
SEQS = str(MEAS / "c_make_seqs.py")


# ---------------------------------------------------------------------------
# c_client.py
# ---------------------------------------------------------------------------

class Completions(http.server.BaseHTTPRequestHandler):
    """POST /v1/completions: max_tokens tokens "token_id:<first prompt id + j>". First prompt id 999: HTTP 500;
    998: no logprobs. GET /v1/models: one model."""

    log = None
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def reply(self, code, body):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200, json.dumps({"data": [{"id": "fake-model"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.log.append((self.path, body, time.time()))
        first = body["prompt"][0]
        if first == 999:
            return self.reply(500, b"x" * 400)
        toks = ["token_id:%d" % (first + j) for j in range(body["max_tokens"] - 1)] + [7]
        lp = None if first == 998 else {"tokens": toks, "token_logprobs": [-0.5] * len(toks)}
        self.reply(200, json.dumps({"choices": [{"logprobs": lp, "finish_reason": "length"}],
                                    "usage": {"prompt_tokens": len(body["prompt"])}}).encode())


@pytest.fixture
def completions():
    log = []
    handler = type("H", (Completions,), {"log": log})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    th.start()
    yield "http://127.0.0.1:%d" % srv.server_address[1], log
    srv.shutdown()
    srv.server_close()


def test_c_client_passes(completions, tmp_path, monkeypatch, capsys):
    url, log = completions
    seqs = [{"name": "s300", "ids": list(range(100, 400))}, {"name": "s10", "ids": list(range(10, 20))},
            {"name": "s5", "ids": [998, 1, 2, 3, 4]}]
    (tmp_path / "seqs.json").write_text(json.dumps({"seqs": seqs}))
    out = tmp_path / "client.json"
    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    monkeypatch.setattr(sys, "argv", ["c_client.py", str(tmp_path / "seqs.json"), str(out), "--url", url,
                                      "--max-tokens", "3", "--group", "2", "--tag", "tg"])
    runpy.run_path(CLIENT, run_name="__main__")
    res = json.loads(out.read_text())
    assert (res["url"], res["model"], res["max_tokens"]) == (url, "fake-model", 3)
    assert list(res["passes"]) == ["single", "repeat", "batch", "split"] and sleeps == [4, 4, 4, 4]
    salts = [p["salt"] for p in res["passes"].values()]
    assert len(set(salts)) == 4 and all(s.startswith("s4c-tg-") and s.endswith(n) for s, n in zip(salts, res["passes"]))
    single = res["passes"]["single"]["requests"]
    assert single["s300"]["tokens"] == [100, 101, 7] and single["s300"]["token_logprobs"] == [-0.5] * 3
    assert single["s300"]["usage"] == {"prompt_tokens": 300} and single["s300"]["finish_reason"] == "length"
    assert single["s5"]["tokens"] == [] and single["s5"]["token_logprobs"] is None and single["s5"]["error"] is None
    assert res["passes"]["repeat"]["requests"]["s10"]["tokens"] == [7]          # 1 token
    assert res["passes"]["batch"]["requests"]["s10"]["tokens"] == [10, 11, 7]
    sp = res["passes"]["split"]["requests"]
    # prefix: half the length, rounded down to 64, plus 40 (300 -> 168; 10 -> 40, the whole sequence)
    assert sp["s300"]["prefix_len"] == 168 and sp["s10"]["prefix_len"] == 40
    bodies = [b for _, b, _ in log]
    pre = [b for b in bodies if b["cache_salt"] == salts[3] and b["prompt"][0] == 100]
    assert [len(b["prompt"]) for b in pre] == [168, 300]
    b0 = bodies[0]
    assert {k: v for k, v in b0.items() if k not in ("prompt", "cache_salt")} == {
        "model": "fake-model", "max_tokens": 3, "temperature": 0.0, "seed": 1234, "ignore_eos": True, "logprobs": 1,
        "return_tokens_as_token_ids": True, "add_special_tokens": False, "skip_special_tokens": False}
    assert all(p == "/v1/completions" for p, _, _ in log)
    # every pass has its own time window, in order
    ws = [(p["t0"], p["t1"]) for p in res["passes"].values()]
    assert all(a <= b for a, b in ws) and all(ws[i][1] <= ws[i + 1][0] for i in range(3))
    text = capsys.readouterr().out
    assert "pass batch: 3 requests, 0 errors" in text


def test_c_client_http_error(completions, tmp_path, monkeypatch, capsys):
    url, _ = completions
    (tmp_path / "seqs.json").write_text(json.dumps({"seqs": [{"name": "bad", "ids": [999, 1]}]}))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["c_client.py", str(tmp_path / "seqs.json"), str(tmp_path / "o.json"),
                                      "--url", url, "--passes", "single"])
    runpy.run_path(CLIENT, run_name="__main__")
    r = json.loads((tmp_path / "o.json").read_text())["passes"]["single"]["requests"]["bad"]
    assert r["error"] == "HTTP 500: " + "x" * 300 and "tokens" not in r
    text = capsys.readouterr().out
    assert "pass single: 1 requests, 1 errors" in text and "['bad']" in text and "HTTP 500: xxx" in text


def test_c_client_unknown_pass_and_import(completions, tmp_path, monkeypatch, capsys):
    from test_meas_fakes import load
    url, log = completions
    (tmp_path / "seqs.json").write_text(json.dumps({"seqs": [{"name": "a", "ids": [1, 2]}]}))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["c_client.py", str(tmp_path / "seqs.json"), str(tmp_path / "o.json"),
                                      "--url", url, "--passes", "other"])
    load(CLIENT, "c_client_t").main()
    assert json.loads((tmp_path / "o.json").read_text())["passes"]["other"]["requests"] == {} and log == []
    assert "pass other: 0 requests, 0 errors" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# c_make_seqs.py
# ---------------------------------------------------------------------------

class Enc:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    loaded = []

    @classmethod
    def from_file(cls, p):
        cls.loaded.append(p)
        return cls()

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return Enc([ord(c) for c in text])


def rnd_text(seed, n):
    r = random.Random(seed)
    return "".join(r.choice(string.ascii_letters + "  \n") for _ in range(n))


def fake_bench(n_chains):
    b = types.ModuleType("bench_http")

    class Data:
        def __init__(self, d):
            self.dir = d
            self.corpus = rnd_text(1, 30000)
            self.source = rnd_text(2, 200000)
            self.chains = [{"system": "SYS%d " % i + rnd_text(10 + i, 300), "text": rnd_text(20 + i, 7000)}
                           for i in range(n_chains)]

    b.Data = Data
    b.window = lambda text, start, length: (text + text)[start % len(text):][:length]
    b.chain_transcript = lambda chain, max_chars: (chain["system"], chain["text"])
    return b


def run_seqs(monkeypatch, tmp_path, n_chains):
    FakeTokenizer.loaded = []
    bench = fake_bench(n_chains)
    monkeypatch.setitem(sys.modules, "bench_http", bench)
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=FakeTokenizer))
    monkeypatch.setattr(sys, "path", list(sys.path))
    tok = tmp_path / "tokenizer.json"
    tok.write_bytes(b"{\"fake\": 1}")
    out = tmp_path / "seqs.json"
    monkeypatch.setattr(sys, "argv", ["c_make_seqs.py", "/data", str(tok), str(out)])
    runpy.run_path(SEQS, run_name="__main__")
    return json.loads(out.read_text()), bench.Data("/data")


def test_c_make_seqs_file(monkeypatch, tmp_path, capsys):
    res, data = run_seqs(monkeypatch, tmp_path, 7)
    assert res["tokenizer_json_sha256"] == hashlib.sha256(b"{\"fake\": 1}").hexdigest()
    assert res["special_tokens"] == "none added" and FakeTokenizer.loaded == [str(tmp_path / "tokenizer.json")]
    seqs = res["seqs"]
    lens = [512, 768, 1024, 1280, 1536, 1792, 2048]
    names = [n % (i, L) for i, L in enumerate(lens) for n in ("corpus_%d_%d", "source_%d_%d", "agent_%d_%d")]
    assert [s["name"] for s in seqs] == names + ["source_long_16384", "source2_long_16384", "agent_long_16384"]
    assert [s["n"] for s in seqs] == [L for L in lens for _ in range(3)] + [16384] * 3
    by = {s["name"]: s for s in seqs}
    win = sys.modules["bench_http"].window
    assert by["corpus_0_512"]["ids"] == [ord(c) for c in win(data.corpus, 997, 512 * 12)[:512]]
    assert by["source_2_1024"]["ids"] == [ord(c) for c in win(data.source, 70001 * 2 + 313, 1024 * 12)[:1024]]
    assert by["source2_long_16384"]["ids"] == [ord(c) for c in win(data.source, 3 * 200000 // 5, 16384 * 12)[:16384]]
    # agent sequence i starts with session i + 1, without the system prompt; the long one has the system prompt
    texts = [c["text"] for c in data.chains]
    assert by["agent_0_512"]["ids"] == [ord(c) for c in "\n\n".join(texts[1:] + texts[:1])[:512]]
    assert by["agent_long_16384"]["ids"][:4] == [ord(c) for c in "SYS0"]
    s = by["corpus_1_768"]
    assert s["sha256"] == hashlib.sha256(",".join(map(str, s["ids"])).encode()).hexdigest()[:16]
    assert s["source"] == "realistic_mixed_corpus.txt" and by["agent_1_768"]["source"] == "pisub.json"
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 24 and out[0] == "corpus_0_512 512 %s max_id %d" % (by["corpus_0_512"]["sha256"],
                                                                           max(by["corpus_0_512"]["ids"]))


def test_c_make_seqs_refuses_prefix_sequences(monkeypatch, tmp_path):
    # with 3 sessions, agent sequences 0 and 3 start with the same session: same first 256 ids
    with pytest.raises(AssertionError) as e:
        run_seqs(monkeypatch, tmp_path, 3)
    assert e.value.args[0] == ("agent_0_512", "agent_3_1280")
    assert not (tmp_path / "seqs.json").exists()


def test_c_make_seqs_import_runs_nothing(monkeypatch):
    from test_meas_fakes import load
    monkeypatch.setitem(sys.modules, "bench_http", fake_bench(1))
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=FakeTokenizer))
    monkeypatch.setattr(sys, "path", list(sys.path))
    FakeTokenizer.loaded = []
    mod = load(SEQS, "c_make_seqs_t")
    assert mod.LENS == [512, 768, 1024, 1280, 1536, 1792, 2048] and mod.LONG == 16384 and FakeTokenizer.loaded == []
