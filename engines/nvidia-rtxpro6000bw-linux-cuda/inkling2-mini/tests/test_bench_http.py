"""Tests of baselines/bench_http.py against an in-process fake OpenAI streaming server on 127.0.0.1."""
import argparse
import contextlib
import io
import json
import os
import runpy
import socket
import subprocess
import sys

import pytest

import bench_http as b
from conftest import BASELINES, sse

def _data_dir():
    """baselines/data (not tracked). When it is missing, do the work of prepare_data.sh."""
    d = BASELINES / "data"
    if not (d / "pisub.json").exists():
        import shutil
        src = BASELINES.parents[2] / "nvidia-rtx4060ti-win-cuda" / "inkling2-mini" / "tests" / "data"
        d.mkdir(exist_ok=True)
        for rel in ("realistic_mixed_corpus.txt", "long_context_source.txt", "pi_session/pisub.json"):
            shutil.copy(str(src / rel), str(d))
    return str(d)


DATA = b.Data(_data_dir())


def args_ns(**kw):
    base = dict(api_key="", timeout=5.0, rounds=1, chars_per_token=3.6, temperature=0.0, seed=7,
                no_stream_usage=False, ignore_eos=False, extra_body={})
    base.update(kw)
    return argparse.Namespace(**base)


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = b.main(argv)
    return rc, out.getvalue(), err.getvalue()


def row(chunk_t, t_send=0.0, t_end=None, usage=None, error=None, finish="stop", prompt_chars=400, itl=True):
    r = {"chunk_t": list(chunk_t), "t_send": t_send, "t_end": t_end if t_end is not None else
         ((chunk_t[-1] if chunk_t else t_send) + 0.01), "usage": usage, "error": error, "finish_reason": finish,
         "prompt_chars": prompt_chars}
    return b.finalize(r)


# ---------------------------------------------------------------------------
# Prompt data and workloads
# ---------------------------------------------------------------------------

def test_window_moves_to_line_start_and_wraps():
    text = "abc\ndef\nghi\n"
    assert b.window(text, 1, 4) == "def\n"            # moved past the next newline
    assert b.window(text, 1 + len(text), 4) == "def\n"  # start is taken modulo the length
    # Too short at the end: wraps to the start. The joining newline is not counted (length + 1 characters).
    assert b.window(text, 5, 6) == "ghi\n" + "\n" + "ab"
    assert b.window(text, 9, 6) == "\n" + "abc\nde"      # moved to the end of the text: all from the start
    far = "x" * 500 + "\n" + "y" * 10
    assert b.window(far, 0, 5) == "xxxxx"              # newline 400 or more characters away: no move
    assert b.window("abc", 0, 2) == "ab"               # no newline at all


def test_flat_content():
    assert b.flat_content(None) == ""
    assert b.flat_content("s") == "s"
    parts = [{"type": "text", "text": "t1"}, {"type": "image"}, {}, 5]
    assert b.flat_content(parts) == "t1\n[image]\n[part]\n5"
    assert b.flat_content({"a": "\u00e9"}) == '{"a": "\u00e9"}'


def test_chain_transcript_roles_and_limit():
    chain = {"messages": [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "ok", "reasoning_content": "think",
         "tool_calls": [{"function": {"name": "read", "arguments": "{\"p\": 1}"}}, {}]},
        {"role": "tool", "content": [{"type": "text", "text": "file"}]},
        {"role": "critic", "content": "note"},
    ]}
    system, tr = b.chain_transcript(chain, 10 ** 6)
    assert system == "SYS"
    assert tr == ("[user]\nhello\n\n[assistant]\n(thinking) think\nok\n(tool call) read {\"p\": 1}\n"
                  "(tool call) None None\n\n[tool result]\nfile\n\n[critic]\nnote\n")
    # The first message is always kept; the next one that does not fit stops the transcript.
    system, tr = b.chain_transcript(chain, 3)
    assert tr == "[user]\nhello\n"
    # Without a system message every message is in the transcript.
    system, tr = b.chain_transcript({"messages": chain["messages"][1:2]}, 100)
    assert (system, tr) == ("", "[user]\nhello\n")
    assert b.chain_transcript({"messages": []}, 100) == ("", "")


@pytest.mark.parametrize("workload", sorted(b.WORKLOADS))
def test_build_prompt_sizes_and_determinism(workload):
    target_chars = b.WORKLOADS[workload][0] * 3.6
    seen = set()
    for n in range(6):
        msgs = b.build_prompt(DATA, workload, n, 3.6)
        assert [m["role"] for m in msgs] == ["system", "user"]
        size = sum(len(m["content"]) for m in msgs)
        assert abs(size - target_chars) / target_chars < 0.02, (workload, n, size)
        assert msgs == b.build_prompt(DATA, workload, n, 3.6)
        seen.add(msgs[1]["content"])
    assert len(seen) == 6  # different prompt numbers give different prompts
    # chars_per_token scales the size
    small = sum(len(m["content"]) for m in b.build_prompt(DATA, workload, 0, 1.8))
    assert small < 0.6 * target_chars


def test_build_prompt_content_kinds():
    chat = b.build_prompt(DATA, "chat", 1, 3.6)
    assert chat[1]["content"].endswith(b.CHAT_QUESTIONS[1])
    code = b.build_prompt(DATA, "code", 0, 3.6)
    assert code[1]["content"].endswith(b.CODE_TASK)
    agent = b.build_prompt(DATA, "agent16k", 3, 3.6)
    assert agent[1]["content"].startswith("Session so far:")
    assert agent[1]["content"].endswith(b.AGENT_TASK)
    assert agent[0]["content"] == b.chain_transcript(DATA.chains[3], 0)[0]


def test_with_header_does_not_change_input():
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    out = b.with_header(msgs, "[H]")
    assert out[0]["content"] == "[H]\nS" and out[1] == msgs[1]
    assert msgs[0]["content"] == "S"


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def test_parse_base_and_headers():
    assert b.parse_base("http://h:81/x/") == ("http", "h", 81, "/x")
    assert b.parse_base("http://h") == ("http", "h", 80, "")
    assert b.parse_base("https://h/") == ("https", "h", 443, "")
    for bad in ("ftp://h", "http://", "h:80"):
        with pytest.raises(SystemExit):
            b.parse_base(bad)
    assert b.api_headers("") == {"Content-Type": "application/json", "Accept": "text/event-stream"}
    assert b.api_headers("k")["Authorization"] == "Bearer k"


def test_get_json_and_detect_model(server):
    assert b.get_json(server.url, "/v1/models", "")["data"][0]["id"] == "fake-model-A"
    assert b.detect_model(server.url, "") == "fake-model-A"
    with pytest.raises(RuntimeError, match="HTTP 404"):
        b.get_json(server.url, "/other", "")
    server.state["models_code"] = 503
    with pytest.raises(SystemExit, match="pass --model"):
        b.detect_model(server.url, "")


def test_stream_chat_usage_and_chunks(server):
    body = {"model": "m", "messages": [], "stream": True, "stream_options": {"include_usage": True}}
    r = b.stream_chat(server.url, "key1", body, 5.0, 0.0)
    assert r["error"] is None
    assert r["finish_reason"] == "length"
    assert r["usage"]["completion_tokens"] == 4
    assert len(r["chunk_t"]) == 4 and r["chunk_t"] == sorted(r["chunk_t"])
    assert r["chunk_kinds"] == {"content": 4}
    assert r["content_chars"] == len("Hello world") and r["reasoning_chars"] == 0
    assert r["text_head"] == "Hello world"
    assert r["t_send"] <= r["chunk_t"][0] <= r["t_end"]
    assert server.requests()[0]["auth"] == "Bearer key1"
    assert server.requests()[0]["path"] == "/v1/chat/completions"


def test_stream_chat_kinds_bad_lines_and_sse_error(server):
    long = "x" * 10

    def events(body, st):
        evs = [sse({"choices": [{"delta": {"reasoning_content": "abc"}}]}),
               sse({"choices": [{"delta": {"reasoning": "de"}}]}),
               sse({"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}),
               "data: {not json\n\n",
               sse({"error": {"message": "overloaded"}}),
               sse({"choices": None})]
        evs += [sse({"choices": [{"delta": {"content": long}}]}) for _ in range(45)]
        evs.append(sse({"choices": [{"finish_reason": "stop"}]}))
        return evs  # no [DONE]: the stream ends when the server closes it

    server.state.update(mode="custom", events=events)
    r = b.stream_chat(server.url, "", {"messages": []}, 5.0, 0.0)
    assert r["chunk_kinds"] == {"reasoning": 2, "tool_call": 1, "content": 45}
    assert r["reasoning_chars"] == 5 and r["content_chars"] == 450
    assert r["error"].startswith("SSE error: ") and "overloaded" in r["error"]
    assert r["finish_reason"] == "stop" and r["usage"] is None
    # 40 pieces at most, then 200 characters at most
    assert r["text_head"] == ("abc" + "de" + "" + long * 37)[:200]
    assert len(r["text_head"]) == 200


def test_stream_chat_http_error_refused_and_timeout(server):
    server.state["mode"] = "http500"
    r = b.stream_chat(server.url, "", {}, 5.0, 0.0)
    assert r["error"] == "HTTP 500: boom" and r["chunk_t"] == [] and "t_end" in r
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    r = b.stream_chat("http://127.0.0.1:%d" % port, "", {}, 5.0, 0.0)
    assert r["error"].startswith("ConnectionRefusedError")
    server.state["mode"] = "stall"
    r = b.stream_chat(server.url, "", {}, 0.3, 0.0)
    assert r["error"].split(":")[0] in ("TimeoutError", "timeout")
    assert r["t_end"] - r["t_send"] < 3


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_finalize_with_usage():
    r = row([1.0, 1.5, 2.0, 3.0], t_send=0.5,
            usage={"completion_tokens": 9, "prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 20}})
    assert r["token_source"] == "usage" and r["tokens"] == 9 and r["stream_chunks"] == 4
    assert r["ttft_s"] == pytest.approx(0.5)
    assert r["t_first"] == 1.0 and r["t_last"] == 3.0
    assert r["decode_s"] == pytest.approx(2.0)
    assert r["decode_tokens"] == 8
    assert r["decode_tps"] == pytest.approx(4.0)          # (9 - 1) / (3.0 - 1.0)
    assert r["tpot_ms"] == pytest.approx(250.0)           # 2.0 s * 1000 / 8
    assert r["itl_ms"] == pytest.approx([500.0, 500.0, 1000.0])
    assert r["prefill_est_tps"] == pytest.approx(200.0)    # 100 / 0.5
    assert r["prefill_est_uncached_tps"] == pytest.approx(160.0)  # (100 - 20) / 0.5
    assert r["cached_tokens"] == 20 and r["prompt_tokens"] == 100


def test_finalize_fallback_and_degenerate_rows():
    r = row([0.2, 0.4, 0.6], t_send=0.0, usage={"prompt_tokens": 10})
    assert r["token_source"] == "stream_chunks_fallback" and r["tokens"] == 3
    assert r["decode_tps"] == pytest.approx(2 / 0.4)
    assert r["cached_tokens"] is None
    assert r["prefill_est_uncached_tps"] == pytest.approx(10 / 0.2)
    one = row([0.3])
    assert one["decode_s"] is None and one["decode_tps"] is None and one["tpot_ms"] is None
    assert one["itl_ms"] == [] and one["ttft_s"] == pytest.approx(0.3) and one["prefill_est_tps"] is None
    none = row([], usage=None)
    assert none["ttft_s"] is None and none["t_first"] is None and none["t_last"] is None
    assert none["tokens"] == 0 and none["decode_tokens"] == 0
    zero_tok = row([0.1, 0.2], usage={"completion_tokens": 1})
    assert zero_tok["decode_tokens"] == 0 and zero_tok["decode_tps"] == 0 and zero_tok["tpot_ms"] is None
    all_cached = row([0.1], usage={"prompt_tokens": 8, "prompt_tokens_details": {"cached_tokens": 8}})
    assert all_cached["prefill_est_uncached_tps"] is None


def test_pct_nearest_rank_and_dist():
    v = list(range(1, 21))
    assert b.pct(v, 50) == 10 and b.pct(v, 95) == 19 and b.pct(v, 100) == 20 and b.pct(v, 0) == 1
    assert b.pct([None, 3, None, 1, 2], 50) == 2
    assert b.pct([], 50) is None and b.pct([None], 50) is None
    assert b.pct([5], 95) == 5
    assert b.dist([2, None, 4]) == {"n": 2, "p50": 2, "p95": 4, "min": 2, "max": 4, "mean": 3}
    assert b.dist([None]) == {"n": 0, "p50": None, "p95": None, "min": None, "max": None, "mean": None}


def test_summarize_aggregate_rates():
    u = lambda ct, pt, ca: {"completion_tokens": ct, "prompt_tokens": pt,  # noqa: E731
                            "prompt_tokens_details": {"cached_tokens": ca}}
    rows = [
        row([1.0, 2.0, 3.0], t_send=0.0, t_end=3.5, usage=u(11, 100, 0), prompt_chars=360),
        row([2.0, 4.0], t_send=0.5, t_end=4.0, usage=u(5, 200, 50), prompt_chars=800),
        row([], t_send=0.2, t_end=0.3, error="HTTP 500: boom", finish=None),
        row([], t_send=0.1, t_end=0.2, finish=None),  # no error text, but no chunk: not ok
    ]
    s = b.summarize(rows)
    assert (s["requests"], s["ok"], s["errors"]) == (4, 2, 2)
    assert s["error_samples"] == ["HTTP 500: boom"]
    assert s["token_source"] == ["stream_chunks_fallback", "usage"]
    assert s["completion_tokens_usage_total"] == 16 and s["stream_chunks_total"] == 5
    assert s["cached_tokens_total"] == 50
    assert s["finish_reasons"] == {"stop": 2, "error": 1, "none": 1}
    assert s["wall_s"] == pytest.approx(4.0)                     # 4.0 - 0.0
    assert s["output_tokens_total"] == 16
    assert s["agg_output_tps_incl_ttft"] == pytest.approx(16 / 4.0)
    assert s["decode_window_s"] == pytest.approx(3.0)            # 4.0 - 1.0
    assert s["agg_decode_tps_excl_ttft"] == pytest.approx((10 + 4) / 3.0)
    assert s["ttft_ms"]["p50"] == pytest.approx(1000.0) and s["ttft_ms"]["max"] == pytest.approx(1500.0)
    assert s["per_stream_decode_tps"]["p50"] == pytest.approx(2.0)  # values 10 / 2.0 and 4 / 2.0
    assert s["per_stream_decode_tps"]["max"] == pytest.approx(5.0)
    assert s["agg_prefill_est_tps"] == pytest.approx(300 / 1.5)
    assert s["chars_per_prompt_token"] == pytest.approx((3.6 + 4.0) / 2)
    assert s["itl_chunk_ms"]["n"] == 3
    assert s["prompt_tokens"]["p95"] == 200


def test_summarize_without_usage_and_edge_cases():
    rows = [row([1.0, 1.0], usage=None), row([1.0], usage=None)]
    s = b.summarize(rows)
    assert s["completion_tokens_usage_total"] is None and s["cached_tokens_total"] is None
    assert s["token_source"] == ["stream_chunks_fallback"]
    assert s["decode_window_s"] is None and s["agg_decode_tps_excl_ttft"] is None  # no row with decode time
    assert s["agg_prefill_est_tps"] is None and "chars_per_prompt_token" not in s
    same = [row([1.0, 2.0], usage={"completion_tokens": 3}), row([1.0, 2.0], usage={"completion_tokens": 3})]
    same[0]["t_first"] = same[1]["t_first"] = same[0]["t_last"] = same[1]["t_last"] = 1.0
    assert b.summarize(same)["agg_decode_tps_excl_ttft"] is None  # zero window
    flat = [row([0.0, 0.0], t_send=0.0, t_end=0.0)]
    assert b.summarize(flat)["agg_output_tps_incl_ttft"] is None  # zero wall time
    empty = b.summarize([])
    assert empty["requests"] == 0 and "wall_s" not in empty and empty["ttft_ms"]["n"] == 0


# ---------------------------------------------------------------------------
# GPU sample, requests, tables, targets
# ---------------------------------------------------------------------------

def test_gpu_sample(monkeypatch):
    assert b.gpu_sample("off", ["http://127.0.0.1:1"]) is None
    assert b.gpu_sample("auto", ["http://127.0.0.1:1", "http://remote.invalid:1"]) is None
    monkeypatch.setattr(b.shutil, "which", lambda name: None)
    assert b.gpu_sample("on", ["http://remote.invalid:1"]) == {"error": "nvidia-smi not found"}
    monkeypatch.setattr(b.shutil, "which", lambda name: "/x/nvidia-smi")
    seen = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "0, GPU X, 100, 200, 5, 30.5\nbad line\n", "")

    monkeypatch.setattr(b.subprocess, "run", fake_run)
    g = b.gpu_sample("auto", ["http://localhost:1"])
    assert seen[0][0] == "/x/nvidia-smi"
    assert g["rc"] == 0 and g["gpus"] == [{"index": "0", "name": "GPU X", "memory_used_mib": "100",
                                           "memory_total_mib": "200", "util_pct": "5", "power_w": "30.5"}]
    assert len(g["t_utc"]) == 20 and g["t_utc"].endswith("Z")

    def boom(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 20)

    monkeypatch.setattr(b.subprocess, "run", boom)
    assert b.gpu_sample("on", ["http://h:1"])["error"].startswith("TimeoutExpired")


def test_cell_requests_unique_headers_and_fields():
    a = args_ns(rounds=2, ignore_eos=True, extra_body={"top_k": 1, "seed": 99})
    reqs = b.cell_requests(a, DATA, "mdl", "chat", 3, 64, "bench T A rep0 chat c3 m64")
    assert len(reqs) == 3 and all(len(r) == 2 for r in reqs)
    heads = set()
    for si, bodies in enumerate(reqs):
        for ri, (body, meta) in enumerate(bodies):
            first = body["messages"][0]["content"].split("\n")[0]
            assert first == "[bench T A rep0 chat c3 m64 s%d r%d]" % (si, ri)
            heads.add(first)
            assert meta["prompt_n"] == si + ri * 3
            assert body["messages"][1] == b.build_prompt(DATA, "chat", si + ri * 3, 3.6)[1]
            text = "\n".join(m["content"] for m in body["messages"])
            assert meta["prompt_chars"] == len(text) and len(meta["prompt_sha256"]) == 16
            assert body["stream"] is True and body["max_tokens"] == 64 and body["model"] == "mdl"
            assert body["stream_options"] == {"include_usage": True} and body["ignore_eos"] is True
            assert body["top_k"] == 1 and body["seed"] == 99 and body["temperature"] == 0.0
    assert len(heads) == 6
    plain = b.cell_requests(args_ns(no_stream_usage=True), DATA, "m", "chat", 1, 8, "h")[0][0][0]
    assert "stream_options" not in plain and "ignore_eos" not in plain and plain["seed"] == 7
    # --client-sampling: no temperature and no seed field (the server default applies); the rest stays.
    cs = b.cell_requests(args_ns(client_sampling=True, ignore_eos=True), DATA, "m", "chat", 2, 8, "h")
    for bodies in cs:
        body = bodies[0][0]
        assert "temperature" not in body and "seed" not in body
        assert body["ignore_eos"] is True and body["max_tokens"] == 8 and body["stream"] is True
    assert b.main(["--client-sampling", "--list-workloads", "--workloads", "chat"]) == 0


def test_slim_fmt_table_line():
    r = row([1.0, 2.0], usage={"completion_tokens": 3})
    r.update(stream=0, round=0, extra="dropped")
    s = b.slim([r])[0]
    assert "extra" not in s and "chunk_t" not in s and "itl_ms" not in s and s["tokens"] == 3
    assert b.fmt(None) == "-" and b.fmt(1.26) == "1.3" and b.fmt(2, 0) == "2"
    summ = b.summarize([r])
    line = b.table_line("averylonglabel", 2, "chat", 4, 128, "cold", summ)
    assert line.startswith("averylongl 2    chat         4  128 cold     0 ")
    assert line.endswith(" usage   off") and len(b.TABLE_HEAD.split()) == len(line.split())
    for status, mark in (("shared", "SHARED"), ("exclusive", "excl"), ("unverified", "unverif")):
        assert b.table_line("x", 0, "chat", 1, 8, "warm", summ, status).endswith(" " + mark)


def test_parse_targets_and_int_list():
    assert b.parse_targets("vllm=http://h:1, sg=http://h:2") == [("vllm", "http://h:1"), ("sg", "http://h:2")]
    assert b.parse_targets("http://h:1/?a=b,http://h:2") == [("A", "http://h:1/?a=b"), ("B", "http://h:2")]
    with pytest.raises(SystemExit, match="unique"):
        b.parse_targets("X=http://h:1,X=http://h:2")
    with pytest.raises(SystemExit, match="bad URL"):
        b.parse_targets("X=ftp://h")
    assert b.int_list("1, 4,,8") == [1, 4, 8]


def test_ab_table_uses_protocol_metric_and_leaves_out_bad_runs():
    def rec(lab, v, w="chat", c=1, m=8, errors=0, card="exclusive", warm=True):
        r = {"label": lab, "workload": w, "concurrency": c, "max_tokens": m, "card": {"status": card},
             "cold": {"summary": {"agg_output_tps_incl_ttft": 999.0, "agg_decode_tps_excl_ttft": 999.0}},
             "warm": {"summary": {"agg_decode_tps_excl_ttft": v, "errors": errors}} if warm else None}
        return r

    recs = [rec("A", 10.0), rec("B", 20.0), rec("B", 22.0), rec("A", 12.0), rec("A", None),
            rec("A", 5.0, c=4), rec("B", 6.0, c=4), rec("B", 4.0, c=4), rec("B", 7.0, w="code"),
            rec("A", 50.0, errors=1), rec("A", 60.0, card="shared"), rec("A", 1.0, warm=False),
            rec("A", 3.0, w="agent16k", card="shared")]
    recs[1].pop("card")  # older JSON without the card field: counted as not shared
    out = b.ab_table(recs, ["A", "B"])
    assert out[:2] == ["", "A/B (protocol D: warm agg_decode_tps_excl_ttft, median [min..max] of the repeats; "
                           "claim verdict: tools/protocol/verdict.py):"]
    assert out[2] == "agent16k  c1   m8      left_out=1"
    assert out[3] == ("chat      c1   m8    A 11.0 [10.0..12.0] n=2 | B 21.0 [20.0..22.0] n=2  higher=B "
                      "above_all_ranges=True  left_out=4")
    assert out[4] == "chat      c4   m8    A 5.0 [5.0..5.0] n=1 | B 5.0 [4.0..6.0] n=2  higher=A above_all_ranges=False"
    assert out[5] == "code      c1   m8    B 7.0 [7.0..7.0] n=1"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def test_main_argument_errors(capsys):
    for argv, msg in ((["--extra-body", "[1]"], "JSON object"), (["--extra-body", "{x"], "JSON object"),
                      (["--rounds", "0"], "--rounds"), (["--workloads", "chat,nope"], "unknown workloads"),
                      (["--ab", "--targets", "A=http://h:1"], "two targets"),
                      (["--targets", "A=http://h:1", "--order", "A,C", "--model", "m"], "unknown labels")):
        with pytest.raises(SystemExit) as e:
            b.main(argv)
        assert e.value.code == 2
        assert msg in capsys.readouterr().err


def test_main_list_workloads():
    rc, out, _ = run_main(["--list-workloads", "--workloads", "chat,code"])
    assert rc == 0
    lines = out.strip().splitlines()
    assert len(lines) == 2 and lines[0].startswith("chat      target    500 tok")
    assert lines[1].startswith("code      target   4000 tok") and "3.6 chars/token assumed" in lines[1]


def test_main_ab_order_files_and_fields(servers, tmp_path):
    a, bb = servers("A", "B")
    out_dir = tmp_path / "res"
    argv = ["--targets", "A=%s,B=%s" % (a.url, bb.url), "--ab", "--workloads", "chat", "--concurrency", "1,2",
            "--max-tokens", "8", "--out-dir", str(out_dir), "--run-tag", "T1", "--nvidia-smi", "off",
            "--note", "variant x", "--api-key", "sekret", "--extra-body", "{\"top_p\": 0.5}",
            "--card-procs", "%s -c \"print('111, 10 MiB')\"" % sys.executable, "--server-pids", "111"]
    rc, out, err = run_main(argv)
    assert rc == 0, err
    log = a.state["log"]
    warm = [r for r in log if r["body"]["max_tokens"] == 8 and r["body"]["messages"][0]["content"] == "Reply OK."]
    assert [r["server"] for r in warm] == ["A", "B"]
    bench = [r for r in log if r not in warm]
    assert all(r["auth"] == "Bearer sekret" for r in log)
    assert all(r["body"]["model"] == "fake-model-" + r["server"] for r in log)  # model read from /v1/models
    # Per cell the targets run in the A/B order A,B,B,A,A,B; c=2 sends two requests per run.
    assert [r["server"] for r in bench] == list("ABBAAB") + [x for x in "ABBAAB" for _ in range(2)]
    heads = [r["body"]["messages"][0]["content"].split("\n")[0] for r in bench]
    assert len(set(heads)) == len(heads)  # every request has a unique header: no prefix cache hit
    assert heads[0] == "[bench T1 A rep0 chat c1 m8 s0 r0]"
    names = sorted(p.name for p in out_dir.iterdir())
    assert names == sorted(["summary.txt"] + ["%s_rep%d_chat_c%d_m8.json" % (lab, i, c)
                                              for c in (1, 2) for i, lab in enumerate("ABBAAB")])
    rec = json.loads((out_dir / "B_rep2_chat_c2_m8.json").read_text())
    assert rec["complete"] is True and rec["tool"] == b.TOOL_VERSION and rec["warm"] is None
    assert (rec["label"], rec["rep"], rec["workload"], rec["concurrency"], rec["max_tokens"]) == ("B", 2, "chat", 2, 8)
    assert rec["url"] == bb.url and rec["model"] == "fake-model-B" and rec["note"] == "variant x"
    assert rec["run_tag"] == "T1" and rec["rounds"] == 1 and rec["workload_target_prompt_tokens"] == 500
    assert rec["request_fields"] == {"model": "fake-model-B", "stream": True, "max_tokens": 8, "temperature": 0.0,
                                     "seed": 1234, "stream_options": {"include_usage": True}, "top_p": 0.5}
    assert rec["gpu_before"] is None and rec["gpu_after"] is None
    assert rec["card"]["status"] == "exclusive" and rec["card"]["before"]["procs"] == [{"pid": 111, "used": "10 MiB"}]
    assert rec["card"]["server_pids"] == [111]
    assert rec["metric_notes"] == b.METRIC_NOTES
    for k in ("started_utc", "finished_utc", "client"):
        assert rec[k]
    cs = rec["cold"]["summary"]
    assert cs["requests"] == 2 and cs["ok"] == 2 and cs["errors"] == 0 and cs["token_source"] == ["usage"]
    assert cs["completion_tokens"]["p50"] == 4 and cs["prompt_tokens"]["p50"] == 40 and cs["cached_tokens_total"] == 16
    rows = rec["cold"]["rows"]
    assert sorted((r["stream"], r["round"]) for r in rows) == [(0, 0), (1, 0)]
    assert all(r["tokens"] == 4 and r["stream_chunks"] == 4 and r["finish_reason"] == "length" for r in rows)
    summary = (out_dir / "summary.txt").read_text().splitlines()
    assert summary[0] == b.TABLE_HEAD and len([s for s in summary if " cold " in s]) == 12
    assert any(s.startswith("A/B (protocol D") for s in summary)
    assert any(s.startswith("chat      c2   m8 ") and "left_out=6" in s for s in summary)  # no warm pass
    assert "results: %s" % out_dir in out


def test_main_warm_rounds_fallback_and_skip_done(server, tmp_path):
    server.state["usage"] = False
    out_dir = tmp_path / "r"
    argv = ["--targets", server.url, "--model", "given", "--workloads", "chat", "--concurrency", "1",
            "--max-tokens", "16", "--rounds", "2", "--warm", "--no-warmup", "--no-stream-usage",
            "--out-dir", str(out_dir), "--run-tag", "R", "--nvidia-smi", "off", "--ignore-eos"]
    rc, out, _ = run_main(argv)
    assert rc == 0
    log = server.requests()
    assert len(log) == 4 and all(r["body"]["model"] == "given" and r["body"]["ignore_eos"] for r in log)
    assert all("stream_options" not in r["body"] for r in log)
    # the warm pass sends the same requests again
    assert [r["body"]["messages"] for r in log[:2]] == [r["body"]["messages"] for r in log[2:]]
    rec = json.loads((out_dir / "A_rep0_chat_c1_m16.json").read_text())
    for phase in ("cold", "warm"):
        s = rec[phase]["summary"]
        assert s["token_source"] == ["stream_chunks_fallback"] and s["completion_tokens_usage_total"] is None
        assert s["requests"] == 2 and [r["round"] for r in rec[phase]["rows"]] == [0, 1]
    assert " warm " in out and "A/B" not in out  # one label: no A/B table
    # Resume: a complete JSON is skipped, an incomplete or broken one runs again.
    other = out_dir / "A_rep0_chat_c1_m32.json"
    other.write_text(json.dumps({"complete": False}))
    broken = out_dir / "A_rep0_chat_c1_m64.json"
    broken.write_text("{")
    argv2 = [x if x != "16" else "16,32,64" for x in argv] + ["--skip-done"]
    argv2.remove("--warm")
    rc, out, _ = run_main(argv2)
    assert rc == 0
    assert "skip (done) A_rep0_chat_c1_m16.json" in out
    assert "skip (done) A_rep0_chat_c1_m32.json" not in out
    assert len(server.requests()) == 4 + 2 + 2
    assert json.loads(other.read_text())["complete"] is True and json.loads(broken.read_text())["complete"] is True
    summary = (out_dir / "summary.txt").read_text().splitlines()
    assert summary.count(b.TABLE_HEAD) == 1  # the file is appended, the head is written once


def test_main_errors_give_exit_code_1(servers, tmp_path, monkeypatch):
    a, bb = servers("A", "B")
    a.state["mode"] = "http500"
    monkeypatch.chdir(tmp_path)
    rc, out, err = run_main(["--targets", "%s,%s" % (a.url, bb.url), "--order", "B,A", "--model", "m",
                             "--workloads", "chat", "--concurrency", "2", "--max-tokens", "4",
                             "--run-tag", "E", "--nvidia-smi", "off"])
    assert rc == 1
    assert "warmup A: HTTP 500: boom" in err and "warmup B" not in err
    out_dir = tmp_path / "bench_http_E"  # default output directory
    rec = json.loads((out_dir / "A_rep1_chat_c2_m4.json").read_text())
    s = rec["cold"]["summary"]
    assert (s["requests"], s["ok"], s["errors"]) == (2, 0, 2)
    assert s["error_samples"] == ["HTTP 500: boom"] * 2 and s["finish_reasons"] == {"error": 2}
    assert s["agg_output_tps_incl_ttft"] == 0
    assert [r["server"] for r in a.state["log"][2:]] == ["B", "B", "A", "A"]
    assert "A/B" in out  # two labels in the order: the A/B table is printed


def test_main_default_run_tag_and_gpu_sample(server, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(b, "gpu_sample", lambda mode, urls: calls.append((mode, urls)) or {"m": mode})
    rc, _, _ = run_main(["--targets", server.url, "--model", "m", "--workloads", "chat", "--concurrency", "1",
                         "--max-tokens", "4", "--no-warmup", "--out-dir", str(tmp_path)])
    assert rc == 0
    rec = json.loads(next(tmp_path.glob("A_rep0_*.json")).read_text())
    assert len(rec["run_tag"]) == 16 and rec["run_tag"].endswith("Z")
    assert rec["gpu_before"] == {"m": "auto"} and calls == [("auto", [server.url])] * 2


def test_script_entry_point(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["bench_http.py", "--list-workloads", "--workloads", "chat"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(os.path.join(str(BASELINES), "bench_http.py"), run_name="__main__")
    assert e.value.code == 0
    assert capsys.readouterr().out.startswith("chat ")


# ---------------------------------------------------------------------------
# Review items of 2026-12-09: finish signal, decode windows, prompt tokens, card exclusivity, repeats
# ---------------------------------------------------------------------------

def test_stream_without_finish_reason_is_an_error(server):
    def events(body, st):
        return [sse({"choices": [{"delta": {"content": "a"}}]}), sse({"choices": [{"delta": {"content": "b"}}]}),
                sse("[DONE]")]

    server.state.update(mode="custom", events=events)
    r = b.stream_chat(server.url, "", {"messages": []}, 5.0, 0.0)
    assert r["error"] == "stream ended without finish_reason" and r["t_finish"] is None
    s = b.summarize([b.finalize(dict(r, prompt_chars=1))])
    assert s["ok"] == 0 and s["errors"] == 1


def test_t_finish_is_the_first_finish_chunk(server):
    def events(body, st):
        return [sse({"choices": [{"delta": {"content": "a"}}]}),
                sse({"choices": [{"delta": {}, "finish_reason": "length"}]}),
                sse({"choices": [{"delta": {}, "finish_reason": "stop"}]})]

    server.state.update(mode="custom", events=events)
    r = b.stream_chat(server.url, "", {"messages": []}, 5.0, 0.0)
    assert r["error"] is None and r["finish_reason"] == "stop"
    assert r["chunk_t"][0] <= r["t_finish"] <= r["t_end"]


def test_finalize_decode_to_finish():
    r = row([1.0, 2.0, 3.0], usage={"completion_tokens": 9})
    r2 = b.finalize(dict(r, t_finish=5.0))
    assert r2["t_stop"] == 5.0 and r2["decode_to_finish_s"] == pytest.approx(4.0)
    assert r2["decode_tps_to_finish"] == pytest.approx(8 / 4.0)
    assert r["t_stop"] == pytest.approx(3.01)  # no finish time: the response end
    assert b.finalize(dict(r, t_finish=1.0))["decode_tps_to_finish"] is None  # zero span
    assert row([1.0])["decode_tps_to_finish"] is None  # one chunk


def test_all_streams_window():
    def mk(ct, tokens, stream, t_finish=None, error=None):
        r = row(ct, usage={"completion_tokens": tokens, "prompt_tokens": 10}, error=error)
        r["stream"] = stream
        if t_finish is not None:
            r = b.finalize(dict(r, t_finish=t_finish))
        return r

    # stream 0 decodes 0..9, stream 1 starts at 4 (its prefill was later); window 4..9.01
    a = mk([float(t) for t in range(10)], 10, 0)
    c = mk([4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], 7, 1)
    w = b.all_streams_window([a, c])
    assert (w["t0"], w["t1"]) == (4.0, pytest.approx(9.01)) and w["exact"] is True
    # stream 0: chunks 5..9 (5); stream 1: chunks 5..9 (5)
    assert w["tokens"] == pytest.approx(10.0) and w["tps"] == pytest.approx(10.0 / 5.01)
    s = b.summarize([a, c])
    assert s["agg_decode_tps_all_streams"] == w["tps"] and s["all_decode_window"] == w
    assert s["prompt_tokens_total"] == 20
    assert s["per_stream_decode_tps_to_finish"]["n"] == 2
    # two tokens per chunk after the first chunk: not exact
    sp = mk([0.0, 1.0, 2.0], 5, 0)
    w2 = b.all_streams_window([sp])
    assert w2["exact"] is False and w2["tokens"] == pytest.approx(4.0)
    # the window ends at the earliest finish chunk
    early = mk([0.0, 1.0, 2.0, 3.0], 4, 0, t_finish=1.5)
    assert b.all_streams_window([early])["t1"] == 1.5
    # no common window
    late = mk([20.0, 21.0], 2, 1)
    w3 = b.all_streams_window([a, late])
    assert w3["tps"] is None and w3["reason"].startswith("no common window") and w3["s"] < 0
    # failed request, too few chunks, more than one request per stream, nothing
    assert b.all_streams_window([a, mk([1.0, 2.0], 2, 1, error="x")])["reason"].startswith("a request failed")
    assert b.all_streams_window([a, mk([1.0], 1, 1)])["reason"].startswith("a request failed")
    assert b.all_streams_window([a, mk([1.0, 2.0], 2, 0)])["reason"].startswith("more than one request")
    assert b.all_streams_window([])["reason"] == "no request"
    assert b.summarize([])["agg_decode_tps_all_streams"] is None
    # rows without a stream number (unit helpers) are taken as separate streams
    assert b.all_streams_window([row([0.0, 1.0], usage={"completion_tokens": 2})])["tps"] is not None


def test_card_procs_cmd_and_card_procs(monkeypatch):
    assert b.card_procs_cmd("off", ["http://127.0.0.1:1"]) is None
    assert b.card_procs_cmd("auto", ["http://127.0.0.1:1"]) == b.CARD_PROCS_CMD
    assert b.card_procs_cmd("auto", ["http://remote.invalid:1"]) is None
    assert b.card_procs_cmd("my cmd", ["http://remote.invalid:1"]) == "my cmd"
    ok = b.card_procs("%s -c \"print('12, 100 MiB'); print('No running processes found'); print(''); "
                      "print('13')\"" % sys.executable)
    assert ok["error"] is None and ok["procs"] == [{"pid": 12, "used": "100 MiB"}, {"pid": 13, "used": None}]
    assert ok["unparsed"] == ["No running processes found"]
    bad = b.card_procs("%s -c \"import sys; sys.stderr.write('no driver'); sys.exit(3)\"" % sys.executable)
    assert bad["error"] == "rc 3: no driver"
    assert b.card_procs("/nonexistent/nvidia-smi-x")["error"].startswith("FileNotFoundError")
    assert b.card_procs("unbalanced 'quote")["error"].startswith("ValueError")


def test_pid_tree(tmp_path):
    proc = tmp_path / "proc"
    for pid, ppid, comm in ((10, 1, "srv"), (11, 10, "engine core (x)"), (12, 11, "w"), (20, 1, "other")):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "stat").write_text("%d (%s) S %d 0 0" % (pid, comm, ppid))
    (proc / "self").mkdir()
    (proc / "30").mkdir()  # no stat file: skipped
    (proc / "31").mkdir()
    (proc / "31" / "stat").write_text("garbage")
    assert b.pid_tree([10], str(proc)) == {10, 11, 12}
    assert b.pid_tree([20], str(proc)) == {20}
    assert b.pid_tree([5], str(tmp_path / "none")) == {5}


def test_card_status(tmp_path):
    def lst(*pids, error=None):
        return {"procs": [{"pid": p, "used": "1"} for p in pids], "error": error}

    nop = str(tmp_path / "none")
    assert b.card_status(None, None, None, [])["status"] == "off"
    r = b.card_status("c", lst(error="rc 1: x"), lst(), [1], nop)
    assert r["status"] == "unverified" and "rc 1: x" in r["reason"]
    assert b.card_status("c", lst(), lst(), [1], nop)["status"] == "unverified"
    r = b.card_status("c", lst(1), lst(2), [], nop)
    assert r["status"] == "shared" and "no --server-pids" in r["reason"]
    assert b.card_status("c", lst(1), lst(1), [], nop)["status"] == "unverified"
    r = b.card_status("c", lst(1, 7), lst(1), [1], nop)
    assert r["status"] == "shared" and r["foreign_pids"] == [7] and r["server_tree"] == [1]
    r = b.card_status("c", lst(1), lst(1), [1], nop)
    assert r["status"] == "exclusive" and r["foreign_pids"] == [] and r["reason"] == ""


def test_main_rep_offset_neutral_header_and_shared_mark(servers, tmp_path):
    a, bb = servers("A", "B")
    out_dir = tmp_path / "res"
    procs = "%s -c \"print('111, 10 MiB'); print('222, 5 MiB')\"" % sys.executable
    argv = ["--targets", "A=%s,B=%s" % (a.url, bb.url), "--order", "A,B", "--workloads", "chat",
            "--concurrency", "1", "--max-tokens", "8", "--out-dir", str(out_dir), "--run-tag", "T2",
            "--nvidia-smi", "off", "--no-warmup", "--rep-offset", "4", "--neutral-header", "--warm",
            "--card-procs", procs, "--server-pids", "111"]
    rc, out, err = run_main(argv)
    assert rc == 0, err
    assert sorted(p.name for p in out_dir.glob("*.json")) == ["A_rep4_chat_c1_m8.json", "B_rep5_chat_c1_m8.json"]
    heads = [r["body"]["messages"][0]["content"].split("\n")[0] for r in a.state["log"]]
    # one shared log: A cold, A warm, then B cold, B warm; no label in the header
    assert heads == ["[bench T2 rep4 chat c1 m8 s0 r0]"] * 2 + ["[bench T2 rep5 chat c1 m8 s0 r0]"] * 2
    rec = json.loads((out_dir / "A_rep4_chat_c1_m8.json").read_text())
    assert rec["rep"] == 4 and rec["card"]["status"] == "shared" and rec["card"]["foreign_pids"] == [222]
    assert rec["cold"]["summary"]["prompt_tokens_total"] == 40
    assert rec["warm"]["summary"]["all_decode_window"]["exact"] is True
    summary = (out_dir / "summary.txt").read_text()
    assert summary.count("SHARED") == 4 and "left_out=2" in summary


def test_main_new_argument_errors(capsys):
    for argv, msg in ((["--rep-offset", "-1"], "--rep-offset"), (["--server-pids", "1,x"], "--server-pids")):
        with pytest.raises(SystemExit) as e:
            b.main(argv)
        assert e.value.code == 2 and msg in capsys.readouterr().err
