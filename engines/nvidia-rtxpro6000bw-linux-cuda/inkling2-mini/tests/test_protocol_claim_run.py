"""Tests of tools/protocol/claim_run.py.

Requirement (docs/PROTOCOL.md section 3 and the review of 2026-12-09, finding B4): interleaved A B B A A B runs
of two or more engines with one engine on the card at a time (restart per slot), a repeat index in every file
name (no overwrite), resumable, and a verdict on the protocol metric at the end.

The servers are the in-process fakes of conftest.py; the start and stop commands are small Python commands
that write to a log file, so that the order of starts and stops can be checked.
"""
import contextlib
import io
import json
import pathlib
import sys

import pytest

sys.dont_write_bytecode = True
PROTOCOL = pathlib.Path(__file__).resolve().parent.parent / "tools" / "protocol"
if str(PROTOCOL) not in sys.path:
    sys.path.insert(0, str(PROTOCOL))
import claim_run as cr  # noqa: E402
from test_bench_http import _data_dir  # noqa: E402  (baselines/data for the bench subprocess)

_data_dir()


def logcmd(path, text, rc=0):
    return [sys.executable, "-c", "import sys; open(sys.argv[1], 'a').write(sys.argv[2] + '\\n'); sys.exit(%d)" % rc,
            str(path), text]


def config(tmp_path, a, b, **kw):
    ev = tmp_path / "events.txt"
    cfg = {"out_dir": str(tmp_path / "claim"), "run_tag": "C1", "repeats": 3, "workloads": ["chat"],
           "concurrency": [1, 2], "max_tokens": 8, "bench_args": ["--warm", "--no-warmup", "--nvidia-smi", "off"],
           "card_procs": "off", "own": "A", "health_poll_s": 0.05, "health_timeout_s": 2,
           "targets": [{"label": "A", "url": a.url, "start": logcmd(ev, "start A"), "stop": logcmd(ev, "stop A"),
                        "pid_file": str(tmp_path / "a.pid")},
                       {"label": "B", "url": b.url, "start": logcmd(ev, "start B"), "stop": logcmd(ev, "stop B")}]}
    cfg.update(kw)
    p = tmp_path / "claim.json"
    p.write_text(json.dumps(cfg))
    return p, ev


def test_schedule_rotation():
    assert cr.schedule(["A", "B"], 3) == [("A", 0), ("B", 0), ("B", 1), ("A", 1), ("A", 2), ("B", 2)]
    assert cr.schedule(["A", "B", "C"], 2) == [("A", 0), ("B", 0), ("C", 0), ("C", 1), ("B", 1), ("A", 1)]


def test_load_config_checks(tmp_path):
    def cfg_file(d):
        p = tmp_path / "c.json"
        p.write_text(json.dumps(d))
        return str(p)

    t = {"label": "A", "url": "http://127.0.0.1:1", "start": "x", "stop": "y"}
    for d, msg in (({"targets": [t]}, "two or more"), ({"targets": [t, dict(t)]}, "unique"),
                   ({"targets": [t, dict(t, label="B", stop="")]}, "has no stop"),
                   ({"targets": [t, dict(t, label="B")]}, "out_dir"),
                   ({"targets": [t, dict(t, label="B")], "out_dir": "o", "run_tag": "r", "repeats": 0}, "repeats")):
        with pytest.raises(SystemExit, match=msg):
            cr.load_config(cfg_file(d))
    with pytest.raises(SystemExit, match="bad URL"):
        cr.load_config(cfg_file({"targets": [t, dict(t, label="B", url="ftp://x")]}))
    c = cr.load_config(cfg_file({"targets": [t, dict(t, label="B")], "out_dir": "o", "run_tag": "r"}))
    assert c["repeats"] == 3 and c["targets"][0]["health"] == "/v1/models" and c["max_tokens"] == 256


def test_claim_run_order_files_resume_and_verdict(servers, tmp_path):
    a, b = servers("A", "B")
    (tmp_path / "a.pid").write_text("4242\n")
    path, ev = config(tmp_path, a, b)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = cr.main(["--config", str(path)])
    assert rc == 0, (tmp_path / "claim" / "bench.log").read_text()
    assert ev.read_text().split("\n")[:-1] == ["start A", "stop A", "start B", "stop B", "start B", "stop B",
                                               "start A", "stop A", "start A", "stop A", "start B", "stop B"]
    d = tmp_path / "claim"
    names = sorted(p.name for p in d.glob("*_rep*_chat_*.json"))
    assert names == sorted("%s_rep%d_chat_c%d_m8.json" % (l, k, c) for l in "AB" for k in range(3) for c in (1, 2))
    r = json.loads((d / "A_rep2_chat_c2_m8.json").read_text())
    assert r["rep"] == 2 and r["card"]["status"] == "off" and r["card"]["server_pids"] == [4242]
    assert r["note"] == "claim run C1; A repeat 2" and r["warm"] is not None
    heads = {x["body"]["messages"][0]["content"].split("\n")[0] for x in a.state["log"]}
    assert "[bench C1 rep2 chat c2 m8 s1 r0]" in heads  # neutral header: no label
    # The same prompts in repeat k for both engines.
    assert {x["body"]["messages"][0]["content"] for x in a.state["log"]} == \
           {x["body"]["messages"][0]["content"] for x in b.state["log"]}
    verdict = (d / "verdict.txt").read_text()
    assert verdict.startswith("verdict: metric d_warm (warm)") and "metric d_all_cold" in verdict
    assert "card not proven exclusive (off)" in verdict or "no provable difference" in verdict
    plan = json.loads((d / "claim_plan.json").read_text())
    assert plan["order"] == ["A/rep0", "B/rep0", "B/rep1", "A/rep1", "A/rep2", "B/rep2"]
    log = (d / "claim.log").read_text()
    assert "A rep0: server up, pids [4242]" in log and "B rep0: server up, pids unknown" in log
    # Resume: everything is complete, no server starts again.
    n = len(ev.read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        assert cr.main(["--config", str(path)]) == 0
    assert len(ev.read_text()) == n and "all 2 cells complete; skip" in (d / "claim.log").read_text()
    # Dry run: counts of complete cells.
    (d / "B_rep1_chat_c1_m8.json").write_text("{")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cr.main(["--config", str(path), "--dry-run"]) == 0
    assert "B rep1: 1 of 2 cells complete" in buf.getvalue() and "A rep0: 2 of 2 cells complete" in buf.getvalue()


def test_start_failure_cell_failure_and_stop_rc(servers, tmp_path):
    a, b = servers("A", "B")
    path, ev = config(tmp_path, a, b, repeats=1)
    cfg = json.loads(path.read_text())
    cfg["targets"][0]["start"] = logcmd(ev, "start A", rc=1)
    cfg["targets"][1]["stop"] = logcmd(ev, "stop B", rc=2)
    cfg["bench_args"] = ["--nvidia-smi", "off", "--no-warmup"]
    b.state["mode"] = "http500"
    path.write_text(json.dumps(cfg))
    with contextlib.redirect_stdout(io.StringIO()):
        rc = cr.main(["--config", str(path)])
    assert rc == 1
    log = (tmp_path / "claim" / "claim.log").read_text()
    assert "A rep0: START_FAILED (rc 1)" in log and "B rep0 chat c1: rc=1" in log and "B rep0: stop rc 2" in log
    assert ev.read_text().split("\n")[:-1] == ["start A", "stop A", "start B", "stop B"]


def test_health_timeout_counts_as_start_failure(servers, tmp_path):
    a, b = servers("A", "B")
    path, ev = config(tmp_path, a, b, repeats=1, health_timeout_s=0.1)
    cfg = json.loads(path.read_text())
    cfg["targets"][0]["health"] = "/nothing"
    path.write_text(json.dumps(cfg))
    runner = cr.Runner(cr.load_config(str(path)), log=lambda s: None)
    assert runner.slot(runner.cfg["targets"][0], 0) == 1
    assert "START_FAILED (rc 0)" in (tmp_path / "claim" / "claim.log").read_text()


def test_card_not_empty_stops_the_run(servers, tmp_path, monkeypatch):
    a, b = servers("A", "B")
    path, ev = config(tmp_path, a, b, card_procs="auto")
    monkeypatch.setattr(cr.bench_http, "card_procs", lambda cmd: {"procs": [{"pid": 9, "used": "1"}], "error": None})
    with contextlib.redirect_stdout(io.StringIO()):
        assert cr.main(["--config", str(path)]) == 3
    assert "CARD_NOT_EMPTY before start (pids [9])" in (tmp_path / "claim" / "claim.log").read_text()
    assert not ev.exists()
    monkeypatch.setattr(cr.bench_http, "card_procs", lambda cmd: {"procs": [], "error": "rc 9: x"})
    runner = cr.Runner(cr.load_config(str(path)), log=lambda s: None)
    assert runner.card_busy(a.url) == []
    assert "card check failed (rc 9: x)" in (tmp_path / "claim" / "claim.log").read_text()
    monkeypatch.setattr(cr.bench_http, "card_procs", lambda cmd: {"procs": [], "error": None})
    assert runner.card_busy(a.url) == []
    assert runner.card_busy("http://remote.invalid:1") == []  # remote: no check


def test_helpers(tmp_path):
    f = io.StringIO()
    assert cr.run_cmd([sys.executable, "-c", "import time; time.sleep(5)"], 0.2, None) == 124
    assert cr.run_cmd(["/nonexistent/x"], 5, f) == 127 and "cannot run" in f.getvalue()
    assert cr.as_argv("a 'b c'") == ["a", "b c"]
    assert cr.read_pids("") == [] and cr.read_pids(str(tmp_path / "none")) == []
    (tmp_path / "p").write_text("12 x 13")
    assert cr.read_pids(str(tmp_path / "p")) == [12, 13]
    assert cr.complete(str(tmp_path / "none")) is False
    assert cr.healthy("http://127.0.0.1:1", "/", 0, 0.01) is False
