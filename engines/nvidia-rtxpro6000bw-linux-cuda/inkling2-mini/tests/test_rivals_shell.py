"""Checks of the shell scripts of tools/rivals/: bash -n, the engine layout, ASCII text, and one end-to-end run of
run_rival.sh with a fake engine (the adapter over a fake Python engine) on loopback.

Requirements (task request): per engine setup.sh, serve.sh (detached start with setsid, log file, pid file,
wait-until-healthy loop with a hard limit, effective command line in the log), stop.sh (by pid file only);
run_rival.sh ENGINE VARIANT starts the engine, runs bench_http.py on the protocol cells, stops it, makes a result
archive, captures the state on failure (last 100 log lines, nvidia-smi) and has a hard timeout per cell.
On a machine without setsid or timeout (macOS) the test puts small Python stand-ins on PATH.
"""
import json
import os
import pathlib
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import time

import pytest

ENGINE = pathlib.Path(__file__).resolve().parent.parent
RIVALS = ENGINE / "tools" / "rivals"
ENGINES = ["llamacpp", "ollama", "tokenspeed", "transformers", "unsloth"]


def test_bash_syntax_of_all_scripts():
    scripts = sorted(RIVALS.rglob("*.sh"))
    assert len(scripts) == 3 + 4 * len(ENGINES)
    bad = {}
    for p in scripts:
        r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            bad[str(p)] = r.stderr
    assert bad == {}


def test_engine_layout_and_conf():
    assert sorted(p.name for p in RIVALS.iterdir() if p.is_dir() and p.name != "__pycache__") == ENGINES
    ports = set()
    for e in ENGINES:
        for f in ("conf.sh", "setup.sh", "serve.sh", "stop.sh"):
            assert (RIVALS / e / f).is_file(), (e, f)
        for f in ("setup.sh", "serve.sh", "stop.sh"):
            assert os.access(RIVALS / e / f, os.X_OK), (e, f)
        out = subprocess.run(["bash", "-c", '. "$1/lib.sh"; . "$1/$2/conf.sh"; '
                              'echo "$RV_NAME|$RV_PORT|$RV_HEALTH|$RV_VARIANTS"', "x", str(RIVALS), e],
                             capture_output=True, text=True, timeout=30, check=True).stdout.strip()
        name, port, health, variants = out.split("|")
        assert name == e and health.startswith("/") and variants
        ports.add(port)
        assert "stop_by_pidfile" in (RIVALS / e / "stop.sh").read_text()
        assert "serve_main" in (RIVALS / e / "serve.sh").read_text()
    assert len(ports) == len(ENGINES)


def test_ascii_only():
    bad = [str(p) for p in RIVALS.rglob("*") if p.is_file() and any(b > 127 for b in p.read_bytes())]
    assert bad == []


SHIM_TIMEOUT = r'''#!/usr/bin/env python3
import subprocess, sys
a = sys.argv[1:]
k = 10.0
if a[0] == "-k":
    k = float(a[1]); a = a[2:]
t = float(a[0]); cmd = a[1:]
p = subprocess.Popen(cmd)
try:
    sys.exit(p.wait(t))
except subprocess.TimeoutExpired:
    p.terminate()
    try:
        p.wait(k)
    except subprocess.TimeoutExpired:
        p.kill()
    sys.exit(124)
'''
SHIM_SETSID = '''#!/usr/bin/env python3
import os, sys
os.setsid()
os.execvp(sys.argv[1], sys.argv[1:])
'''
FAKE_SERVER = '''import sys, time
sys.path.insert(0, sys.argv[1])
import openai_adapter as oa
class E:
    model_id = "fake/model"; eos_ids = {2}
    def encode_chat(self, messages):
        return [7] * (sum(len(str(m.get("content"))) for m in messages) // 4)
    def decode(self, ids):
        return "x" * len(ids)
    def run_batch(self, rows, on_token):
        for s in range(max(m for _, m, _ in rows)):
            time.sleep(0.01)
            for i in range(len(rows)):
                done = on_token(i, 100 + s)
            if done:
                return
oa.main(sys.argv[3:], engine_factory=lambda a: E())
'''
FAKE_CONF = '''RV_NAME=fake
RV_PORT=%d
RV_HEALTH=/health
RV_VARIANTS="good bad"
RV_MARK="adapter"
'''
FAKE_SERVE = '''#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"
VARIANT=${1:-good}
if [ "$VARIANT" = bad ]; then
  cmd=(%s -c "import sys; print('fake engine fails'); sys.exit(3)")
else
  cmd=(%s "$D/fake_server.py" "$RIVALS_DIR" x --model-path /none --port "$RV_PORT" --batch-window-ms 300)
fi
serve_main "$RV_NAME" "$RV_PORT" "$RV_HEALTH" "fake" "$VARIANT" "${cmd[@]}"
'''
FAKE_STOP = '''#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$D/../lib.sh"; . "$D/conf.sh"
stop_by_pidfile "$RV_NAME" "$RV_ROOT/$RV_NAME"
'''


def write_exec(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def fake_rivals(tmp_path):
    """A copy of tools/rivals/ (lib.sh, run_rival.sh, the two Python tools) with one fake engine."""
    rv = tmp_path / "rivals"
    (rv / "fake").mkdir(parents=True)
    for f in ("lib.sh", "run_rival.sh", "kv_fill_test.py", "openai_adapter.py"):
        shutil.copy2(RIVALS / f, rv / f)
    port = free_port()
    (rv / "fake" / "conf.sh").write_text(FAKE_CONF % port)
    (rv / "fake" / "fake_server.py").write_text(FAKE_SERVER)
    write_exec(rv / "fake" / "serve.sh", FAKE_SERVE % (sys.executable, sys.executable))
    write_exec(rv / "fake" / "stop.sh", FAKE_STOP)
    shims = tmp_path / "shims"
    shims.mkdir()
    if not shutil.which("timeout"):
        write_exec(shims / "timeout", SHIM_TIMEOUT.replace("/usr/bin/env python3", sys.executable))
    if not shutil.which("setsid"):
        write_exec(shims / "setsid", SHIM_SETSID.replace("/usr/bin/env python3", sys.executable))
    env = dict(os.environ, PATH="%s:%s" % (shims, os.environ["PATH"]), RV_ROOT=str(tmp_path / "rv"),
               MX_PIDS_FILE=str(tmp_path / "pids"), MX_OUT=str(tmp_path),
               RESULTS_ROOT=str(tmp_path / "results"), BASELINES_DIR=str(ENGINE / "baselines"),
               PYTHON=sys.executable, HEALTH_TIMEOUT="60", STOP_TIMEOUT="10", WORKLOADS="chat",
               CONCURRENCY="1 2", MAX_TOKENS="4", CELL_TIMEOUT="120", KV_TIMEOUT="700",
               BENCH_EXTRA="--nvidia-smi off --no-warmup",
               KV_ARGS="--streams 2 --start-tokens 64 --growth 2 --gen-tokens 4 --max-total 600 --refine 0")
    return rv, env, tmp_path


def run_rival(rv, env, *args):
    return subprocess.run(["bash", str(rv / "run_rival.sh")] + list(args), env=env, capture_output=True,
                          text=True, timeout=300)


def test_run_rival_end_to_end_with_fake_engine(fake_rivals):
    rv, env, tmp = fake_rivals
    r = run_rival(rv, env, "fake", "good")
    out = tmp / "results" / "fake-good"
    assert r.returncode == 0, r.stdout + r.stderr + (out / "bench.log").read_text()
    js = sorted(p.name for p in out.glob("fake-good_rep0_*.json"))
    assert js == ["fake-good_rep0_chat_c1_m4.json", "fake-good_rep0_chat_c2_m4.json"]
    for p in out.glob("fake-good_rep0_*.json"):
        d = json.loads(p.read_text())
        assert d["complete"] is True and "mark: adapter" in d["note"]
    kv = json.loads((out / "kv_fill.json").read_text())
    assert kv["stop_reason"] == "max_total" and kv["largest_passing_size"] == 256
    cells = (out / "cells.log").read_text()
    assert "chat c1 m4 ok" in cells and "chat c2 m4 ok" in cells and "K kv_fill rc=0" in cells
    assert "# effective command:" in (out / "server.log").read_text()
    assert "# variant: good" in (out / "server.cmd").read_text()
    assert not (tmp / "rv" / "fake" / "fake.pid").exists()  # stopped by its PID file
    assert (tmp / "pids").read_text().split()  # the server PID is given to the queue runner
    assert (tmp / "fake-good.tgz").is_file()  # copy for the queue runner (MX_OUT)
    with tarfile.open(tmp / "results" / "fake-good.tgz") as t:
        assert "fake-good/cells.log" in t.getnames()
    # a second run skips the complete cells (resumable)
    r = run_rival(rv, dict(env, KV_FILL="0"), "fake", "good")
    assert r.returncode == 0 and "skip" in (out / "bench.log").read_text().lower()


def test_run_rival_skip_cells_are_recorded_not_run(fake_rivals):
    rv, env, tmp = fake_rivals
    r = run_rival(rv, dict(env, KV_FILL="0", SKIP_CELLS="chat:2 agent64k:16"), "fake", "good")
    out = tmp / "results" / "fake-good"
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(p.name for p in out.glob("fake-good_rep0_*.json")) == ["fake-good_rep0_chat_c1_m4.json"]
    cells = (out / "cells.log").read_text()
    assert "chat c1 m4 ok" in cells
    assert "chat c2 m4 NOT_RUN (memory limit of the shared card)" in cells
    r = run_rival(rv, dict(env, KV_FILL="0", SKIP_CELLS="chat:1 chat:2", SKIP_REASON="test reason"), "fake", "good")
    assert r.returncode == 0 and "chat c1 m4 NOT_RUN (test reason)" in (out / "cells.log").read_text()


def test_run_rival_start_failure_captures_state(fake_rivals):
    rv, env, tmp = fake_rivals
    r = run_rival(rv, env, "fake", "bad")
    out = tmp / "results" / "fake-bad"
    assert r.returncode == 1
    assert "SERVER_START_FAILED" in (out / "cells.log").read_text()
    fails = list(out.glob("fail_start_*.txt"))
    assert len(fails) == 1
    text = fails[0].read_text()
    assert "fake engine fails" in text and "## nvidia-smi" in text
    assert (tmp / "results" / "fake-bad.tgz").is_file()


def test_run_rival_cell_failure_and_restart(fake_rivals):
    rv, env, tmp = fake_rivals
    # a bench client that fails: every cell is recorded with its rc and the state is captured
    r = run_rival(rv, dict(env, BENCH_EXTRA="--no-such-flag", KV_FILL="0"), "fake", "good")
    out = tmp / "results" / "fake-good"
    assert r.returncode == 1
    assert "chat c1 m4 rc=2" in (out / "cells.log").read_text()
    assert (out / "fail_chat_c1.txt").is_file()


def test_run_rival_usage_errors(fake_rivals):
    rv, env, _ = fake_rivals
    assert run_rival(rv, env, "fake").returncode == 1
    assert run_rival(rv, env, "nosuch", "good").returncode == 1
    assert run_rival(rv, env, "fake", "nosuch").returncode == 1


SHIM_FLOCK = '''#!/usr/bin/env python3
import os, sys, time
open(os.environ["FLOCK_MARK"], "w").write("waiting")
time.sleep(30)  # a lock held by another job
os.execvp(sys.argv[2], sys.argv[2:])
'''


def test_run_rival_term_during_a_cell_stops_server_and_archives(fake_rivals):
    """A queue runner's hard limit sends TERM while a cell waits (here: for the card lock)."""
    rv, env, tmp = fake_rivals
    shims = tmp / "flockshim"
    shims.mkdir()
    write_exec(shims / "flock", SHIM_FLOCK.replace("/usr/bin/env python3", sys.executable))
    mark = tmp / "flock_mark"
    env = dict(env, KV_FILL="0", CARD_LOCK=str(tmp / "card.lock"), FLOCK_MARK=str(mark),
               PATH="%s:%s" % (shims, env["PATH"]))
    p = subprocess.Popen(["bash", str(rv / "run_rival.sh"), "fake", "good"], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while not mark.exists() and time.time() - t0 < 60:
        time.sleep(0.2)
    assert mark.exists(), "the cell did not start"
    assert (tmp / "rv" / "fake" / "fake.pid").exists()
    t1 = time.time()
    p.terminate()
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 130, out
    assert time.time() - t1 < 20, "the traps waited for the cell"
    assert "stop the running step" in out, out
    assert not (tmp / "rv" / "fake" / "fake.pid").exists()  # server stopped by its PID file
    assert (tmp / "results" / "fake-good.tgz").is_file()
