"""tools/protocol/run_own_cells.sh with the fake engine: one hold of a lock file, server start, smoke test, one
bench_http cell, status file, server stop; and the refusal when other processes hold card memory.

Needs the built mx_server (env MX_SERVER_BIN, as tests/test_server_e2e.py) and the programs flock, timeout and
curl (Linux; the test skips where they are absent, for example on macOS). A wrapper named mx_server in a fake
build directory starts the real program with --fake-engine in place of the device options; a fake nvidia-smi
gives the card process list.
"""
import json
import os
import pathlib
import shutil
import subprocess

import pytest

ENGINE = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ENGINE / "tools" / "protocol" / "run_own_cells.sh"
SERVER = os.environ.get("MX_SERVER_BIN", "")
TOK = os.environ.get("MX_TOKENIZER_JSON", "")
if not (TOK and os.path.isfile(TOK)):
    TOK = str(ENGINE / "tests" / "data" / "mini_tokenizer.json")

pytestmark = pytest.mark.skipif(
    not (SERVER and os.path.isfile(SERVER)) or any(shutil.which(x) is None for x in ("flock", "timeout", "curl")),
    reason="MX_SERVER_BIN not set, or flock / timeout / curl absent")

WRAPPER = """#!/bin/bash
# mx_server of the test: the device options are dropped, the fake engine is used.
args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --real-engine) ;;
    --model|--expert-weights|--stream-ctx|--mem-limit-gib) shift ;;
    *) args+=("$1") ;;
  esac
  shift
done
echo "memory: fake"
exec "$MX_SERVER_BIN" --fake-engine "${args[@]}"
"""


def setup(tmp_path, smi_mib):
    build = tmp_path / "build"
    build.mkdir()
    w = build / "mx_server"
    w.write_text(WRAPPER)
    w.chmod(0o755)
    model = tmp_path / "model"
    model.mkdir()
    shutil.copy(TOK, str(model / "tokenizer.json"))
    bindir = tmp_path / "bin"
    bindir.mkdir()
    smi = bindir / "nvidia-smi"
    # The script asks for used_memory (number only) before the start; bench_http asks for pid,used_memory.
    smi.write_text("#!/bin/sh\ncase \"$*\" in *nounits*) [ %d -gt 0 ] && echo %d;; esac\nexit 0\n" % (smi_mib, smi_mib))
    smi.chmod(0o755)
    data = ENGINE / "baselines" / "data"
    if not (data / "realistic_mixed_corpus.txt").exists():
        pytest.skip("no bench data in baselines/data")
    env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ["PATH"], MX_SERVER_BIN=SERVER,
               LOCK=str(tmp_path / "card.lock"), CELLS="chat:2", STREAMS="4", MAX_TOKENS="8", HOLD_S="120",
               START_S="30", LABEL="own-test", RUN_TAG="t", DATA_DIR=str(data), LOCK_WAIT_S="10")
    env.pop("MX_OWN_CELLS_LOCKED", None)
    return build, model, env


def run(tmp_path, env, build, model):
    out = tmp_path / "out"
    r = subprocess.run(["bash", str(SCRIPT), str(build), str(model), str(out)], env=env, capture_output=True,
                       text=True, timeout=300)
    return r, out


def test_one_hold_with_the_fake_engine(tmp_path):
    build, model, env = setup(tmp_path, 0)
    r, out = run(tmp_path, env, build, model)
    log = (out / "run.log").read_text()
    assert r.returncode == 0, log + r.stdout + r.stderr
    assert "smoke: same answer alone and with 3 other streams: True" in log
    assert "cell chat:2 rc=0" in log and "PASS" in log.splitlines()[-2] + log.splitlines()[-1]
    assert "server stopped" in log and not (out / "server.pid").exists()
    cell = json.loads((out / "own-test_rep0_chat_c2_m8.json").read_text())
    assert cell["complete"] and cell["cold"]["summary"]["errors"] == 0 and cell["warm"]["summary"]["errors"] == 0
    assert cell["cold"]["summary"]["completion_tokens_usage_total"] == 16
    assert "own engine, plain decode" in cell["note"]
    status = json.loads((out / "status_chat_c2_rep0.json").read_text())
    assert status["scheduler"]["errors"] == 0 and status["config"]["chunks_per_step"] == 8
    assert status["config"]["first_burst"] == 0


def test_refuses_when_other_processes_hold_the_card(tmp_path):
    build, model, env = setup(tmp_path, 5000)
    r, out = run(tmp_path, env, build, model)
    assert r.returncode == 3
    log = (out / "run.log").read_text()
    assert "REFUSED: other processes hold 5000 MiB" in log and not (out / "port").exists()


def test_cell_k_and_server_options(tmp_path):
    build, model, env = setup(tmp_path, 0)
    env.update(CELLS="", SMOKE="0", SERVER_FLAGS="--first-burst 4", P="2",
               KV_HOLD="--streams 2 --start-tokens 64 --growth 4 --refine 0 --gen-tokens 64 --max-total 600")
    r, out = run(tmp_path, env, build, model)
    log = (out / "run.log").read_text()
    assert "cell K rc=" in log
    status = json.loads((out / "status_kv_hold.json").read_text())
    assert status["config"]["first_burst"] == 4 and status["config"]["chunks_per_step"] == 2
    k = json.loads((out / "kv_hold_own-test.json").read_text())
    assert k["streams"] == 2 and k["steps"]
