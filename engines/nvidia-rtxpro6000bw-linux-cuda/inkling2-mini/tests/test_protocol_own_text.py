"""tools/protocol/own_text_check.py against mx_server with the fake engine (env MX_SERVER_BIN, as
tests/test_server_e2e.py): run mode alone and with other streams, compare mode, and the error paths."""
import json
import os
import pathlib
import subprocess
import sys
import time

import pytest

ENGINE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE / "tools" / "protocol"))
import own_text_check as otc  # noqa: E402

SERVER = os.environ.get("MX_SERVER_BIN", "")
TOK = os.environ.get("MX_TOKENIZER_JSON", "")
if not (TOK and os.path.isfile(TOK)):
    TOK = str(ENGINE / "tests" / "data" / "mini_tokenizer.json")
DATA = ENGINE / "baselines" / "data"

needs_server = pytest.mark.skipif(not (SERVER and os.path.isfile(SERVER)) or not (DATA / "pisub.json").exists(),
                                  reason="MX_SERVER_BIN not set or no bench data")


@pytest.fixture()
def url(tmp_path):
    port_file = tmp_path / "port"
    log = open(str(tmp_path / "server.log"), "w")
    p = subprocess.Popen([SERVER, "--fake-engine", "--tokenizer", TOK, "--port", "0", "--port-file", str(port_file),
                          "--streams", "4"], stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        if port_file.exists() or p.poll() is not None:
            break
        time.sleep(0.05)
    assert p.poll() is None
    yield "http://127.0.0.1:%d" % int(port_file.read_text())
    p.terminate()
    p.wait(timeout=20)
    log.close()


@needs_server
def test_run_and_compare(url, tmp_path, capsys):
    a, b, c = (str(tmp_path / n) for n in ("a.json", "b.json", "c.json"))
    assert otc.main(["run", "--url", url, "--out", a, "--workload", "chat", "--others", "2", "--max-tokens", "24"]) == 0
    assert otc.main(["run", "--url", url, "--out", b, "--workload", "chat", "--others", "0", "--max-tokens", "24"]) == 0
    ra, rb = json.load(open(a)), json.load(open(b))
    assert ra["same"] and ra["together"]["text"] == ra["alone"]["text"] and ra["alone"]["usage"]["completion_tokens"] == 24
    assert rb["same"] and rb["together"] is None and rb["alone"]["text"] == ra["alone"]["text"]
    assert otc.main(["compare", a, b]) == 0
    assert "PASS" in capsys.readouterr().out
    rb["alone"]["text"] = rb["alone"]["text"][:-1] + "#"
    json.dump(rb, open(c, "w"))
    assert otc.main(["compare", a, c]) == 1
    assert "FAIL" in capsys.readouterr().out
    # A request that the server refuses (max_tokens 0): no text, same is false, exit code 1.
    assert otc.main(["run", "--url", url, "--out", c, "--workload", "chat", "--others", "1", "--max-tokens", "0"]) == 1
    rc = json.load(open(c))
    assert not rc["same"] and rc["alone"]["error"] and rc["other_errors"]


def test_ask_reports_a_dead_server():
    r = otc.ask("http://127.0.0.1:9", "m", [{"role": "user", "content": "x"}], 4, 2.0)
    assert r["text"] == "" and r["error"]


def test_compare_needs_same_flags(tmp_path, capsys):
    a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
    json.dump({"alone": {"text": "x|y"}, "same": True}, open(a, "w"))
    json.dump({"alone": {"text": "x|y"}, "same": False}, open(b, "w"))
    assert otc.main(["compare", a, b]) == 1 and otc.main(["compare", a, a]) == 0
    json.dump({"alone": {"text": ""}, "same": True}, open(b, "w"))
    assert otc.main(["compare", b, b]) == 1
