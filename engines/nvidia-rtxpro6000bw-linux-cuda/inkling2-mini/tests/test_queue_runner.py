"""Unit tests of tools/queue/runner.py (the queue runner of the card), on this host with a fake nvidia-smi.

Scenarios: normal item, failing item, timeout with a detached server process, lost needs, skipped item, items that
need a bootstrap job, the filler start and stop, the wait for foreign GPU work, the STOP file, a restart after an
interrupted run, bad queue lines. No GPU, no network.
"""
import json
import os
import pathlib
import signal
import stat
import subprocess
import sys
import tarfile
import threading
import time
import types

import pytest

QUEUE = pathlib.Path(__file__).resolve().parent.parent / "tools" / "queue"
sys.path.insert(0, str(QUEUE))
import runner  # noqa: E402


def write(p, text, mode=None):
    p = pathlib.Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    if mode:
        p.chmod(mode)
    return p


@pytest.fixture
def env(tmp_path):
    """Root directory, code directory with test scripts, PATH with a fake nvidia-smi that reads a file."""
    root, code, fakebin = tmp_path / "mx", tmp_path / "code", tmp_path / "bin"
    gpu = tmp_path / "gpu_mib"
    gpu.write_text("0")
    write(fakebin / "nvidia-smi", "#!/bin/bash\n"
          "case \"$*\" in *nounits*) cat %s;; *) echo \"$(cat %s) MiB, 0 %%, 40, 30 W\";; esac\n" % (gpu, gpu),
          stat.S_IRWXU)
    write(fakebin / "free", "#!/bin/bash\necho fake free\n", stat.S_IRWXU)
    write(code / "ok.sh", "echo ok $MX_ITEM; mkdir -p \"$MX_OUT\"; echo result > \"$MX_OUT/r.txt\"\n")
    write(code / "fail.sh", "echo failing; exit 3\n")
    write(code / "skip.sh", "exit 75\n")
    # a detached "server" in its own session, recorded in MX_PIDS_FILE, then a long sleep
    write(code / "hang.sh", "python3 -c 'import subprocess,sys; p=subprocess.Popen([\"sleep\",\"60\"],"
          " start_new_session=True); open(sys.argv[1],\"a\").write(str(p.pid)+\"\\n\"); print(p.pid)' \"$MX_PIDS_FILE\""
          " > server.pid\nsleep 60\n")
    write(code / "leave.sh", "python3 -c 'import subprocess,sys; p=subprocess.Popen([\"sleep\",\"60\"],"
          " start_new_session=True); open(sys.argv[1],\"a\").write(str(p.pid)+\"\\n\")' \"$MX_PIDS_FILE\"\n")
    write(code / "fill.sh", "echo filler; sleep 60\n")
    write(code / "big.sh", "head -c 3000 /dev/zero > \"$MX_OUT/big.bin\"; echo small > \"$MX_OUT/s.txt\"\n")
    e = dict(os.environ, PATH="%s:%s" % (fakebin, os.environ["PATH"]), MX_ROOT=str(root), MX_POLL="0.05",
             MX_KILL_GRACE="1", MX_EXIT_WHEN_DONE="1", MX_FOREIGN_MIB="2000", MX_FOREIGN_WAIT="1800")
    (root / "queue").mkdir(parents=True)
    (root / "boot" / "state").mkdir(parents=True)
    return {"root": root, "code": code, "env": e, "gpu": gpu, "tmp": tmp_path}


def boot(env, job, text):
    write(env["root"] / "boot" / "state" / job, text + "\n")


def queue(env, lines, fillers=""):
    write(env["root"] / "queue" / "queue.txt", "\n".join(lines) + "\n")
    write(env["root"] / "queue" / "fillers.txt", fillers)


def make(env, **kw):
    e = dict(env["env"], **kw)
    return runner.Runner(code=str(env["code"]), env=e)


def states(env):
    d = env["root"] / "queue" / "items"
    return {p.name: (p / "state").read_text().strip() for p in d.iterdir() if (p / "state").exists()}


def events(env):
    p = env["root"] / "queue" / "events.log"
    return p.read_text() if p.exists() else ""


def run_bg(r):
    t = threading.Thread(target=r.run, daemon=True)
    t.start()
    return t


def wait_for(cond, limit=20.0):
    end = time.time() + limit
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_parse_and_read_queue(tmp_path):
    assert runner.parse_line("  # comment") is None
    assert runner.parse_line("") is None
    it = runner.parse_line("a | x.sh arg | 10 | b, c | shared")
    assert it == {"name": "a", "script": "x.sh arg", "timeout": 10.0, "needs": ["b", "c"], "gpu": "shared"}
    assert runner.parse_line("a | x.sh | 5 | - | none")["needs"] == []
    with pytest.raises(ValueError):
        runner.parse_line("a | x.sh | 5")
    with pytest.raises(ValueError):
        runner.parse_line("a | x.sh | 5 | - | half")
    assert runner.read_queue(str(tmp_path / "missing.txt")) == ([], [])
    p = write(tmp_path / "q.txt", "a | x.sh | 5 | - | none\nbad line\n")
    items, errors = runner.read_queue(str(p))
    assert [i["name"] for i in items] == ["a"] and len(errors) == 1


def test_main_scenario(env):
    """ok, fail, lost needs, timeout with a detached server, skip, unknown need, needs on boot jobs, archives."""
    boot(env, "unpack", "DONE 0")
    boot(env, "bad", "FAILED 4")
    write(env["root"] / "boot" / "jobs.txt", "unpack bad dl\n")
    queue(env, [
        "# test queue",
        "a_ok    | ok.sh        | 30  | unpack      | exclusive",
        "b_fail  | fail.sh      | 30  | -           | exclusive",
        "c_lost  | ok.sh        | 30  | b_fail      | exclusive",
        "d_hang  | hang.sh      | 1.5 | a_ok        | exclusive",
        "e_skip  | skip.sh      | 30  | -           | shared",
        "f_bootf | ok.sh        | 30  | bad         | none",
        "g_unk   | ok.sh        | 30  | nosuchjob   | none",
        "h_none  | ok.sh        | 30  | -           | none",
        "i_big   | big.sh       | 30  | -           | shared",
        "j_leave | leave.sh     | 30  | -           | shared",
        "this line is bad",
    ])
    r = make(env, MX_ARCHIVE_MAX_MB=str(2000 / 2**20))
    assert r.run() == 0
    st = states(env)
    assert st["a_ok"] == "DONE 0"
    assert st["b_fail"] == "FAILED 3"
    assert st["c_lost"] == "LOST_NEEDS b_fail"
    assert st["d_hang"] == "TIMEOUT"
    assert st["e_skip"] == "SKIPPED 75"
    assert st["f_bootf"] == "LOST_NEEDS bad"
    assert st["g_unk"] == "LOST_NEEDS nosuchjob"
    assert st["h_none"] == "DONE 0" and st["i_big"] == "DONE 0" and st["j_leave"] == "DONE 0"
    items = env["root"] / "queue" / "items"
    # the detached server of the timed-out item was killed with its process group
    spid = int((items / "d_hang" / "server.pid").read_text())
    assert wait_for(lambda: not runner.pid_alive(spid), 10)
    fail = (items / "b_fail" / "failure.txt").read_text()
    assert "failing" in fail and "== nvidia-smi" in fail and "== free -m" in fail and "== dmesg tail" in fail
    assert (items / "d_hang" / "failure.txt").exists()
    ev = events(env)
    for word in ("runner_start", "start a_ok", "end b_fail", "lost_needs c_lost", "timeout d_hang",
                 "leftover_killed j_leave", "bad_line", "runner_exit"):
        assert word in ev, word
    out = sorted(os.listdir(env["root"] / "queue" / "out"))
    tgz = [f for f in out if f.endswith(".tgz")]
    assert any(f.endswith("_a_ok_DONE.tgz") for f in tgz) and any("_d_hang_TIMEOUT" in f for f in tgz)
    assert "INDEX.txt" in out
    big = [f for f in tgz if "i_big" in f][0]
    with tarfile.open(env["root"] / "queue" / "out" / big) as t:
        names = t.getnames()
        man = t.extractfile("i_big/ARCHIVE_MANIFEST.txt").read().decode()
    assert "i_big/out/s.txt" in names and "i_big/out/big.bin" not in names and "out/big.bin 3000" in man
    s = json.loads((env["root"] / "queue" / "STATUS.json").read_text())
    assert s["running"] == [] and {i["name"] for i in s["items"]} >= {"a_ok", "b_fail"}
    assert s["boot"]["unpack"] == "DONE 0" and "MiB" in s["gpu"]


def test_filler_start_and_stop(env):
    """No item can run (waiting for boot job dl) -> filler runs; dl DONE -> filler stopped, item runs."""
    write(env["root"] / "boot" / "jobs.txt", "dl\n")
    queue(env, ["late | ok.sh | 30 | dl | exclusive"],
          "f1 | fill.sh | 60 | - | exclusive\nf2 | fill.sh | 60 | missing_job | exclusive\nbad filler line\n")
    r = make(env)
    t = run_bg(r)
    fill = env["root"] / "queue" / "items" / "_fill" / "f1-001"
    assert wait_for(lambda: (fill / "log").exists() and "filler" in (fill / "log").read_text())
    sp = env["root"] / "queue" / "STATUS.json"
    assert wait_for(lambda: sp.exists() and (json.loads(sp.read_text()).get("filler") or {}).get("name") == "f1")
    assert json.loads(sp.read_text())["waiting_for_needs"] == ["late"]
    boot(env, "dl", "DONE 0")
    t.join(20)
    assert not t.is_alive()
    assert states(env)["late"] == "DONE 0"
    assert (fill / "state").read_text().strip() == "STOPPED"
    ev = events(env)
    assert "filler_stop f1 reason=item_ready:late" in ev
    assert ev.index("filler_stop f1") < ev.index("start late")
    assert any("f1-001_STOPPED" in f for f in os.listdir(env["root"] / "queue" / "out"))


def test_filler_stops_when_queue_done_and_round_robin(env):
    """A shared item running does not block a none item; the filler round robin skips fillers with unmet needs."""
    queue(env, ["x | ok.sh | 30 | dl | none"], "f1 | fill.sh | 60 | - | exclusive\nf2 | ok.sh | 60 | - | exclusive\n")
    write(env["root"] / "boot" / "jobs.txt", "dl\n")
    r = make(env)
    t = run_bg(r)
    assert wait_for(lambda: (env["root"] / "queue" / "items" / "_fill" / "f1-001" / "log").exists())
    # x has gpu none: it does not stop the filler; it runs when dl is DONE, then the queue is done
    boot(env, "dl", "DONE 0")
    t.join(20)
    assert not t.is_alive()
    assert "filler_stop f1 reason=queue_done" in events(env)


def test_filler_round_robin_after_end(env):
    queue(env, ["late | ok.sh | 30 | dl | exclusive"], "f1 | ok.sh | 60 | - | exclusive\nf2 | ok.sh | 60 | - | exclusive\n")
    write(env["root"] / "boot" / "jobs.txt", "dl\n")
    r = make(env)
    t = run_bg(r)
    fd = env["root"] / "queue" / "items" / "_fill"
    assert wait_for(lambda: (fd / "f1-002" / "state").exists() and (fd / "f2-001" / "state").exists())
    boot(env, "dl", "DONE 0")
    t.join(20)
    assert states(env)["late"] == "DONE 0"


def test_foreign_gpu_wait(env):
    """GPU memory in use by work that is not ours: the exclusive item waits, then starts after the limit."""
    env["gpu"].write_text("50000")
    queue(env, ["a | ok.sh | 30 | - | exclusive"])
    r = make(env, MX_FOREIGN_WAIT="0.5")
    assert r.run() == 0
    ev = events(env)
    assert "foreign_gpu_wait" in ev and "foreign_gpu_wait_end" in ev
    assert ev.index("foreign_gpu_wait_end") < ev.index("start a")


def test_foreign_gpu_wait_clears(env):
    env["gpu"].write_text("50000")
    queue(env, ["a | ok.sh | 30 | - | exclusive"])
    r = make(env)
    t = run_bg(r)
    assert wait_for(lambda: "foreign_gpu_wait" in events(env))
    env["gpu"].write_text("100")
    t.join(20)
    assert states(env)["a"] == "DONE 0" and "foreign_gpu_wait_end" not in events(env)


def test_gpu_unreadable(env, tmp_path):
    e = dict(env["env"], PATH="/usr/bin:/bin")
    r = runner.Runner(code=str(env["code"]), env=e)
    assert r.gpu_used_mib() is None
    queue(env, ["a | ok.sh | 30 | - | exclusive"])
    assert r.run() == 0
    st = json.loads((env["root"] / "queue" / "STATUS.json").read_text())
    assert st["gpu"].startswith("not readable")


def test_failure_capture_tools_missing(env):
    e = dict(env["env"], PATH="/usr/bin:/bin")
    r = runner.Runner(code=str(env["code"]), env=e)
    queue(env, ["b | fail.sh | 30 | - | none"])
    assert r.run() == 0
    f = (env["root"] / "queue" / "items" / "b" / "failure.txt").read_text()
    assert "nvidia-smi: not readable" in f


def test_capture_failure_without_log(env):
    r = make(env)
    d = env["root"] / "queue" / "items" / "nolog"
    d.mkdir(parents=True)
    job = runner.Job({"name": "nolog"}, str(d), None, "item")
    r.capture_failure(job, "test")
    assert "== no log" in (d / "failure.txt").read_text()


def test_stop_file_and_recover(env):
    """STOP file: running item INTERRUPTED and filler STOPPED; a new runner marks a leftover RUNNING item."""
    queue(env, ["a | fill.sh | 60 | - | none", "w | ok.sh | 60 | dl | exclusive"], "f1 | fill.sh | 60 | - | exclusive\n")
    write(env["root"] / "boot" / "jobs.txt", "dl\n")
    r = make(env, MX_EXIT_WHEN_DONE="0")
    t = run_bg(r)
    assert wait_for(lambda: (env["root"] / "queue" / "items" / "_fill" / "f1-001" / "log").exists()
                    and states(env).get("a", "").startswith("RUNNING"))
    write(env["root"] / "queue" / "STOP", "")
    t.join(20)
    assert not t.is_alive()
    assert states(env)["a"] == "INTERRUPTED"
    assert "runner_stop" in events(env)
    # an item left RUNNING by a dead runner, with a live process group and a recorded server
    sleeper = subprocess.Popen(["sleep", "60"], start_new_session=True)
    server = subprocess.Popen(["sleep", "60"], start_new_session=True)
    d = env["root"] / "queue" / "items" / "z"
    write(d / "state", "RUNNING %d 2026-01-01T00:00:00Z\n" % sleeper.pid)
    write(d / "pids", "%d\n" % server.pid)
    os.remove(env["root"] / "queue" / "STOP")
    queue(env, ["z | ok.sh | 60 | - | none"])
    r2 = make(env)
    assert r2.run() == 0
    assert states(env)["z"] == "INTERRUPTED"
    assert sleeper.wait(10) == -signal.SIGKILL and server.wait(10) == -signal.SIGKILL
    assert "interrupted z" in events(env)


def test_recover_dead_group(env):
    d = env["root"] / "queue" / "items" / "y"
    write(d / "state", "RUNNING 999999 2026-01-01T00:00:00Z\n")
    queue(env, ["y | ok.sh | 60 | - | none"])
    assert make(env).run() == 0
    assert states(env)["y"] == "INTERRUPTED"


def test_need_status_paths(env):
    r = make(env)
    names = {"q1"}
    assert r.need_status("q1", names) == "wait"
    r.set_state("q1", "RUNNING 1 x")
    assert r.need_status("q1", names) == "wait"
    r.set_state("q1", "TIMEOUT")
    assert r.need_status("q1", names) == "lost"
    assert r.need_status("dl", names) == "wait"          # no jobs.txt yet, bootstrap not ended
    boot(env, "dl", "RUNNING")
    assert r.need_status("dl", names) == "wait"
    write(env["root"] / "boot" / "BOOT_DONE", "")
    assert r.need_status("dl", names) == "lost"


def test_shared_items_share_and_exclusive_waits(env):
    """Two shared items run together; an exclusive item waits until they end and blocks later GPU items."""
    write(env["code"] / "s.sh", "sleep 0.6\n")
    queue(env, ["s1 | s.sh | 30 | - | shared", "s2 | s.sh | 30 | - | shared", "x | ok.sh | 30 | - | exclusive",
                "s3 | ok.sh | 30 | - | shared"])
    assert make(env).run() == 0
    ev = events(env).splitlines()
    pos = {n: next(i for i, l in enumerate(ev) if (" start %s " % n) in l) for n in ("s1", "s2", "x", "s3")}
    ends = {n: next(i for i, l in enumerate(ev) if (" end %s " % n) in l) for n in ("s1", "s2", "x")}
    assert pos["s2"] < ends["s1"]                       # shared items overlap
    assert pos["x"] > ends["s1"] and pos["x"] > ends["s2"]
    assert pos["s3"] > ends["x"]                        # not started before the blocked exclusive item


def test_main_pid_lock(env, monkeypatch, capsys):
    monkeypatch.setenv("MX_ROOT", str(env["root"]))
    write(env["root"] / "queue" / "runner.pid", str(os.getppid()))
    assert runner.main() == 3
    assert "already running" in capsys.readouterr().out
    for k, v in env["env"].items():
        monkeypatch.setenv(k, v)
    queue(env, [])
    write(env["root"] / "queue" / "runner.pid", "999999")
    assert runner.main() == 0
    assert (env["root"] / "queue" / "runner.pid").read_text() == str(os.getpid())


def test_rerun_after_state_removed(env):
    """To run an item again, remove its state file: old pids and failure files are removed at the start."""
    d = env["root"] / "queue" / "items" / "a"
    write(d / "failure.txt", "old failure\n")
    write(d / "pids", "999999\n")
    queue(env, ["a | ok.sh | 30 | - | none"])
    assert make(env).run() == 0
    assert states(env)["a"] == "DONE 0" and not (d / "failure.txt").exists() and not (d / "pids").exists()


def test_straggler_in_other_process_group_is_killed(env, tmp_path):
    """A process that left the process group of the item (as `timeout` does) but stays in its session is found in
    the process table (a fake /proc here) and killed when the item ends."""
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "1").mkdir()                                   # no stat file
    write(proc / "2" / "stat", "2 (x) S")                  # too short
    write(env["code"] / "straggle.sh",
          "perl -e 'setpgrp(0, 0); exec \"sleep\", 60' & c=$!\n"
          "mkdir -p \"$MX_PROC/$c\"; echo \"$c (sleep) S 1 $c $$ 0 0\" > \"$MX_PROC/$c/stat\"\n"
          "echo $c > straggler.pid\n")
    queue(env, ["s | straggle.sh | 30 | - | none"])
    r = make(env, MX_PROC=str(proc))
    assert r.run() == 0
    c = int((env["root"] / "queue" / "items" / "s" / "straggler.pid").read_text())
    assert states(env)["s"] == "DONE 0"
    assert "leftover_killed s" in events(env)
    assert wait_for(lambda: not runner.pid_alive(c), 10)
    assert r.session_members(999999) == []


def test_timeout_item_that_ignores_term(env):
    """An item that ignores SIGTERM is killed with SIGKILL after the grace time."""
    write(env["code"] / "stubborn.sh", "trap '' TERM\nwhile true; do sleep 0.1; done\n")
    queue(env, ["t | stubborn.sh | 0.5 | - | none"])
    t0 = time.time()
    assert make(env).run() == 0
    assert states(env)["t"] == "TIMEOUT" and time.time() - t0 >= 1.0


def test_branch_paths_without_work(env):
    """Small paths: pids file lines that are not new pids, a script given with an absolute path, no bootstrap
    state directory, recover of a RUNNING item with a bad pids line, stop_all with no job and no filler."""
    d = env["tmp"] / "jobdir"
    write(d / "pids", "111\nabc\n222\n222\n")
    job = runner.Job({"name": "j"}, str(d), types.SimpleNamespace(pid=111), "item")
    assert job.pgids() == [111, 222]

    r = make(env)
    item = {"name": "f", "script": str(env["code"] / "ok.sh"), "timeout": 30, "needs": [], "gpu": "none"}
    job = r.start(item, "filler", str(env["tmp"] / "abs"))
    assert job.proc.wait(10) == 0 and r.jobs == {}
    assert (env["tmp"] / "abs" / "out" / "r.txt").read_text() == "result\n"
    assert " %s\n" % item["script"] in (env["tmp"] / "abs" / "log").read_text().splitlines(True)[0]

    (env["root"] / "boot" / "state").rmdir()
    r.status([], [])
    assert json.loads((env["root"] / "queue" / "STATUS.json").read_text())["boot"] == {}

    r.set_state("y", "RUNNING 999999 2026-01-01T00:00:00Z")    # no such process
    write(env["root"] / "queue" / "items" / "y" / "pids", "not-a-pid\n")
    r.recover()
    assert states(env)["y"] == "INTERRUPTED" and "interrupted y pid=999999" in events(env)

    before = events(env)
    r.stop_all()
    assert events(env) == before
