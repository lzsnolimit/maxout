"""Dry run of the whole card queue on this host (MX_DRY=1): pack.sh makes the archive, it is unpacked into a
temporary work area, start.sh starts bootstrap.sh and the runner detached, and every item of the real queue.txt
runs in dry-run mode with a fake nvidia-smi. Also: pull.sh with a fake vm.sh, and bash -n of every script.
No GPU, no network.
"""
import json
import os
import pathlib
import stat
import subprocess
import tarfile
import time

QUEUE = pathlib.Path(__file__).resolve().parent.parent / "tools" / "queue"
MEAS = QUEUE.parent / "meas"


def scripts():
    return sorted(QUEUE.glob("*.sh")) + sorted((QUEUE / "items").glob("*.sh"))


def test_bash_syntax_and_ascii():
    bad = {}
    for p in scripts() + sorted(MEAS.glob("*.sh")):
        r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True, timeout=30)
        if r.returncode:
            bad[p.name] = r.stderr
    assert bad == {}
    for p in list(QUEUE.rglob("*")):
        if p.is_file() and p.suffix in (".sh", ".py", ".txt"):
            assert all(b < 128 for b in p.read_bytes()), p


def test_queue_file_names_scripts_that_exist():
    import sys
    sys.path.insert(0, str(QUEUE))
    import runner
    for f in ("queue.txt", "fillers.txt"):
        items, errors = runner.read_queue(str(QUEUE / f))
        assert errors == [] and items
        for it in items:
            assert (QUEUE / it["script"].split()[0]).is_file(), it
    names = [it["name"] for it in runner.read_queue(str(QUEUE / "queue.txt"))[0]]
    assert names == ["q0%d" % i for i in range(1, 10)]


def fake_bin(d, gpu_mib="0"):
    d.mkdir(parents=True, exist_ok=True)
    (d / "nvidia-smi").write_text("#!/bin/bash\ncase \"$*\" in *nounits*) echo %s;; *) echo '%s MiB, 0 %%, 40, 30 W';; esac\n"
                                  % (gpu_mib, gpu_mib))
    (d / "nvidia-smi").chmod(stat.S_IRWXU)
    return d


def test_whole_queue_dry_run(tmp_path):
    work, root, hf = tmp_path / "pack", tmp_path / "mx", tmp_path / "hf"
    env = dict(os.environ, PACK_WORK=str(work), MX_ROOT=str(root), MX_DRY="1", HF_HOME=str(hf), MX_POLL="0.1",
               MX_KILL_GRACE="1", MX_EXIT_WHEN_DONE="1",
               PATH="%s:%s" % (fake_bin(tmp_path / "bin"), os.environ["PATH"]))
    r = subprocess.run(["bash", str(QUEUE / "pack.sh")], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "vm.sh up" in r.stdout and "start.sh" in r.stdout
    arch = work / "mx_pack.tgz"
    with tarfile.open(arch) as t:
        names = set(t.getnames())
    for need in ("./MANIFEST.sha256", "./eng/tools/queue/runner.py", "./eng/tools/queue/items/q04_hf_ref.sh",
                 "./eng/tools/meas/b_experts_run.sh", "./eng/baselines/bench_http.py", "./eng/probes/run_all.sh",
                 "./eng/CMakeLists.txt"):
        assert need in names, need
    assert not any("/build/" in n or "__pycache__" in n for n in names)
    root.mkdir()
    subprocess.run(["tar", "xzf", str(arch), "-C", str(root)], check=True, timeout=120)
    r = subprocess.run(["bash", str(root / "eng/tools/queue/start.sh")], capture_output=True, text=True, env=env,
                       timeout=60)
    assert r.returncode == 0 and r.stdout.count("started") == 2, r.stdout + r.stderr
    status = root / "queue" / "STATUS.json"
    end = time.time() + 240
    done = False
    while time.time() < end:
        if status.exists():
            try:
                s = json.loads(status.read_text())
            except ValueError:
                s = {}
            if s.get("items") and all(i["state"] not in ("PENDING",) and not i["state"].startswith("RUNNING")
                                      for i in s["items"]):
                if "runner_exit" in (root / "queue" / "events.log").read_text():
                    done = True
                    break
        time.sleep(0.5)
    ev = (root / "queue" / "events.log").read_text()
    assert done, ev + (root / "queue" / "runner.log").read_text()
    s = json.loads(status.read_text())
    st = {i["name"]: i["state"] for i in s["items"]}
    assert all(v == "DONE 0" for v in st.values()), st
    end = time.time() + 60
    while time.time() < end and "bootstrap end" not in (root / "boot" / "bootstrap.log").read_text():
        time.sleep(0.5)
    boot = (root / "boot" / "bootstrap.log").read_text()
    assert "bootstrap end" in boot
    for j in ("unpack", "dl", "vllm", "tf", "eng", "ctest", "data"):
        assert (root / "boot" / "state" / j).read_text().strip() == "DONE 0", j
    assert "DRY step" in (root / "boot" / "logs" / "vllm.log").read_text()
    out = sorted(p.name for p in (root / "queue" / "out").glob("*.tgz"))
    assert len([n for n in out if n[4:6] == "q0"]) == 9
    log4 = (root / "queue" / "items" / "q04" / "log").read_text()
    assert "c_hf_ref.py" in log4 and "hf_to_ref.py" in log4 and "mx_ref" in log4 and "compare_logits.py" in log4
    log5 = (root / "queue" / "items" / "q05" / "log").read_text()
    assert "b_experts_run.sh dspark" in log5 and "--rows-per-stream 8" in log5
    log6 = (root / "queue" / "items" / "q06" / "log").read_text()
    assert "c_seq.sh" in log6 and "--pair native:single,bf16act:single" in log6 and "--hf hf=" in log6
    # start.sh again: idempotent (the runner and the bootstrap ended; DONE jobs are skipped)
    r = subprocess.run(["bash", str(root / "eng/tools/queue/start.sh")], capture_output=True, text=True, env=env,
                       timeout=60)
    assert r.returncode == 0


def test_pull_with_fake_vm(tmp_path):
    remote = tmp_path / "remote"
    (remote / "out").mkdir(parents=True)
    (remote / "out" / "001_q01_DONE.tgz").write_text("a")
    (remote / "out" / "002_q02_FAILED.tgz").write_text("b")
    (remote / "STATUS.json").write_text("{}")
    (remote / "events.log").write_text("e")
    calls = tmp_path / "calls.txt"
    vm = tmp_path / "vm.sh"
    vm.write_text("#!/bin/bash\necho \"$1 $2\" >> %s\n"
                  "case $1 in sh) echo 'Using something'; ls %s/out;;\n"
                  " down) cp \"%s/${2#/content/mx/queue/}\" \"$3\";; esac\n" % (calls, remote, remote))
    vm.chmod(stat.S_IRWXU)
    local = tmp_path / "local"
    env = dict(os.environ, VM_HELPER=str(vm), PULL_TIMEOUT="30")
    r = subprocess.run(["bash", str(QUEUE / "pull.sh"), str(local)], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(p.name for p in local.glob("*.tgz")) == ["001_q01_DONE.tgz", "002_q02_FAILED.tgz"]
    assert (local / "STATUS.json").exists() and "2 new" in r.stdout
    (remote / "out" / "003_q03_DONE.tgz").write_text("c")
    r = subprocess.run(["bash", str(QUEUE / "pull.sh"), str(local)], capture_output=True, text=True, env=env, timeout=60)
    assert "1 new" in r.stdout
    assert calls.read_text().count("down /content/mx/queue/out/001_q01_DONE.tgz") == 1
    # a second pull while the lock is held
    (local / ".pull.lock").mkdir()
    r = subprocess.run(["bash", str(QUEUE / "pull.sh"), str(local)], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 1 and "another pull" in r.stdout
