"""Tests of baselines/record_versions.py. torch and nvidia-smi are replaced by fakes."""
import json
import os
import runpy
import subprocess
import sys
import types

import pytest

import record_versions as rv
from conftest import BASELINES


def fake_dist(tmp_path, name, version, direct_url=None):
    d = tmp_path / ("%s-%s.dist-info" % (name, version))
    d.mkdir()
    (d / "METADATA").write_text("Metadata-Version: 2.1\nName: %s\nVersion: %s\n" % (name, version))
    if direct_url is not None:
        (d / "direct_url.json").write_text(direct_url)


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A directory on sys.path that holds fake installed distributions."""
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


def fake_torch(cuda=True, raises=None):
    t = types.ModuleType("torch")
    t.version = types.SimpleNamespace(cuda="12.8")

    def is_available():
        if raises:
            raise raises
        return cuda

    t.cuda = types.SimpleNamespace(is_available=is_available, get_device_name=lambda i: "GPU %d" % i,
                                   get_device_capability=lambda i: (12, 0))
    return t


def run(monkeypatch, capsys, argv, torch=None, smi="GPU, 1.0, 96 GiB\n", smi_error=None):
    monkeypatch.setattr(sys, "argv", ["record_versions.py"] + argv)
    if torch is None:
        monkeypatch.setitem(sys.modules, "torch", None)  # "import torch" raises ImportError
    else:
        monkeypatch.setitem(sys.modules, "torch", torch)

    real = subprocess.run

    def fake_run(cmd, **kw):
        if cmd[0] != "nvidia-smi":  # platform.platform() can run uname
            return real(cmd, **kw)
        if smi_error:
            raise smi_error
        return subprocess.CompletedProcess(cmd, 0, smi, "")

    monkeypatch.setattr(rv.subprocess, "run", fake_run)
    rc = rv.main()
    cap = capsys.readouterr()
    return rc, (json.loads(cap.out) if cap.out else None), cap.err


def test_release():
    assert rv.release("0.35.0rc1.dev12") == (0, 35)
    assert rv.release("2.9.0+cu128") == (2, 9)
    assert rv.release("1") == (1,)
    assert rv.release("") == () and rv.release(None) == () and rv.release("dev") == ()
    assert rv.release("0.35.0rc1") >= rv.release("0.35.0")
    assert rv.release("0.34.9") < rv.release("0.35.0")


def test_release_parts_of_different_length_are_equal():
    assert rv.release("0.11") >= rv.release("0.11.0")
    assert rv.release("0.11") == rv.release("0.11.0.0")
    assert rv.release("0.0") == ()


def test_dist_info(site):
    fake_dist(site, "fakevcs", "1.2.3", json.dumps({"url": "https://example.invalid/r.git",
                                                     "vcs_info": {"commit_id": "abc", "requested_revision": "v1"}}))
    fake_dist(site, "fakelocal", "0.1", json.dumps({"url": "file:///x"}))
    fake_dist(site, "fakebad", "0.2", "{")
    fake_dist(site, "fakeplain", "0.3")
    assert rv.dist_info("fakevcs") == {"version": "1.2.3", "direct_url": "https://example.invalid/r.git",
                                       "commit_id": "abc", "requested_revision": "v1"}
    assert rv.dist_info("fakelocal") == {"version": "0.1", "direct_url": "file:///x", "commit_id": None,
                                         "requested_revision": None}
    assert rv.dist_info("fakebad") == {"version": "0.2"}
    assert rv.dist_info("fakeplain") == {"version": "0.3"}
    assert rv.dist_info("surely-not-installed-pkg-x") is None


def test_main_usage(monkeypatch, capsys):
    rc, out, err = run(monkeypatch, capsys, [])
    assert rc == 2 and out is None and "usage: record_versions.py" in err


def test_main_min_check_and_extras(site, monkeypatch, capsys):
    fake_dist(site, "fakemain", "0.35.0rc1.dev12")
    fake_dist(site, "fakeextra", "4.0")
    rc, out, _ = run(monkeypatch, capsys, ["fakemain", "--min", "0.35.0", "fakeextra", "notthere-x"])
    assert rc == 0
    assert out["check"] == "fakemain 0.35.0rc1.dev12 >= minimum 0.35.0 (release part compared)"
    assert out["packages"] == {"fakemain": {"version": "0.35.0rc1.dev12"}, "fakeextra": {"version": "4.0"},
                               "notthere-x": None}
    assert out["python"] == sys.version.split()[0] and out["executable"] == sys.executable and out["platform"]
    assert out["torch_error"].startswith(("ImportError", "ModuleNotFoundError"))
    assert out["nvidia_smi"] == "GPU, 1.0, 96 GiB"
    rc, out, _ = run(monkeypatch, capsys, ["fakemain", "--min", "0.35.1"])
    assert rc == 3 and out["check"] == "fakemain 0.35.0rc1.dev12 < minimum 0.35.1 (release part compared)"
    rc, out, _ = run(monkeypatch, capsys, ["fakemain"])
    assert rc == 0 and "check" not in out


def test_main_missing_main_package(monkeypatch, capsys):
    rc, out, _ = run(monkeypatch, capsys, ["notthere-x", "--min", "1.0"], smi_error=OSError("no smi"))
    assert rc == 3 and out["check"] == "notthere-x is not installed"
    assert out["nvidia_smi"] == "unavailable: no smi"


def test_main_torch(site, monkeypatch, capsys):
    fake_dist(site, "fakemain", "1.0.0")
    _, out, _ = run(monkeypatch, capsys, ["fakemain"], torch=fake_torch(cuda=True))
    assert (out["torch_cuda"], out["cuda_available"], out["gpu"], out["capability"]) == ("12.8", True, "GPU 0", [12, 0])
    assert "torch_error" not in out
    _, out, _ = run(monkeypatch, capsys, ["fakemain"], torch=fake_torch(cuda=False))
    assert out["cuda_available"] is False and "gpu" not in out
    _, out, _ = run(monkeypatch, capsys, ["fakemain"], torch=fake_torch(raises=RuntimeError("driver too old")),
                    smi_error=subprocess.TimeoutExpired("nvidia-smi", 20))
    assert out["torch_error"] == "RuntimeError: driver too old"
    assert out["nvidia_smi"].startswith("unavailable: ")


def test_script_entry_point(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["record_versions.py"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(os.path.join(str(BASELINES), "record_versions.py"), run_name="__main__")
    assert e.value.code == 2
    assert "usage:" in capsys.readouterr().err
