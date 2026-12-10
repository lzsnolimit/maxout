"""Tests of probes/summarize.py, probes/p_storage.py and probes/lib_torch.py (torch is a fake module)."""
import importlib
import json
import os
import runpy
import subprocess
import sys
import types

import pytest

import p_storage
import summarize
from conftest import PROBES


def jsonl(capsys):
    return [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.strip()]


# ---------------------------------------------------------------------------
# summarize.py
# ---------------------------------------------------------------------------

def write_lines(path, objs):
    path.write_text("\n".join(o if isinstance(o, str) else json.dumps(o) for o in objs) + "\n", encoding="utf-8")


def test_summarize_table(tmp_path, monkeypatch, capsys):
    res = tmp_path / "run1"
    res.mkdir()
    write_lines(res / "p_mem_bw.jsonl", [
        {"probe": "mem_bw", "result": "read", "median": 1612.3456, "min": 1600.0, "max": 1620.5, "unit": "GB/s",
         "sm_clock_mhz": 2400},
        {"probe": "mem_bw", "result": "write", "median": 900, "min": 890, "max": 910, "unit": "GB/s",
         "sm_clock_mhz_after": 2380.25},
        {"probe": "mem_bw", "result": "copy", "median": 0.000123456, "min": 1, "max": 2},
        "",
        "not json at all",
        "[1, 2]",
        {"probe": "build", "result": "ok"},
        {"probe": "mem_bw", "result": "error", "msg": "x"},
    ])
    write_lines(res / "p_clock.jsonl", [
        {"probe": "clock", "result": "device", "name": "GPU X", "sms": 188, "state": "busy", "list": [1]},
        {"probe": "clock", "result": "device", "name": "GPU X again"},
        {"probe": "clock", "result": "sustain_sample", "mhz": 2000},
        {"probe": "clock", "result": "peak", "tflops": 1.5, "unit": "TFLOPS", "pre": {"a": 1},
         "note": "n", "mhz_series": [1, 2], "flag": True},
        {"probe": "run_all", "name": "p_clock", "status": "ok", "rc": 0, "seconds": 12.5,
         "gpu_before": "1, 2", "gpu_after": "3, 4", "why": ""},
        {"probe": "run_all", "name": "p_tc", "status": "skipped", "why": "no fp4"},
    ])
    (res / "other.txt").write_text("ignored")
    monkeypatch.setattr(sys, "argv", ["summarize.py", str(res)])
    summarize.main()
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "# Probe summary: run1"
    i = out.index("| file | result | median | min | max | unit | SM MHz |")
    assert out[i + 1] == "|---|---|---|---|---|---|---|"
    assert out[i + 2:i + 5] == [
        "| p_mem_bw | read | 1612 | 1600 | 1620 | GB/s | 2400 |",  # floats are %.4g, files are sorted
        "| p_mem_bw | write | 900 | 890 | 910 | GB/s | 2380 |",
        "| p_mem_bw | copy | 0.0001235 | 1 | 2 |  |  |",
    ]
    s = out.index("## Single values")
    singles = out[s + 2:out.index("## Run status (GPU load before and after each probe)") - 1]
    assert singles == ["- p_clock / device: name=GPU X, sms=188",   # state and lists are left out
                       "- p_clock / peak: tflops=1.5, flag=True"]   # SKIP_KEYS and dicts are left out
    assert "- p_clock: ok rc=0 12.5 s; before [1, 2] after [3, 4] " in out
    assert "- p_tc: skipped rc=  s; before [] after [] no fp4" in out
    bad = out[out.index("## Lines not used") + 2:]
    assert bad == ["- p_mem_bw:5: not json at all",
                   "- p_mem_bw:8: probe error: " + json.dumps({"probe": "mem_bw", "result": "error", "msg": "x"})]


def test_summarize_default_dir_without_bad_lines(tmp_path, monkeypatch, capsys):
    write_lines(tmp_path / "a.jsonl", [{"result": "x", "median": 1.0}])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["summarize.py"])
    summarize.main()
    out = capsys.readouterr().out
    assert "# Probe summary: %s" % tmp_path.name in out
    assert "| a | x | 1 | None | None |  |  |" in out
    assert "## Lines not used" not in out


def test_summarize_entry_point(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["summarize.py", str(tmp_path)])
    runpy.run_path(os.path.join(str(PROBES), "summarize.py"), run_name="__main__")
    assert capsys.readouterr().out.startswith("# Probe summary: ")


# ---------------------------------------------------------------------------
# p_storage.py
# ---------------------------------------------------------------------------

def test_storage_small_file(tmp_path, monkeypatch, capsys):
    d = tmp_path / "disk"
    monkeypatch.setenv("PROBE_STORAGE_GIB", "0.0009765625")  # 1 MiB
    monkeypatch.setenv("PROBE_STORAGE_REPS", "3")
    monkeypatch.setattr(sys, "argv", ["p_storage.py", str(d)])
    assert p_storage.main() == 0
    lines = jsonl(capsys)
    assert [o["result"] for o in lines] == ["disk", "seq_write", "seq_read_cold", "seq_read_warm"]
    assert all(o["probe"] == "storage" for o in lines)
    disk = lines[0]
    assert disk["directory"] == str(d) and disk["file_bytes"] == 1 << 20 and disk["free_gib"] > 0
    assert "findmnt" in disk and "df" in disk
    for o in lines[1:]:
        assert o["file_bytes"] == 1 << 20 and o["unit"] == "GB/s" and o["reps"] == 3
        assert 0 < o["min"] <= o["median"] <= o["max"]
    assert lines[1]["gbps_before_fsync"] >= lines[1]["min"]
    assert isinstance(lines[2]["cache_dropped"], bool)
    assert os.listdir(d) == []  # the test file is deleted


def test_storage_helpers(tmp_path, monkeypatch):
    path = str(tmp_path / "f")
    block = os.urandom(p_storage.CHUNK)
    size = p_storage.CHUNK + 12345  # more than one chunk
    w_all, w_nosync = p_storage.write_file(path, size, block)
    assert os.path.getsize(path) == size and w_all > 0 and w_nosync > 0
    gbps, n = p_storage.read_file(path)
    assert n == size and gbps > 0
    with open(path, "rb") as f:
        assert f.read(100) == block[:100]
    assert p_storage.stats([1.0, 3.0, 2.0]) == {"min": 1.0, "median": 2.0, "max": 3.0, "unit": "GB/s", "reps": 3}
    assert p_storage.sh("echo hi") == "hi"
    monkeypatch.setattr(p_storage.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no sh")))
    assert p_storage.sh("x") == "error: no sh"


def test_storage_drop_caches(tmp_path, monkeypatch):
    path = str(tmp_path / "f")
    open(path, "wb").close()
    calls = []
    monkeypatch.setattr(os, "posix_fadvise", lambda *a: calls.append(a), raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    written = []

    class F:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def write(self, s):
            written.append(s)

    monkeypatch.setattr(p_storage, "open", lambda p, m: (calls.append(p), F())[1], raising=False)
    assert p_storage.drop_caches(path) is True
    assert calls[0][1:] == (0, 0, 4) and calls[1] == "/proc/sys/vm/drop_caches" and written == ["3\n"]

    def no_proc(p, m):
        raise PermissionError(p)

    monkeypatch.setattr(p_storage, "open", no_proc, raising=False)
    monkeypatch.delattr(os, "posix_fadvise", raising=False)  # macOS: no posix_fadvise
    assert p_storage.drop_caches(path) is False


def test_storage_not_enough_space(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(p_storage.os, "statvfs", lambda d: types.SimpleNamespace(f_bavail=10, f_frsize=4096))
    monkeypatch.setenv("PROBE_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("PROBE_STORAGE_GIB", "1")
    monkeypatch.setattr(sys, "argv", ["p_storage.py"])
    assert p_storage.main() == 2
    lines = jsonl(capsys)
    assert lines[0]["directory"] == str(tmp_path) and lines[0]["file_bytes"] == 1 << 30
    assert lines[1]["result"] == "error" and lines[1]["msg"] == "not enough free space for the test file"


def test_storage_short_read_and_remove_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PROBE_STORAGE_GIB", "0.0009765625")
    monkeypatch.setenv("PROBE_STORAGE_REPS", "1")
    monkeypatch.setattr(sys, "argv", ["p_storage.py", str(tmp_path)])
    monkeypatch.setattr(p_storage, "read_file", lambda path: (1.0, 10))

    def no_remove(p):
        raise OSError("busy")

    monkeypatch.setattr(p_storage.os, "remove", no_remove)
    assert p_storage.main() == 0
    lines = jsonl(capsys)
    err = [o for o in lines if o["result"] == "error"]
    assert err == [{"probe": "storage", "result": "error", "msg": "read size differs from written size",
                    "read": 10, "written": 1 << 20}]
    assert (tmp_path / "probe_storage.tmp").exists()  # remove failed and was ignored


def test_storage_entry_point(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PROBE_STORAGE_GIB", "0.0009765625")
    monkeypatch.setenv("PROBE_STORAGE_REPS", "1")
    monkeypatch.setattr(sys, "argv", ["p_storage.py", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(os.path.join(str(PROBES), "p_storage.py"), run_name="__main__")
    assert e.value.code == 0
    assert len(jsonl(capsys)) == 4


# ---------------------------------------------------------------------------
# lib_torch.py with a fake torch
# ---------------------------------------------------------------------------

STEP = 1.0 / 1024  # seconds of one fake GPU operation (a power of two: exact float sums)


class Clock:
    def __init__(self):
        self.t = 0.0
        self.ops = 0

    def perf_counter(self):
        return self.t

    def tick(self):
        self.t += STEP
        self.ops += 1


class Tensor:
    def __init__(self, clock, shape, dtype):
        self.clock, self.shape, self.dtype = clock, shape, dtype

    def __mul__(self, other):
        return self

    def to(self, dt):
        return Tensor(self.clock, self.shape, dt)

    def sum(self):
        self.clock.tick()

    def copy_(self, x):
        self.clock.tick()

    def fill_(self, v):
        self.clock.tick()


def make_torch(clock, cuda=True):
    t = types.ModuleType("torch")
    t.__version__ = "9.9.9"
    t.version = types.SimpleNamespace(cuda="13.0")
    t.bfloat16, t.float16, t.float32, t.uint8 = "bf16", "f16", "f32", "u8"
    t.syncs = []
    t.cuda = types.SimpleNamespace(is_available=lambda: cuda, get_device_name=lambda i: "Fake GPU",
                                   get_device_capability=lambda i: (12, 0), synchronize=lambda: t.syncs.append(1),
                                   empty_cache=lambda: None)
    t.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(version=lambda: 91000))

    def new(*shape, device=None, dtype=None):
        assert device == "cuda"
        return Tensor(clock, shape, dtype)

    t.randn = t.ones = t.empty = new
    t.empty_like = lambda x: Tensor(clock, x.shape, x.dtype)
    t.count_nonzero = lambda x: clock.tick()
    t.matmul = lambda a, b, out=None: clock.tick()
    return t


@pytest.fixture
def lib_torch(monkeypatch):
    clock = Clock()
    torch = make_torch(clock)
    monkeypatch.setitem(sys.modules, "torch", torch)
    sys.modules.pop("lib_torch", None)
    mod = importlib.import_module("lib_torch")
    monkeypatch.setattr(mod, "time", types.SimpleNamespace(perf_counter=clock.perf_counter))
    smi_calls = []

    def fake_run(cmd, **kw):
        smi_calls.append(cmd)
        out = "50, 1000, 60, 300.5\n" if "utilization.gpu" in cmd[1] else "2400, 2400\n"
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(mod, "subprocess", types.SimpleNamespace(run=fake_run))
    mod.clock, mod.faketorch, mod.smi_calls = clock, torch, smi_calls
    yield mod
    sys.modules.pop("lib_torch", None)


def test_lib_torch_smi(lib_torch, monkeypatch):
    assert lib_torch.smi() == {"fields": "utilization.gpu,memory.used,temperature.gpu,power.draw",
                               "csv": "50, 1000, 60, 300.5", "clocks_sm_graphics_mhz": "2400, 2400"}
    outs = iter(["1, 2, 3, 4\n", ""])
    monkeypatch.setattr(lib_torch, "subprocess", types.SimpleNamespace(
        run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, next(outs), "")))
    assert lib_torch.smi()["clocks_sm_graphics_mhz"] == "na"

    def missing(cmd, **kw):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(lib_torch, "subprocess", types.SimpleNamespace(run=missing))
    assert lib_torch.smi() == {"error": "nvidia-smi"}


def test_lib_torch_measure_inner_and_times(lib_torch, monkeypatch):
    monkeypatch.setenv("PROBE_WARM_MS", "10")
    clock = lib_torch.clock
    ts, inner = lib_torch.measure(clock.tick, 3)
    assert inner == int(0.1 / STEP) == 102          # one call takes STEP: inner = target_s / one
    assert ts == [inner * STEP] * 3                   # each repeat runs fn 'inner' times
    # 2 probe calls + warm (2 rounds of 8 matmuls: 16 ops reach 10 ms) + inner warm calls + reps * inner
    assert clock.ops == 2 + 16 + inner + 3 * inner
    slow = lambda: setattr(clock, "t", clock.t + 1.0)  # noqa: E731
    assert lib_torch.measure(slow, 1)[1] == 1         # at least one inner call
    monkeypatch.setenv("PROBE_WARM_MS", "0")
    clock.t += 1.0
    fast = lambda: None  # noqa: E731
    assert lib_torch.measure(fast, 1)[1] == 100000    # zero time: capped
    assert lib_torch.stats([3.0, 1.0, 2.0], "TFLOPS") == {"min": 1.0, "median": 2.0, "max": 3.0,
                                                         "unit": "TFLOPS", "reps": 3}


def test_lib_torch_main_rates(lib_torch, monkeypatch, capsys):
    monkeypatch.setenv("PROBE_REPS", "2")
    monkeypatch.setenv("PROBE_WARM_MS", "0")
    monkeypatch.setenv("PROBE_BUF_GIB", "0.001")
    monkeypatch.setenv("PROBE_GEMM_K", "64,128")
    monkeypatch.setenv("PROBE_GEMM_M", "1,8")
    assert lib_torch.main() == 0
    out = jsonl(capsys)
    names = [o["result"] for o in out]
    gemms = ["gemm_%s_m%d_k%d" % (d, m, k) for d in ("bf16", "f16") for k in (64, 128) for m in (1, 8)]
    assert names == (["device", "read_sum_f32", "read_count_nonzero_u8", "copy_f32", "write_fill_f32"] + gemms
                     + ["peak_gemm_bf16", "peak_gemm_f16"])
    assert all(o["probe"] == "torch" for o in out)
    dev = out[0]
    assert (dev["name"], dev["torch"], dev["torch_cuda"], dev["capability"], dev["cudnn"]) == (
        "Fake GPU", "9.9.9", "13.0", [12, 0], 91000)
    assert dev["state"]["csv"] == "50, 1000, 60, 300.5"
    nbytes = int(0.001 * (1 << 30)) // 4 * 4
    for o in out[1:5]:
        assert o["inner"] == 102 and o["bytes_per_call"] == nbytes and o["reps"] == 2 and o["unit"] == "GB/s"
        # one call takes STEP seconds: GB/s = bytes / STEP / 1e9
        assert o["median"] == pytest.approx(nbytes / STEP / 1e9)
        assert o["pre"]["csv"] and o["post"]["csv"]
    copy = out[3]
    assert copy["bus_gbps_median"] == pytest.approx(2 * copy["median"])
    assert "bus_gbps_median" not in out[1]
    for o in out[5:5 + len(gemms)]:
        m, k = o["m"], o["k"]
        assert o["n"] == k and o["flop_per_call"] == 2.0 * m * k * k
        assert o["median"] == pytest.approx(2.0 * m * k * k / STEP / 1e12) and o["unit"] == "TFLOPS"
        assert o["ms_per_call"] == pytest.approx(STEP * 1e3)
    peak = {o["result"]: o for o in out[-2:]}
    for d in ("bf16", "f16"):
        p = peak["peak_gemm_%s" % d]
        assert p["at"] == "m8_k128" and p["unit"] == "TFLOPS"
        assert p["tflops_median_best"] == pytest.approx(2.0 * 8 * 128 * 128 / STEP / 1e12)


def test_lib_torch_no_cuda_and_entry_point(monkeypatch, capsys):
    torch = make_torch(Clock(), cuda=False)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(sys, "argv", ["lib_torch.py"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(os.path.join(str(PROBES), "lib_torch.py"), run_name="__main__")
    assert e.value.code == 2
    assert jsonl(capsys) == [{"probe": "torch", "result": "error", "msg": "CUDA is not available in this PyTorch"}]
