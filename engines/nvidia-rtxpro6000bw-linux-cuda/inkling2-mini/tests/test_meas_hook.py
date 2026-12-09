"""Unit tests of tools/meas/hook/s4_hook.py and tools/meas/hook/sitecustomize.py with fake torch and fake vLLM
model modules (no vLLM, no card)."""
import importlib.machinery
import itertools
import json
import os
import pickle
import runpy
import sys
import time
import types

import numpy as np
import pytest

import test_meas_fakes as fk

HOOK_FILE = fk.HOOK / "s4_hook.py"
SITE_FILE = fk.HOOK / "sitecustomize.py"
MOE = "vllm.models.inkling2.nvidia.moe"
MODEL = "vllm.models.inkling2.nvidia.model"
COUNT = itertools.count()


@pytest.fixture
def torch(monkeypatch):
    t = fk.make_torch()
    monkeypatch.setitem(sys.modules, "torch", t)
    return t


@pytest.fixture
def hook(torch, monkeypatch, tmp_path):
    """factory: hook(mode, run=None) -> a new s4_hook module with S4_MEAS_DIR = tmp_path/meas."""
    def make(mode, run=None, out=None):
        monkeypatch.setenv("S4_MEAS_DIR", str(out or tmp_path / "meas"))
        monkeypatch.setenv("S4_MODE", mode)
        if run is None:
            monkeypatch.delenv("S4_RUN", raising=False)
        else:
            monkeypatch.setenv("S4_RUN", run)
        mod = fk.load(HOOK_FILE, "s4_hook_t%d" % next(COUNT))
        mod.threads = []
        mod.threading = types.SimpleNamespace(Thread=lambda target, daemon: types.SimpleNamespace(
            start=lambda: mod.threads.append((target, daemon))))
        os.makedirs(mod.OUT, exist_ok=True)
        return mod
    return make


# ---------------------------------------------------------------------------
# fake vLLM modules
# ---------------------------------------------------------------------------

def fake_moe_module():
    mod = types.ModuleType(MOE)
    mod.tiles = None             # tile list that the next route call returns (None: route is not called)
    mod.plan_kw = False          # pass the plan as keyword argument
    mod.max_ctas = 4

    class Inkling2Experts:
        def __init__(self, sm100=False):
            self.sm100, self.sm120, self.humming_nvfp4 = sm100, True, True

        def forward(self, x):
            return x

    class HummingExperts:
        def __call__(self, x):
            return ("humming", x)

    def bmm_sm120(act, act_scale, row_scale, weight, *a, **k):
        return ("bmm", act)

    def route(*a, **k):
        return ((None, None, None, mod.tiles), "rest")

    class Inkling2MoE:
        def __init__(self, ids, layer_id):
            self.ids = fk.FT(np.asarray(ids, dtype=np.int32))
            self.all_experts = fk.FT(np.array([0, 127], dtype=np.int32))
            self.routing_captures = [types.SimpleNamespace(layer_id=layer_id),
                                     types.SimpleNamespace(layer_id=layer_id + 100)]

        def routed_expert_ids(self, x):
            return self.ids

        def forward(self, x, *args, **kwargs):
            if mod.tiles is not None:
                plan = types.SimpleNamespace(max_ctas=mod.max_ctas)
                if mod.plan_kw:
                    mod.route(1, 2, 3, 4, 5, 6, 7, 8, plan=plan)
                else:
                    mod.route(1, 2, 3, 4, 5, 6, 7, 8, plan)
            return x

    mod.Inkling2Experts, mod.HummingExperts, mod.bmm_sm120, mod.route, mod.Inkling2MoE = (
        Inkling2Experts, HummingExperts, bmm_sm120, route, Inkling2MoE)
    return mod


def tiles(experts, max_ctas=4):
    """Tile list of the route kernel as the hook reads it: expert of each tile first, count at 2 * max_ctas."""
    t = np.full(2 * max_ctas + 1, 77, dtype=np.int32)
    t[:len(experts)] = experts
    t[2 * max_ctas] = len(experts)
    return fk.FT(t)


def fake_model_module(moes=(), hid=4):
    mod = types.ModuleType(MODEL)

    class Inkling2DecoderLayer:
        def attention(self, x):
            return x

    class Inkling2ForConditionalGeneration:
        tuple_out = False

        def __init__(self):
            self.moes = list(moes)

        def embed_input_ids(self, input_ids):
            return ("emb", input_ids)

        def forward(self, input_ids=None, positions=None, **kw):
            for m in self.moes:
                m.forward(fk.FT(np.zeros((2, hid), np.float32)), 0, 0, 0, kw.get("pass_idx", 0))
            T = positions.shape[0]
            h = fk.FT(np.tile(np.arange(T, dtype=np.float32)[:, None] + 1.0, (1, hid)), fk.BF16)
            return (h, "aux") if self.tuple_out else h

        def compute_logits(self, h):
            v = np.arange(70, dtype=np.float32)[None] * float(h.float().numpy()[0, 0])
            return fk.FT(v)

    mod.Inkling2DecoderLayer, mod.Inkling2ForConditionalGeneration = Inkling2DecoderLayer, Inkling2ForConditionalGeneration
    return mod


# ---------------------------------------------------------------------------
# patch_moe
# ---------------------------------------------------------------------------

def test_moe_counters_and_bf16act(hook, torch):
    h = hook("experts,bf16act")
    m = fake_moe_module()
    h.patch_moe(m)
    e = m.Inkling2Experts()
    assert (e.sm120, e.humming_nvfp4) == (False, False) and h.C["experts_forced_bf16act"] == 1
    with pytest.raises(AssertionError, match="bf16act: not for sm100"):
        m.Inkling2Experts(sm100=True)
    w8, w4 = fk.FT(np.zeros(2, np.float32), torch.float8_e4m3fn), fk.FT(np.zeros(2, np.uint8))
    assert m.bmm_sm120("a", 1, 2, w8) == ("bmm", "a") and m.bmm_sm120("b", 1, 2, w4, 9, k=1) == ("bmm", "b")
    assert (h.C["bmm_sm120_mxfp8"], h.C["bmm_sm120_nvfp4"]) == (1, 1)
    assert m.HummingExperts()(5) == ("humming", 5) and h.C["humming_calls"] == 1
    h2 = hook("experts")
    m2 = fake_moe_module()
    h2.patch_moe(m2)
    assert m2.Inkling2Experts().sm120 is True and h2.C["experts_native"] == 1


def start_round(h):
    h.S["cur"] = {"apps": [], "ph": {}}


def test_moe_distinct_experts_and_route_check(hook):
    h = hook("experts")
    m = fake_moe_module()
    h.patch_moe(m)
    x = fk.FT(np.zeros((2, 4), np.float32))
    ids = [[3, 5, 7, 9, 11, 13, 15, 17], [3, 5, 7, 9, 20, 21, 22, 23]]          # 12 distinct experts
    moe = m.Inkling2MoE(ids, layer_id=6)
    # no round open, or the round is done, or mode off: no record
    assert moe.forward(x) is x and h.C["moe_forward"] == 1
    start_round(h)
    h.S["cur"]["done"] = True
    moe.forward(x)
    h.S["cur"] = {"apps": [], "ph": {}}
    h.RUN.discard("experts")
    moe.forward(x)
    assert h.S["cur"]["apps"] == [] and h.C["moe_forward"] == 3
    h.RUN.add("experts")
    # the route tile list names the same expert set (plan as positional argument): no mismatch
    m.max_ctas = 12
    m.tiles = tiles(sorted({e for row in ids for e in row}), max_ctas=12)     # count 12 at index 24
    moe.forward(x, pass_idx=1)
    app = h.S["cur"]["apps"][-1]
    assert app[0] == 106 and int(app[2]) == 12 and int(app[3]) == 12
    assert np.array_equal(app[1].numpy(), np.asarray(ids)) and (h.C["routecheck_apps"], h.C["routecheck_mismatch"]) == (1, 0)


def test_moe_route_check_mismatch_and_not_run(hook):
    h = hook("experts")
    m = fake_moe_module()
    h.patch_moe(m)
    x = fk.FT(np.zeros((1, 4), np.float32))
    moe = m.Inkling2MoE([[0, 1, 2, 3, 4, 5, 6, 7]], layer_id=2)
    start_round(h)
    # the tile list names experts 0-6 only (plan as keyword): one mismatch, route count 7
    m.tiles, m.plan_kw = tiles([0, 1, 2, 3, 4, 5, 6]), True                   # max_ctas 4: count 7 at index 8
    moe.forward(x, 0, 0, 0, 1)                                                 # pass_idx as 4th positional argument
    app = h.S["cur"]["apps"][-1]
    assert app[0] == 102 and (int(app[2]), int(app[3])) == (8, 7)
    assert (h.C["routecheck_apps"], h.C["routecheck_mismatch"]) == (1, 1)
    # route not called in this application: route count -1, no check
    m.tiles = None
    moe.forward(x)
    app = h.S["cur"]["apps"][-1]
    assert int(app[3]) == -1 and app[0] == 2 and h.C["routecheck_apps"] == 1
    # more than 256 rows: the ids are not kept
    many = m.Inkling2MoE(np.tile(np.arange(8), (257, 1)), layer_id=3)
    many.forward(x)
    assert h.S["cur"]["apps"][-1][1] is None and int(h.S["cur"]["apps"][-1][2]) == 8


def test_moe_profile_wrappers(hook, torch):
    h = hook("experts,profile", run="experts,profile")
    m = fake_moe_module()
    h.patch_moe(m)
    start_round(h)
    x = fk.FT(np.zeros((1, 4), np.float32))
    m.tiles = tiles(list(range(8)))                                            # count 8 at index 8
    moe = m.Inkling2MoE([[0, 1, 2, 3, 4, 5, 6, 7]], layer_id=0)
    moe.forward(x)
    assert m.Inkling2Experts().forward(x) is x
    ph = h.S["cur"]["ph"]
    assert set(ph) == {"router", "moe_total", "experts"} and all(v >= 0 for v in ph.values())
    assert torch.calls["synchronize"] == 6 and h.C["routecheck_mismatch"] == 0
    # profile not in the active modes: no synchronize
    h.RUN.discard("profile")
    moe.forward(x)
    assert torch.calls["synchronize"] == 6


# ---------------------------------------------------------------------------
# patch_model and _flush
# ---------------------------------------------------------------------------

def test_model_rounds_records_and_flush(hook, monkeypatch):
    h = hook("experts")
    mm = fake_moe_module()
    h.patch_moe(mm)
    moes = [mm.Inkling2MoE([[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 9]], layer_id=i) for i in (0, 6, 42)]
    md = fake_model_module(moes)
    h.patch_model(md)
    model = md.Inkling2ForConditionalGeneration()
    ids = fk.FT(np.array([11, 12], np.int64))
    out = model.forward(ids, fk.FT(np.array([40, 41], np.int64)))
    assert out.shape == (2, 4) and len(h.threads) == 1 and h.threads[0][1] is True
    cur = h.S["cur"]
    assert cur["round"] == 0 and cur["T"] == 2 and cur["done"] and cur["t1"] >= cur["t0"]
    assert cur["visit"].tolist() == [0, 6, 42] and cur["visit"].dtype == np.int16
    assert cur["distinct"].tolist() == [9, 9, 9] and cur["route_distinct"].tolist() == [-1, -1, -1]
    assert cur["ids"].dtype == np.uint8 and cur["ids"].shape == (3, 2, 8) and cur["pos"].tolist() == [40, 41]
    assert "apps" not in cur and h.C["model_forward"] == 1
    # second round: input ids from embed_input_ids, more than 4096 positions, no MoE application
    model.moes = []
    assert model.embed_input_ids(ids) == ("emb", ids)
    model.forward(positions=fk.FT(np.arange(5000)))
    assert h.S["buf"][0] is cur and cur["gap_to_next"] >= 0 and len(h.threads) == 1
    c2 = h.S["cur"]
    assert c2["round"] == 1 and c2["pos_first_last"] == (0, 4999) and "visit" not in c2 and "pos" not in c2
    # flush: the buffer goes to a pickle file; the open record only when it is done and older than 1 s
    h._flush()
    files = sorted(os.listdir(h.OUT))
    pk = [f for f in files if f.startswith("exp_")]
    assert pk == ["exp_%d_000001.pkl" % os.getpid()] and not [f for f in files if f.endswith(".tmp")]
    with open(os.path.join(h.OUT, pk[0]), "rb") as f:
        recs = pickle.load(f)
    assert [r["round"] for r in recs] == [0] and h.S["cur"] is c2
    c2["t1"] -= 5.0
    h._flush()
    with open(os.path.join(h.OUT, "exp_%d_000002.pkl" % os.getpid()), "rb") as f:
        assert [r["round"] for r in pickle.load(f)] == [1]
    assert h.S["cur"] is None
    h._flush()                                       # nothing to write: no third file
    assert not os.path.exists(os.path.join(h.OUT, "exp_%d_000003.pkl" % os.getpid()))
    with open(os.path.join(h.OUT, "counters_%d.json" % os.getpid())) as f:
        c = json.load(f)
    assert (c["model_forward"], c["moe_forward"], c["round"], c["modes"], c["run"]) == (2, 3, 1, ["experts"], ["experts"])
    assert c["routecheck_apps"] == 0 and c["routecheck_mismatch"] == 0
    # a round with more than 256 rows: distinct counts are kept, the expert ids are not
    model.moes = [mm.Inkling2MoE(np.tile(np.arange(8), (300, 1)), layer_id=0)]
    model.forward(ids, fk.FT(np.arange(2)))
    assert h.S["cur"]["distinct"].tolist() == [8] and "ids" not in h.S["cur"]


def test_model_hidden_file_and_small_record(hook, torch, monkeypatch):
    h = hook("hidden,profile", run="hidden,profile")
    md = fake_model_module(hid=4)
    h.patch_model(md)
    model = md.Inkling2ForConditionalGeneration()
    T = 33
    model.forward(fk.FT(np.arange(T) + 100), fk.FT(np.arange(T) + 7))
    path = os.path.join(h.OUT, "h_%d_%07d.npz" % (os.getpid(), 0))
    z = np.load(path)
    assert z["ids"].tolist() == list(range(100, 100 + T)) and z["pos"].tolist() == list(range(7, 7 + T))
    want = np.tile(np.arange(T, dtype=np.float32)[:, None] + 1.0, (1, 4))
    assert np.array_equal(z["hidden_bf16_bits"], fk.bf16_to_bits(want))
    assert np.array_equal(z["last_logits"], np.arange(70, dtype=np.float32) * T)
    assert z["last_top_idx"].tolist() == list(range(69, 5, -1)) and z["last_top_idx"].dtype == np.int32
    assert z["last_top_val"][0] == 69.0 * T and float(z["t0"]) == h.S["cur"]["t0"]
    assert not [f for f in os.listdir(h.OUT) if "tmp" in f]
    ph = h.S["cur"]["ph"]
    assert set(ph) == {"model_forward", "unembed"}            # unembed is timed after the model forward
    # fewer than 32 rows, tuple output, no input ids anywhere: kept in the record
    model.tuple_out = True
    model.forward(positions=fk.FT(np.arange(3)))
    c = h.S["cur"]
    assert c["hid_ids"].shape == (0,) and c["hid_pos"].tolist() == [0, 1, 2]
    assert np.array_equal(c["hidden_bf16_bits"], fk.bf16_to_bits(np.tile(np.arange(3, dtype=np.float32)[:, None] + 1, (1, 4))))
    # attention is timed while a round is open; _timed_after with no record and _timed with a done record: no timing
    h.S["cur"] = {"ph": {}}
    assert md.Inkling2DecoderLayer().attention(5) == 5 and set(h.S["cur"]["ph"]) == {"attention"}
    h.S["cur"] = None
    model.compute_logits(fk.FT(np.ones((1, 4), np.float32)))
    h.S["cur"] = {"done": True, "ph": {}}
    assert md.Inkling2DecoderLayer().attention(6) == 6 and h.S["cur"]["ph"] == {}


def test_run_modes_file_and_flusher(hook, monkeypatch):
    h = hook("experts,profile", run="experts")
    assert h.RUN == {"experts"} and h.MODES == {"experts", "profile"}
    h._read_run_modes()                              # no file: no change
    assert h.RUN == {"experts"}
    with open(os.path.join(h.OUT, "run_modes.txt"), "w") as f:
        f.write("profile,hidden,\n")                 # hidden is not in S4_MODE: ignored
    h._read_run_modes()
    assert h.RUN == {"profile"}
    h._read_run_modes()                              # same set: no second log line
    with open(os.path.join(h.OUT, "hook_%d.log" % os.getpid())) as f:
        assert [line.split(" ", 1)[1] for line in f.read().splitlines()] == ["run modes now ['profile']"]

    class Stop(BaseException):
        pass

    calls = []

    def sleep(s):
        calls.append(s)
        if len(calls) == 3:
            raise Stop()

    def flush():
        if len(calls) == 1:
            raise OSError("disk")

    monkeypatch.setattr(h, "time", types.SimpleNamespace(sleep=sleep, time=time.time))
    monkeypatch.setattr(h, "_flush", flush)
    with pytest.raises(Stop):
        h._flusher()
    assert calls == [2.0, 2.0, 2.0]
    with open(os.path.join(h.OUT, "hook_%d.log" % os.getpid())) as f:
        assert "flush failed: OSError('disk')" in f.read()


def test_log_without_directory(hook, tmp_path):
    h = hook("experts", out=tmp_path / "meas")
    h.OUT = str(tmp_path / "missing" / "dir")
    h.log("x")                                       # OSError is ignored
    assert not (tmp_path / "missing").exists()


# ---------------------------------------------------------------------------
# install and the import finder
# ---------------------------------------------------------------------------

class Loader:
    def __init__(self, fill):
        self.fill = fill

    def exec_module(self, module):
        self.fill(module)


class SpecFinder:
    def __init__(self, specs):
        self.specs, self.asked = specs, []

    def find_spec(self, name, path=None, target=None):
        self.asked.append(name)
        return self.specs.get(name)


def test_install_patches_loaded_and_later_modules(hook, monkeypatch):
    h = hook("experts")
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    loaded = fake_model_module()
    monkeypatch.setitem(sys.modules, MODEL, loaded)
    monkeypatch.delitem(sys.modules, MOE, raising=False)
    orig_forward = loaded.Inkling2ForConditionalGeneration.forward
    h.install()
    finder = sys.meta_path[0]
    assert isinstance(finder, h._Finder) and MODEL in h._DONE
    assert loaded.Inkling2ForConditionalGeneration.forward is not orig_forward     # patched at install
    # a later import of the MoE module: the spec of the next finder, with a patching exec_module
    src = fake_moe_module()

    def fill(module):
        for k in ("Inkling2Experts", "HummingExperts", "bmm_sm120", "route", "Inkling2MoE"):
            setattr(module, k, getattr(src, k))

    nxt = SpecFinder({MOE: importlib.machinery.ModuleSpec(MOE, Loader(fill))})
    sys.meta_path[1:1] = [object(), SpecFinder({}), nxt]
    assert finder.find_spec("json.decoder") is None                       # not a hooked module
    spec = finder.find_spec(MOE)
    assert spec is not None and nxt.asked == [MOE]
    module = types.ModuleType(MOE)
    spec.loader.exec_module(module)
    module.Inkling2Experts()
    assert h.C["experts_native"] == 1
    assert finder.find_spec(MOE) is None                                  # once only
    with open(os.path.join(h.OUT, "hook_%d.log" % os.getpid())) as f:
        log = f.read()
    assert "patched loaded module %s" % MODEL in log and "patched %s (modes ['experts'])" % MOE in log


def test_finder_without_spec_and_install_off(hook, monkeypatch):
    h = hook("experts")
    monkeypatch.setattr(sys, "meta_path", [SpecFinder({MOE: importlib.machinery.ModuleSpec(MOE, None)})] + sys.meta_path)
    f = h._Finder()
    assert f.find_spec(MOE) is None and f.find_spec(MODEL) is None
    with open(os.path.join(h.OUT, "hook_%d.log" % os.getpid())) as fh:
        assert fh.read().count("no spec for") == 2
    h.OUT = ""
    n = len(sys.meta_path)
    assert h.install() is None and len(sys.meta_path) == n


# ---------------------------------------------------------------------------
# sitecustomize.py
# ---------------------------------------------------------------------------

@pytest.fixture
def site(monkeypatch, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    probe = types.SimpleNamespace(runs=[], installs=0, fail=False)
    monkeypatch.setitem(sys.modules, "sc_probe", probe)
    (other / "sitecustomize.py").write_text(
        "import sys\np = sys.modules['sc_probe']\np.runs.append((__name__, __file__))\n"
        "if p.fail:\n    raise RuntimeError('system sitecustomize failed')\n")

    def run(env, install_error=None, fail=False, with_other=True):
        probe.runs.clear()
        probe.fail = fail
        if env:
            monkeypatch.setenv("S4_MEAS_DIR", env)
        else:
            monkeypatch.delenv("S4_MEAS_DIR", raising=False)

        def install():
            probe.installs += 1
            if install_error:
                raise install_error

        monkeypatch.setitem(sys.modules, "s4_hook", types.SimpleNamespace(install=install))
        monkeypatch.setattr(sys, "path", ["", str(fk.HOOK)] + ([str(other), str(other)] if with_other else []))
        runpy.run_path(str(SITE_FILE))
        return probe
    return run


def test_sitecustomize_installs_and_runs_the_system_one(site, capsys):
    p = site("/x")
    assert p.installs == 1 and len(p.runs) == 1 and p.runs[0][0] == "sitecustomize"
    assert p.runs[0][1].endswith(os.path.join("other", "sitecustomize.py"))
    p = site("")
    assert p.installs == 1 and len(p.runs) == 1                         # no S4_MEAS_DIR: no install
    p = site("", with_other=False)
    assert p.installs == 1 and p.runs == []                             # no other sitecustomize in the path
    p = site("/x", install_error=RuntimeError("boom"), fail=True)
    assert p.installs == 2 and len(p.runs) == 1                         # both errors are not fatal
    assert "s4_hook: install failed: RuntimeError('boom')" in capsys.readouterr().out
