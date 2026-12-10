"""Unit tests of tools/ref_hf_dump.py with test doubles for torch and transformers (no card, no model)."""
import json
import pathlib
import runpy
import sys
import types

import numpy as np
import pytest

sys.dont_write_bytecode = True
TOOLS = pathlib.Path(__file__).resolve().parent.parent / "tools"
SCRIPT = str(TOOLS / "ref_hf_dump.py")
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import compare_logits  # noqa: E402
import ref_hf_dump as R  # noqa: E402

V = 40          # vocabulary of the fake model
FLAT_TOKEN = 99  # a token whose row of logits has one value only (equal values past the candidate list)


class T:
    """Small stand-in for a torch tensor (numpy inside)."""

    def __init__(self, a, dtype="torch.float32"):
        self.a = np.asarray(a)
        self.dtype = dtype

    @property
    def shape(self):
        return self.a.shape

    def __getitem__(self, k):
        return T(self.a[k], self.dtype)

    def float(self):
        return T(self.a.astype(np.float32))

    def double(self):
        return T(self.a.astype(np.float64), "torch.float64")

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class NoGrad:
    entered = 0

    def __enter__(self):
        NoGrad.entered += 1

    def __exit__(self, *a):
        return False


def fake_topk(x, k, dim=-1):
    """Top k with equal values in DESCENDING id: the tool must put them in ascending id."""
    assert dim == -1
    a = x.a
    ids = np.broadcast_to(np.arange(a.shape[-1]), a.shape)
    order = np.lexsort((-ids, -a.astype(np.float64)), axis=-1)[..., :k]
    return types.SimpleNamespace(values=T(np.take_along_axis(a, order, axis=-1)), indices=T(order.astype(np.int64)))


def make_torch():
    torch = types.ModuleType("torch")
    torch.__version__ = "9.9-fake"
    torch.long, torch.bfloat16 = "long", "bf16"
    torch.calls = {"fraction": [], "empty_cache": 0}
    torch.topk = fake_topk
    torch.logsumexp = lambda x, dim: T(np.log(np.sum(np.exp(x.a), axis=dim)), x.dtype)
    torch.tensor = lambda data, dtype=None, device=None: T(np.asarray(data, dtype=np.int64))
    torch.no_grad = NoGrad
    torch.cuda = types.SimpleNamespace(
        set_per_process_memory_fraction=lambda f: torch.calls["fraction"].append(f),
        empty_cache=lambda: torch.calls.__setitem__("empty_cache", torch.calls["empty_cache"] + 1),
        max_memory_allocated=lambda: 3 * 2**30,
    )
    return torch


def row_logits(tok, pos, vocab=V):
    """Logits of the token after `tok` at absolute position `pos`: 11 different values, so many are equal."""
    if tok == FLAT_TOKEN:
        return np.full(vocab, 2.5, dtype=np.float32)
    return (((np.arange(vocab) * 7 + tok * 3 + pos) % 11) - 4.0).astype(np.float32)


class FakeExperts:
    def __init__(self, with_down=True):
        self.gate_up_proj = types.SimpleNamespace(dtype="torch.bfloat16")
        if with_down:
            self.down_proj = types.SimpleNamespace(dtype="torch.bfloat16")
        self.hooks = []

    def register_forward_pre_hook(self, fn, with_kwargs=False):
        assert with_kwargs
        self.hooks.append(fn)


class FakeModel:
    def __init__(self):
        self.experts = [FakeExperts(), FakeExperts(with_down=False)]
        self.calls, self.evaled = [], False

    def eval(self):
        self.evaled = True

    def named_modules(self):
        return [("", self), ("model.layers.0.mlp.experts", self.experts[0]), ("model.norm", object()),
                ("model.layers.1.mlp.experts", self.experts[1])]

    def __call__(self, input_ids, cache, use_cache):
        ids = input_ids.a[0]
        start = 0 if cache is None else cache          # the cache of the fake is the number of tokens seen
        self.calls.append((start, len(ids), use_cache))
        x = T(np.zeros((len(ids), 4)), "torch.bfloat16")
        for h in self.experts[0].hooks:
            h(self.experts[0], (x,), {})                # input as a positional argument
        for h in self.experts[1].hooks:
            h(self.experts[1], (), {"hidden_states": x})  # input as a keyword argument
        logits = np.stack([row_logits(int(t), start + i) for i, t in enumerate(ids)])
        return types.SimpleNamespace(cache=start + len(ids), logits=T(logits[None]))


@pytest.fixture
def fakes(monkeypatch):
    torch = make_torch()
    made = []

    def from_pretrained(name, **kw):
        m = FakeModel()
        made.append((name, kw, m))
        return m

    tr = types.ModuleType("transformers")
    tr.__version__ = "5.99-fake"
    tr.Inkling2LoopForConditionalGeneration = types.SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tr)
    return torch, made


def want_rows(ids, k):
    """Independent reference: per position the k largest logits, equal values in ascending id, and the log-sum-exp."""
    idx, val, lse = [], [], []
    for p, t in enumerate(ids):
        row = row_logits(t, p)
        order = sorted(range(V), key=lambda i: (-float(row[i]), i))[:k]
        idx.append(order)
        val.append([float(row[i]) for i in order])
        lse.append(np.log(np.sum(np.exp(row.astype(np.float64)))))
    return np.asarray(idx, dtype=np.int32), np.asarray(val, dtype=np.float32), np.asarray(lse, dtype=np.float32)


def test_order_topk_puts_equal_values_in_ascending_id():
    vals = np.array([[1.0, 3.0, 3.0, 2.0], [5.0, 5.0, 5.0, 4.0]], dtype=np.float32)
    idx = np.array([[7, 9, 2, 4], [8, 1, 6, 0]], dtype=np.int32)
    v, i = R.order_topk(vals, idx, 3)
    assert i.tolist() == [[2, 9, 4], [1, 6, 8]] and v.tolist() == [[3.0, 3.0, 2.0], [5.0, 5.0, 5.0]]


def test_full_row_topk():
    v, i = R.full_row_topk(np.array([0.5, 2.0, 2.0, -1.0, 2.0], dtype=np.float32), 2)
    assert i.tolist() == [1, 2] and i.dtype == np.int32 and v.tolist() == [2.0, 2.0]


def test_chunk_topk_candidates_cover_the_vocabulary(monkeypatch):
    # 6 logits and k = 4: the candidate list is the whole row, so the full-row path is not necessary
    monkeypatch.setattr(R, "full_row_topk", lambda *a: pytest.fail("not expected"))
    logits = T(np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 3.0, 1.0, 3.0, 2.0, 3.0]], dtype=np.float32))
    v, i, lse = R.chunk_topk(make_torch(), logits, 4)
    assert i.tolist() == [[0, 1, 2, 3], [1, 3, 5, 4]] and v[1].tolist() == [3.0, 3.0, 3.0, 2.0]
    assert lse.dtype == np.float32 and lse[0] == pytest.approx(1.0 + np.log(6.0), rel=1e-6)


def test_chunk_topk_log_sum_exp_in_slices(monkeypatch):
    monkeypatch.setattr(R, "LSE_ROWS", 2)   # 5 rows: slices of 2, 2 and 1 rows
    a = np.stack([row_logits(3, p) for p in range(5)])
    _, _, lse = R.chunk_topk(make_torch(), T(a), 4)
    assert np.allclose(lse, np.log(np.exp(a.astype(np.float64)).sum(-1)), rtol=1e-6) and lse.shape == (5,)


def test_dump_sequence_chunks_and_equal_values(fakes):
    torch, _ = fakes
    ids = [3, FLAT_TOKEN, 8, 1, 30, 2, 17]
    idx, val, lse = want_rows(ids, 4)
    assert idx[1].tolist() == [0, 1, 2, 3]                      # the flat row: ids 0..3, past the 12 candidates
    for chunk, calls in ((0, [(0, 7, True)]), (3, [(0, 3, True), (3, 3, True), (6, 1, True)]), (7, [(0, 7, True)])):
        m = FakeModel()
        d = R.dump_sequence(torch, m, ids, chunk, 4, "cuda:0")
        assert m.calls == calls                                  # the cache goes from call to call
        assert d["tokens"].tolist() == ids and d["tokens"].dtype == np.int32
        assert np.array_equal(d["topk_idx"], idx) and d["topk_idx"].dtype == np.int32
        assert np.array_equal(d["topk_logit"], val) and d["topk_logit"].dtype == np.float32
        assert np.allclose(d["lse"], lse, rtol=1e-6) and d["lse"].dtype == np.float32
        assert np.array_equal(d["last_logits"], row_logits(17, 6)) and d["last_logits"].dtype == np.float32
    assert NoGrad.entered >= 3


def test_hook_experts_counts_and_dtypes():
    m = FakeModel()
    info = R.hook_experts(m)
    assert info == {"modules": 2, "classes": ["FakeExperts"], "weight_dtypes": ["torch.bfloat16"], "input_dtypes": [],
                    "forward_calls": 0}
    m(T(np.array([[1, 2]])), None, True)
    m(T(np.array([[3]])), 2, True)
    assert info["forward_calls"] == 4 and info["input_dtypes"] == ["torch.bfloat16"]


def run_main(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", [SCRIPT] + argv)
    with pytest.raises(SystemExit) as e:
        runpy.run_path(SCRIPT, run_name="__main__")
    return e.value.code


def test_main_writes_the_dump_format(fakes, tmp_path, monkeypatch, capsys):
    torch, made = fakes
    a, b = tmp_path / "seq_a.json", tmp_path / "seq_b.json"
    ids_a, ids_b = [3, FLAT_TOKEN, 8, 1, 30, 2, 17], [5, 6]
    a.write_text(json.dumps(ids_a))
    b.write_text(json.dumps(ids_b))
    prefix, info_path = str(tmp_path / "hf"), tmp_path / "info.json"
    rc = run_main(monkeypatch, ["--ids", str(a), str(b), "--out-prefix", prefix, "--chunk", "0", "3", "--topk", "4",
                                "--mem-fraction", "0.5", "--model", "some/dir", "--revision", "abc",
                                "--info-json", str(info_path)])
    assert rc == 0
    (name, kw, model), = made
    assert name == "some/dir" and kw == {"revision": "abc", "dtype": "bf16", "device_map": "cuda:0", "use_kernels": False}
    assert model.evaled and torch.calls["fraction"] == [0.5] and torch.calls["empty_cache"] == 4
    assert model.calls == [(0, 7, True), (0, 2, True), (0, 3, True), (3, 3, True), (6, 1, True), (0, 2, True)]
    idx, val, lse = want_rows(ids_a, 4)
    for chunk, words in ((0, "one call"), (3, "calls of 3 tokens with the cache")):
        d = compare_logits.load_dump(f"{prefix}_c{chunk}_seq_a.npz")      # the comparison tool reads the file
        assert np.array_equal(d["topk_idx"], idx) and np.array_equal(d["topk_logit"], val)
        assert np.allclose(d["lse"], lse, rtol=1e-6) and d["tokens"].tolist() == ids_a
        meta = d["meta"]
        assert meta["format"] == "mx-logit-dump-1" and meta["producer"] == "transformers 5.99-fake"
        assert meta["logits"] == "soft-capped FP32" and (meta["vocab"], meta["topk"], meta["chunk"]) == (V, 4, chunk)
        assert "BF16 activations in the experts" in meta["path"] and "PyTorch code only" in meta["path"]
        assert words in meta["path"] and "rounded to BF16" in meta["path"]
        assert meta["experts"] == {"classes": ["FakeExperts"], "weight_dtypes": ["torch.bfloat16"],
                                   "input_dtypes": ["torch.bfloat16"]}
    assert np.load(f"{prefix}_c3_seq_b.npz")["tokens"].tolist() == ids_b
    # two chunk sizes of the fake model give the same values: the comparison tool reports no difference
    _, totals = compare_logits.compare(compare_logits.load_dump(f"{prefix}_c0_seq_a.npz"),
                                       compare_logits.load_dump(f"{prefix}_c3_seq_a.npz"))
    assert totals["top1_different"] == 0 and totals["max_abs_logit_diff"] == 0.0 and totals["last_full_kl"] == 0.0
    info = json.loads(info_path.read_text())
    assert info["transformers"] == "5.99-fake" and info["torch"] == "9.9-fake" and info["model_class"] == "FakeModel"
    assert info["use_kernels"] is False and info["gpu_mem_peak_gib"] == 3.0
    assert info["experts"]["modules"] == 2 and info["experts"]["forward_calls"] == 12
    assert [(r["name"], r["chunk"], r["tokens"]) for r in info["runs"]] == [
        ("seq_a", 0, 7), ("seq_b", 0, 2), ("seq_a", 3, 7), ("seq_b", 3, 2)]
    assert info["runs"][2]["out"] == f"{prefix}_c3_seq_a.npz"
    out = capsys.readouterr().out
    assert "ref_hf_dump: loaded in" in out and "ref_hf_dump: done; expert calls 12; peak device memory 3.0 GiB" in out
    assert "tokens=7 chunk=3" in out


def test_main_defaults_and_use_kernels(fakes, tmp_path, monkeypatch):
    _, made = fakes
    a = tmp_path / "s.json"
    a.write_text("[4, 5, 6]")
    prefix = str(tmp_path / "k")
    assert run_main(monkeypatch, ["--ids", str(a), "--out-prefix", prefix, "--use-kernels"]) == 0
    (name, kw, model), = made
    assert name == "thinkingmachines/Inkling-2-Mini" and kw["revision"] == "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    assert kw["use_kernels"] is True and model.calls == [(0, 3, True)]          # default chunk 2048: one call
    d = compare_logits.load_dump(f"{prefix}_c2048_s.npz")
    assert d["topk_idx"].shape == (3, V) and d["meta"]["topk"] == V             # default top-k 64 is cut to the vocabulary
    assert "kernels from the Hub" in d["meta"]["path"] and "calls of 2048 tokens" in d["meta"]["path"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["k_c2048_s.npz", "s.json"]   # no info file
