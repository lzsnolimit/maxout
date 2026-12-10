"""Unit tests of tools/quality/vllm_nll.py with fake vllm modules (no GPU)."""
import json
import pathlib
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools" / "quality"))
import vllm_nll as vn  # noqa: E402


class LP:
    def __init__(self, v):
        self.logprob = v


def logits_for(prefix, nv=7):
    """Deterministic log-probabilities of a fake model; depend on the prefix and the batch mode."""
    raw = np.array([((sum(prefix) * 31 + j * 17) % 11) / 3.0 for j in range(nv)], dtype=np.float64)
    return raw - np.log(np.exp(raw).sum())


def make_fake(monkeypatch):
    calls = {"llm_kwargs": None, "generate": [], "platform": None}
    moe = types.ModuleType("vllm.models.inkling2.nvidia.moe")

    class Platform:
        def is_device_capability_family(self, c, *a, **k):
            return c == 120

        other = "plat"

    moe.current_platform = Platform()

    class Inkling2Experts:
        def __init__(self):
            self.sm120 = moe.current_platform.is_device_capability_family(120)

        def forward(self, x):
            return x

    class Inkling2MoE:
        def forward(self, x):
            return x + 1

    class Helper:  # not an expert class: not wrapped
        def forward(self):
            return 0

    moe.Inkling2Experts, moe.Inkling2MoE, moe.Helper, moe.CONST = Inkling2Experts, Inkling2MoE, Helper, 3

    vllm = types.ModuleType("vllm")
    vllm.__version__ = "0.0-fake"

    class Out:
        def __init__(self, ids, shift):
            plp = [None]
            for p in range(1, len(ids)):
                lg = logits_for(ids[:p]) + shift
                d = {int(np.argmax(lg)): LP(float(lg.max()))}
                d[ids[p]] = LP(float(lg[ids[p]]))
                plp.append(d)
            self.prompt_logprobs = plp

    class LLM:
        def __init__(self, **kw):
            calls["llm_kwargs"] = kw
            self.e = Inkling2Experts()
            calls["sm120"] = self.e.sm120

        def generate(self, prompts, sp):
            calls["generate"].append(len(prompts))
            Inkling2Experts.forward(self.e, 0)
            Inkling2MoE().forward(0)
            shift = 0.0 if len(prompts) == 1 else 1e-3
            return [Out(p["prompt_token_ids"], shift) for p in prompts]

    class SamplingParams:
        def __init__(self, **kw):
            self.kw = kw

    vllm.LLM, vllm.SamplingParams = LLM, SamplingParams
    for name, mod in (("vllm", vllm), ("vllm.models", types.ModuleType("vllm.models")),
                      ("vllm.models.inkling2", types.ModuleType("vllm.models.inkling2")),
                      ("vllm.models.inkling2.nvidia", types.ModuleType("vllm.models.inkling2.nvidia")),
                      ("vllm.models.inkling2.nvidia.moe", moe)):
        monkeypatch.setitem(sys.modules, name, mod)
    return calls, moe


def write_ids(tmp_path):
    seqs = {"s0": [1, 2, 3, 4, 5], "s1": [6, 0, 2], "s2": [3, 3, 1, 4]}
    paths = []
    for n, ids in seqs.items():
        p = tmp_path / (n + ".json")
        p.write_text(json.dumps(ids))
        paths.append(str(p))
    return seqs, paths


@pytest.mark.parametrize("path", ["native", "bf16"])
def test_main_two_passes(tmp_path, monkeypatch, path):
    calls, moe = make_fake(monkeypatch)
    seqs, paths = write_ids(tmp_path)
    out = tmp_path / "o.npz"
    meta = vn.main(["--ids", *paths, "--out", str(out), "--path", path, "--chunk-tokens", "64"])
    assert calls["sm120"] is (path == "native")
    assert calls["llm_kwargs"]["max_num_batched_tokens"] == 64 and calls["llm_kwargs"]["gpu_memory_utilization"] == 0.30
    assert calls["generate"] == [1, 1, 1, 3]
    d = np.load(out)
    m = json.loads(bytes(d["meta"]))
    assert m == json.loads(json.dumps(meta)) and m["names"] == ["s0", "s1", "s2"] and m["path"] == path
    assert m["proof"]["moe_forward"] == 8
    assert m["proof"]["sm120_flags"] == [["Inkling2Experts", path == "native"], ["Inkling2MoE", None]]
    assert list(d["lengths"]) == [5, 3, 4] and list(d["tokens"]) == seqs["s0"] + seqs["s1"] + seqs["s2"]
    exp_t, exp_top = [], []
    for ids in seqs.values():
        for p in range(1, len(ids)):
            lg = logits_for(ids[:p])
            exp_t.append(lg[ids[p]])
            exp_top.append(int(np.argmax(lg)))
    assert np.allclose(d["tgt_A"], exp_t, atol=1e-6) and np.allclose(d["tgt_B"], np.array(exp_t) + 1e-3, atol=1e-6)
    assert list(d["top_A"]) == exp_top == list(d["top_B"])
    assert np.all(d["toplp_A"] >= d["tgt_A"] - 1e-7)
    assert m["passes"]["A"]["batched"] is False and m["passes"]["B"]["batched"] is True
    assert moe.current_platform.other == "plat"


def test_rows_of_tie_and_plain_floats():
    # tie of two tokens: the lower id wins; plain floats are accepted as log-probabilities
    plp = [None, {5: -1.0, 2: -1.0, 7: -3.0}]
    assert vn.rows_of(plp, [0, 7]) == ([-3.0], [2], [-1.0])


def test_no_sm120_passes_other_families():
    class Real:
        def is_device_capability_family(self, c):
            return c == 100

    p = vn.NoSm120(Real())
    assert p.is_device_capability_family(120) is False and p.is_device_capability_family(100) is True
