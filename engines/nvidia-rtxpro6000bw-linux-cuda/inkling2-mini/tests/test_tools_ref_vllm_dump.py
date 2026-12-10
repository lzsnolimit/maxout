"""Unit tests of tools/ref_vllm_dump.py with a fake vllm package (no card)."""
import json
import os
import runpy
import sys
import types

import numpy as np
import pytest

from test_meas_fakes import TOOLS, load

SCRIPT = str(TOOLS / "ref_vllm_dump.py")


class LP:
    def __init__(self, v):
        self.logprob = v


# Prompt [11, 12, 13]: rows are the predictions after token 0, after token 1 (prompt_logprobs[1], [2]) and the
# first generated token. Row sizes 4, 3, 5: k = min(topk 3, 4, 3, 5) = 3.
ROWS = [
    {5: LP(-1.0), 9: LP(-0.5), 2: LP(-0.5), 7: LP(-3.0)},        # tie -0.5: id 2 before id 9
    {"4": LP(-0.25), "1": LP(-2.0), "3": LP(-1.0)},               # string keys
    {8: -0.1, 6: -0.2, 0: -5.0, 1: -0.3, 2: -4.0},                # plain floats
]
WANT_IDX = [[2, 9, 5], [4, 3, 1], [8, 6, 1]]
WANT_VAL = [[-0.5, -0.5, -1.0], [-0.25, -1.0, -2.0], [-0.1, -0.2, -0.3]]


class Out:
    def __init__(self, n):
        self.prompt_logprobs = [None] + ROWS[:2] + [{}] * (n - 3)
        self.outputs = [types.SimpleNamespace(logprobs=[ROWS[2]], token_ids=[8])]


class FakeLLM:
    made = []

    def __init__(self, **kw):
        self.kw, self.calls = kw, []
        FakeLLM.made.append(self)

    def generate(self, prompts, sp):
        self.calls.append((prompts, sp))
        return [Out(len(p["prompt_token_ids"])) for p in prompts]


class Platform:
    name = "real-platform"

    def is_device_capability_family(self, capability, *a, **k):
        return capability in (100, 120)


@pytest.fixture
def fake_vllm(monkeypatch):
    FakeLLM.made = []
    vllm = types.ModuleType("vllm")
    vllm.__version__ = "9.9-fake"
    vllm.LLM = FakeLLM
    vllm.SamplingParams = lambda **kw: kw
    names = ["vllm", "vllm.models", "vllm.models.inkling2", "vllm.models.inkling2.nvidia",
             "vllm.models.inkling2.nvidia.moe"]
    mods = [vllm] + [types.ModuleType(n) for n in names[1:]]
    mods[-1].current_platform = Platform()
    for parent, child, n in zip(mods, mods[1:], names[1:]):
        setattr(parent, n.rsplit(".", 1)[1], child)
    for n, m in zip(names, mods):
        monkeypatch.setitem(sys.modules, n, m)
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
    return mods[-1]


def run(monkeypatch, capsys, args):
    monkeypatch.setattr(sys, "argv", ["ref_vllm_dump.py"] + args)
    with pytest.raises(SystemExit) as e:
        runpy.run_path(SCRIPT, run_name="__main__")
    return e.value.code, capsys.readouterr().out


def write_ids(tmp_path, name, ids):
    p = tmp_path / name
    p.write_text(json.dumps(ids))
    return str(p)


def read_dump(path):
    z = np.load(path)
    return z, json.loads(bytes(z["meta"]).decode())


def test_top_items_order_and_cut():
    mod = load(SCRIPT, "ref_vllm_dump_t")
    assert mod.top_items(ROWS[0], 3) == [(2, -0.5), (9, -0.5), (5, -1.0)]
    assert mod.top_items({"3": 0.0}, 5) == [(3, 0.0)]


def test_default_path_one_request_per_file(fake_vllm, monkeypatch, capsys, tmp_path):
    a = write_ids(tmp_path, "a.json", [11, 12, 13])
    b = write_ids(tmp_path, "b.json", [21, 22, 23])
    code, out = run(monkeypatch, capsys, ["--ids", a, b, "--out-prefix", str(tmp_path / "ref"), "--topk", "3"])
    assert code == 0 and "VLLM_ENABLE_V1_MULTIPROCESSING" not in os.environ
    llm = FakeLLM.made[0]
    assert llm.kw == {"model": "thinkingmachines/Inkling-2-Mini", "revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
                      "max_model_len": 8192, "gpu_memory_utilization": 0.28, "max_logprobs": 3,
                      "enable_prefix_caching": False, "limit_mm_per_prompt": {"image": 0}}
    assert [c[0] for c in llm.calls] == [[{"prompt_token_ids": [11, 12, 13]}], [{"prompt_token_ids": [21, 22, 23]}]]
    assert llm.calls[0][1] == {"max_tokens": 1, "temperature": 0.0, "logprobs": 3, "prompt_logprobs": 3,
                               "detokenize": False}
    for name, ids in (("a", [11, 12, 13]), ("b", [21, 22, 23])):
        z, meta = read_dump(tmp_path / ("ref_%s.npz" % name))
        assert z["tokens"].dtype == np.int32 and z["tokens"].tolist() == ids
        assert z["topk_idx"].dtype == np.int32 and z["topk_idx"].tolist() == WANT_IDX
        assert z["topk_logit"].dtype == np.float32 and np.allclose(z["topk_logit"], WANT_VAL)
        assert z["lse"].tolist() == [0.0, 0.0, 0.0]
        assert meta == {"format": "mx-logit-dump-1", "producer": "vllm 9.9-fake",
                        "path": "native FP4 and FP8 expert kernels with quantised activations (vLLM default on sm_120)",
                        "vocab": 200058, "topk": 3, "logits": "log-probability", "generated_token": 8}
    assert out.count("ref_vllm_dump: tokens=3 topk=3") == 2


def test_bf16_experts_chunked_together(fake_vllm, monkeypatch, capsys, tmp_path):
    a = write_ids(tmp_path, "a.json", [11, 12, 13])
    b = write_ids(tmp_path, "b.json", [21, 22, 23, 24])
    code, out = run(monkeypatch, capsys, ["--ids", a, b, "--out-prefix", str(tmp_path / "r"), "--topk", "8",
                                          "--bf16-experts", "--chunk-tokens", "64", "--max-num-seqs", "2",
                                          "--together"])
    assert code == 0 and os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    plat = fake_vllm.current_platform
    assert plat.is_device_capability_family(120) is False          # family 120 reads as absent
    assert plat.is_device_capability_family(100) is True           # other families: the real answer
    assert plat.name == "real-platform"                            # other attributes: the real object
    llm = FakeLLM.made[0]
    assert (llm.kw["enable_chunked_prefill"], llm.kw["max_num_batched_tokens"], llm.kw["max_num_seqs"]) == (True, 64, 2)
    assert len(llm.calls) == 1 and len(llm.calls[0][0]) == 2      # one batch with both requests
    z, meta = read_dump(tmp_path / "r_b.npz")
    # 4 tokens: rows 1, 2 have entries, row 3 ({} in the fake) is empty, so k = 0 columns
    assert meta["topk"] == 0 and z["topk_idx"].shape == (4, 0)
    z, meta = read_dump(tmp_path / "r_a.npz")
    assert meta["topk"] == 3 and z["topk_idx"].tolist() == WANT_IDX
    assert meta["path"] == ("BF16 activations in the experts (vLLM Humming expert kernels; platform check of the "
                            "expert module patched); chunked prefill, 64 tokens per step; all requests of this run "
                            "in one batch")
