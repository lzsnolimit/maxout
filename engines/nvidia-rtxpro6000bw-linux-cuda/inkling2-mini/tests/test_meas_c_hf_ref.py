"""Unit tests of tools/meas/c_hf_ref.py with the numpy-backed fake torch and a fake transformers model."""
import json
import runpy
import sys
import types

import numpy as np
import pytest

import test_meas_fakes as fk

SCRIPT = str(fk.MEAS / "c_hf_ref.py")
H, V = 6, 70


def hidden_of(tok, pos):
    """Hidden state of one position: values +-(1 + k/8), exact in BF16."""
    k = (np.arange(H) * 3 + tok * 5 + pos * 7) % 8
    sign = np.where((np.arange(H) + tok + pos) % 3 == 0, -1.0, 1.0)
    return (sign * (1.0 + k / 8.0)).astype(np.float32)


W = fk.bits_to_bf16(fk.bf16_to_bits(np.random.default_rng(4).normal(0, 1.0, size=(V, H)).astype(np.float32)))


def logits_of(h):
    return h.astype(np.float32) @ W.T


class Hookable:
    def __init__(self):
        self.pre = []

    def register_forward_pre_hook(self, fn, with_kwargs=False):
        self.pre.append((fn, with_kwargs))


class FakeExperts(Hookable):
    def __init__(self, with_weights):
        super().__init__()
        if with_weights:
            self.gate_up_proj = fk.FT(np.zeros((4, 8, H), np.float32), fk.BF16)
            self.down_proj = fk.FT(np.zeros((4, H, 4), np.float32), fk.BF16)


class OtherExperts(Hookable):
    pass


class LmHead(Hookable):
    weight = fk.FT(W, fk.BF16)


class FakeModel:
    """Teacher-forced forward with a cache: hidden state from (token, absolute position). fp32_hidden: the input of
    lm_head is FP32 with an extra 2^-10 (not exact in BF16)."""

    loads = []
    fp32_hidden = True

    def __init__(self):
        self.experts = [FakeExperts(True), FakeExperts(False), OtherExperts()]
        self.lm_head = LmHead()
        self.config = types.SimpleNamespace(quantization_config={"quant_method": "fake"})
        self.evaluated = False
        self.inputs = []

    @classmethod
    def from_pretrained(cls, name, **kw):
        cls.loads.append((name, kw))
        cls.last = cls()
        return cls.last

    def eval(self):
        self.evaluated = True

    def named_modules(self):
        return [("m.l0.experts", self.experts[0]), ("m.l1.experts", self.experts[1]), ("m.l1.other", self.experts[2]),
                ("lm_head", self.lm_head), ("m", object())]

    def __call__(self, input_ids, cache, use_cache):
        assert use_cache is True
        start = cache or 0
        toks = input_ids.numpy()[0].tolist()
        self.inputs.append(toks)
        h = np.stack([hidden_of(t, start + j) for j, t in enumerate(toks)])
        x = fk.FT(h[None], fk.BF16)
        for i, m in enumerate(self.experts):
            for fn, kw in m.pre:
                fn(m, (x,), {}) if i == 0 else fn(m, (), {"hidden_states": x})
        hin = h + np.float32(2.0 ** -10) * np.sign(h) if self.fp32_hidden else h
        for fn, _ in self.lm_head.pre:
            fn(self.lm_head, (fk.FT(hin[None]) if self.fp32_hidden else fk.FT(hin[None], fk.BF16),))
        return types.SimpleNamespace(cache=start + len(toks), logits=fk.FT(logits_of(h)[None]))


@pytest.fixture
def env(monkeypatch):
    t = fk.make_torch()
    monkeypatch.setitem(sys.modules, "torch", t)
    FakeModel.loads = []
    tr = types.SimpleNamespace(__version__="0.0-tr", Inkling2LoopForConditionalGeneration=FakeModel)
    monkeypatch.setitem(sys.modules, "transformers", tr)
    return t


def seqs(tmp_path):
    p = tmp_path / "seqs.json"
    p.write_text(json.dumps({"seqs": [{"name": "a", "ids": [3, 1, 4, 1, 5, 9, 2]}, {"name": "b", "ids": [6, 5, 3]}]}))
    return str(p)


def expected_greedy(ids, n):
    pos, toks = len(ids), []
    nxt = int(np.argmax(logits_of(hidden_of(ids[-1], len(ids) - 1))))
    for _ in range(n):
        toks.append(nxt)
        nxt = int(np.argmax(logits_of(hidden_of(nxt, pos))))
        pos += 1
    return toks


def test_chunks_greedy_files_and_run_info(env, tmp_path, monkeypatch, capsys):
    FakeModel.fp32_hidden = True
    mod = fk.load(SCRIPT, "c_hf_ref_t")
    mod.CHUNK = 3                                      # sequence a: chunks of 3, 3, 1 rows
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["c_hf_ref.py", seqs(tmp_path), str(out), "1", "4", "0.5"])
    mod.main()
    model = FakeModel.last
    assert FakeModel.loads == [("thinkingmachines/Inkling-2-Mini",
                                {"revision": "fcd43a42", "dtype": env.bfloat16, "device_map": "cuda:0"})]
    assert model.evaluated and env.calls["fraction"] == 1
    # sequence a: 3 chunks then 4 greedy steps of one token; sequence b: one chunk, no greedy tokens
    assert model.inputs[:3] == [[3, 1, 4], [1, 5, 9], [2]] and len(model.inputs) == 3 + 4 + 1
    ids_a = [3, 1, 4, 1, 5, 9, 2]
    want_h = np.stack([hidden_of(t, p) for p, t in enumerate(ids_a)])
    want_l = logits_of(want_h)
    z = np.load(out / "a.npz")
    assert z["ids"].tolist() == ids_a and z["ids"].dtype == np.int32
    order = np.argsort(-want_l, 1, kind="stable")[:, :64]
    assert z["top_idx"].dtype == np.int32 and z["top_idx"].tolist() == order.tolist()
    assert np.array_equal(z["top_val"], np.take_along_axis(want_l, order, 1))
    assert np.array_equal(z["last_logits"], want_l[-1])
    assert z["greedy_tokens"].tolist() == expected_greedy(ids_a, 4)
    assert model.inputs[3] == [z["greedy_tokens"][0]]
    zh = np.load(out / "a.hidden.npz")
    # the FP32 input of lm_head is cast to BF16: the extra 2^-10 is dropped
    assert np.array_equal(zh["hidden_bf16_bits"], fk.bf16_to_bits(want_h)) and zh["hidden_bf16_bits"].dtype == np.int16
    assert np.load(out / "b.npz")["greedy_tokens"].size == 0
    info = json.loads((out / "hf_run.json").read_text())
    assert (info["transformers"], info["torch"], info["model_class"]) == ("0.0-tr", "0.0-fake", "FakeModel")
    assert info["quantization_config"] == "{'quant_method': 'fake'}"
    ex = info["experts"]
    assert ex["modules"] == 3 and ex["classes"] == ["FakeExperts", "OtherExperts"]
    assert ex["weight_dtypes"] == ["torch.bfloat16", "torch.bfloat16"] and ex["weight_shapes"] == [[4, 8, H], [4, H, 4]]
    assert ex["forward_calls"] == 3 * 8 and ex["input_dtypes"] == ["torch.bfloat16"]
    assert info["lm_head_weight_dtype"] == "torch.bfloat16" and info["lm_head_input_dtype"] == "torch.float32"
    assert info["hidden_cast_max_abs"] == 2.0 ** -10
    assert (info["gpu_mem_after_load_gib"], info["gpu_mem_peak_gib"]) == (3.0, 5.0)
    assert info["seqs"]["a"]["n"] == 7 and info["seqs"]["a"]["greedy_tokens"] == 4
    assert info["seqs"]["b"]["greedy_tokens"] == 0 and env.calls["empty_cache"] == 2
    text = capsys.readouterr().out
    assert text.startswith("loaded in") and text.rstrip().endswith("HF_DONE")


def test_entry_point_defaults_bf16_input(env, tmp_path, monkeypatch, capsys):
    FakeModel.fp32_hidden = False
    out = tmp_path / "o"
    monkeypatch.setattr(sys, "argv", ["c_hf_ref.py", seqs(tmp_path), str(out)])
    try:
        runpy.run_path(SCRIPT, run_name="__main__")
    finally:
        FakeModel.fp32_hidden = True
    info = json.loads((out / "hf_run.json").read_text())
    assert info["lm_head_input_dtype"] == "torch.bfloat16" and "hidden_cast_max_abs" not in info
    assert FakeModel.last.inputs == [[3, 1, 4, 1, 5, 9, 2], [6, 5, 3]]      # one chunk each, no greedy tokens
    zh = np.load(out / "b.hidden.npz")
    assert np.array_equal(zh["hidden_bf16_bits"], fk.bf16_to_bits(np.stack([hidden_of(t, p)
                                                                             for p, t in enumerate([6, 5, 3])])))
