"""Unit tests of tools/queue/hf_to_ref.py and tools/queue/cmp_summary.py (small synthetic arrays, no GPU)."""
import json
import pathlib
import sys

import numpy as np
import pytest

ENGINE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE / "tools" / "queue"))
sys.path.insert(0, str(ENGINE / "tools"))
import cmp_summary  # noqa: E402
import compare_logits  # noqa: E402
import hf_to_ref  # noqa: E402


def to_bf16_bits(x):
    """float32 -> BF16 bit patterns (int16), round to nearest even."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16).view(np.int16)


def reference(h_bits, w_bits, cap, vocab):
    h = hf_to_ref.bf16_bits_to_f32(h_bits).astype(np.float64)
    w = hf_to_ref.bf16_bits_to_f32(w_bits[:vocab]).astype(np.float64)
    lg = np.tanh(h @ w.T / cap) * cap
    lse = np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1)) + lg.max(1)
    return lg, lse


@pytest.fixture
def case(tmp_path):
    rng = np.random.default_rng(7)
    vocab, padded, hdim, cap = 40, 44, 8, 30.0
    w_bits = to_bf16_bits(rng.normal(0, 2, (padded, hdim)))
    w_bits[3] = w_bits[5]          # two tokens with equal logits: order by ascending id
    seqs = [{"name": "s1", "ids": list(range(10))}, {"name": "s2", "ids": list(range(5, 12))}]
    hf = tmp_path / "hf"
    hf.mkdir()
    un_np = hf_to_ref.Unembed(w_bits, cap, vocab)
    for s in seqs:
        hb = to_bf16_bits(rng.normal(0, 1, (len(s["ids"]), hdim)))
        lg, _ = reference(hb, w_bits, cap, vocab)
        np.savez(hf / (s["name"] + ".hidden.npz"), ids=np.asarray(s["ids"], dtype=np.int32), hidden_bf16_bits=hb,
                 last_logits=np.concatenate([lg[-1], np.zeros(padded - vocab)]).astype(np.float32))
    (tmp_path / "seqs.json").write_text(json.dumps({"seqs": seqs}))
    (hf / "hf_run.json").write_text(json.dumps({"transformers": "x", "torch": "y", "experts": {"classes": ["E"]}}))
    return {"tmp": tmp_path, "hf": hf, "seqs": seqs, "w": w_bits, "cap": cap, "vocab": vocab, "un": un_np}


def test_bf16_bits():
    assert hf_to_ref.bf16_bits_to_f32(to_bf16_bits([1.0, -2.5, 0.0])).tolist() == [1.0, -2.5, 0.0]


def fake_torch():
    """The numpy-backed fake torch of test_meas_fakes.py plus logsumexp (the only extra operation of rows())."""
    import test_meas_fakes as fk

    t = fk.make_torch()

    def logsumexp(x, d):
        m = x.a.max(axis=d, keepdims=True)
        return fk.FT((m + np.log(np.exp(x.a - m).sum(axis=d, keepdims=True))).squeeze(d))

    t.logsumexp = logsumexp
    return t


@pytest.mark.parametrize("backend", ["numpy", "torch", "fake_torch"])
def test_rows_match_reference(case, backend):
    if backend == "torch":
        torch = pytest.importorskip("torch")
        un = hf_to_ref.Unembed(case["w"], case["cap"], case["vocab"], torch, "cpu")
    elif backend == "fake_torch":
        un = hf_to_ref.Unembed(case["w"], case["cap"], case["vocab"], fake_torch(), "cpu")
    else:
        un = case["un"]
    hb = np.load(case["hf"] / "s1.hidden.npz")["hidden_bf16_bits"]
    idx, val, lse, last = un.rows(hb, 6)
    lg, rlse = reference(hb, case["w"], case["cap"], case["vocab"])
    assert idx.dtype == np.int32 and val.dtype == np.float32 and idx.shape == (10, 6)
    np.testing.assert_allclose(val, np.take_along_axis(lg, idx.astype(np.int64), 1), atol=2e-5)
    np.testing.assert_allclose(lse, rlse, atol=2e-5)
    np.testing.assert_allclose(last, lg[-1], atol=2e-5)
    for r in range(10):
        order = sorted(range(case["vocab"]), key=lambda t: (-np.float32(lg[r, t]), t))
        top = [int(x) for x in idx[r]]
        assert set(top[:3]) == set(order[:3])
        for a, b in zip(top, top[1:]):     # descending value, ties in ascending id
            assert val[r, top.index(a)] >= val[r, top.index(b)]
            if val[r, top.index(a)] == val[r, top.index(b)]:
                assert a < b


def test_main_writes_ref_format(case):
    out = case["tmp"] / "ref"
    rc = hf_to_ref.main([str(case["tmp"] / "seqs.json"), str(case["hf"]), "w", "c", str(out), "--topk", "5",
                         "--chunk", "4"], unembed=case["un"])
    assert rc == 0
    d = compare_logits.load_dump(str(out / "s1.npz"))
    assert d["meta"]["format"] == "mx-logit-dump-1" and d["meta"]["logits"] == "soft-capped FP32"
    assert d["meta"]["vocab"] == 40 and d["meta"]["topk"] == 5 and d["meta"]["experts"] == {"classes": ["E"]}
    assert d["meta"]["check_max_abs_diff_vs_transformers_last_logits"] < 1e-4
    assert d["tokens"].tolist() == list(range(10)) and d["topk_idx"].shape == (10, 5) and d["last_logits"].shape == (40,)
    rep = json.loads((out / "hf_to_ref.json").read_text())
    assert set(rep["seqs"]) == {"s1", "s2"} and rep["missing"] == []
    rows, totals = compare_logits.compare(d, compare_logits.load_dump(str(out / "s1.npz")))
    assert totals["top1_agreement"] == 1.0


def test_torch_path_equals_numpy_path(case):
    """The torch branch of rows() (here with the fake torch) gives the same dump as the numpy branch."""
    un_t = hf_to_ref.Unembed(case["w"], case["cap"], case["vocab"], fake_torch(), "cpu")
    hb = np.load(case["hf"] / "s2.hidden.npz")["hidden_bf16_bits"]
    for a, b in zip(un_t.rows(hb, 30), case["un"].rows(hb, 30)):   # 2k > vocab: topk of the whole row
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_allclose(a, b, atol=2e-5)


def test_main_missing_and_bad_ids(case):
    (case["hf"] / "s2.hidden.npz").unlink()
    (case["hf"] / "hf_run.json").unlink()
    out = case["tmp"] / "ref2"
    assert hf_to_ref.main([str(case["tmp"] / "seqs.json"), str(case["hf"]), "w", "c", str(out)],
                          unembed=case["un"]) == 1
    assert json.loads((out / "hf_to_ref.json").read_text())["missing"] == ["s2"]
    seqs = json.loads((case["tmp"] / "seqs.json").read_text())
    seqs["seqs"][0]["ids"][0] = 99
    with pytest.raises(ValueError):
        hf_to_ref.convert(seqs["seqs"][0], case["hf"] / "s1.hidden.npz", case["un"], 5, 4)


def test_cmp_summary(tmp_path, capsys):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps({"totals": {"positions": 10, "top1_agreement": 1.0, "top1_different": 0,
                                        "top5_agreement": 1.0, "kl_mean": 1e-4, "kl_max": 2e-3,
                                        "max_abs_logprob_diff": 0.1, "first_different_greedy_pos": -1}}))
    b.write_text(json.dumps({"totals": {"positions": 30, "top1_agreement": 0.9, "top1_different": 3,
                                        "top5_agreement": 0.95, "kl_mean": 3e-4, "kl_max": 5e-3,
                                        "max_abs_logprob_diff": 0.3, "first_different_greedy_pos": 4}}))
    assert cmp_summary.main([str(tmp_path / "s"), str(a), str(b)]) == 0
    s = json.loads((tmp_path / "s.json").read_text())
    p = s["pooled"]
    assert p["positions"] == 40 and p["top1_different"] == 3 and abs(p["top1_agreement"] - 0.925) < 1e-12
    assert abs(p["kl_mean"] - 2.5e-4) < 1e-12 and p["kl_max"] == 5e-3 and p["max_abs_logprob_diff"] == 0.3
    md = (tmp_path / "s.md").read_text()
    assert "| a.json | 10 |" in md and "pooled [M]" in md
    assert cmp_summary.main([str(tmp_path / "t"), str(a), str(tmp_path / "missing.json")]) == 1
    assert cmp_summary.main([str(tmp_path / "u"), str(tmp_path / "missing.json")]) == 1
    assert json.loads((tmp_path / "u.json").read_text())["pooled"]["positions"] == 0
    assert cmp_summary.main([]) == 2
    assert "Usage" in capsys.readouterr().out
