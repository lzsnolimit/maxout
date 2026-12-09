"""Unit tests of tools/compare_logits.py. No GPU. Standard library, numpy and pytest.

Run from the repository root:
  python3 -m pytest -q -p no:cacheprovider engines/nvidia-rtxpro6000bw-linux-cuda/inkling2-mini/tests/test_compare_logits.py
"""
import json
import pathlib
import sys

import numpy as np
import pytest

sys.dont_write_bytecode = True
TOOLS = pathlib.Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import compare_logits as cl  # noqa: E402


def make_dump(path, logits, tokens=None, k=None, meta=None, with_last=True, as_logprob=False):
    """Write a dump from a full logit matrix [T, V] in the documented format."""
    logits = np.asarray(logits, dtype=np.float32)
    t, v = logits.shape
    k = v if k is None else k
    order = np.argsort(-logits, axis=1, kind="stable")[:, :k].astype(np.int32)
    top = np.take_along_axis(logits, order, axis=1)
    m = logits.astype(np.float64).max(axis=1)
    lse = (m + np.log(np.exp(logits.astype(np.float64) - m[:, None]).sum(axis=1))).astype(np.float32)
    info = {"format": cl.FORMAT, "logits": "soft-capped FP32"}
    if as_logprob:
        top = (top.astype(np.float64) - lse[:, None].astype(np.float64)).astype(np.float32)
        lse = np.zeros(t, dtype=np.float32)
        info["logits"] = "log-probability"
    info.update(meta or {})
    members = {
        "tokens": np.arange(t, dtype=np.int32) if tokens is None else np.asarray(tokens, dtype=np.int32),
        "topk_idx": order,
        "topk_logit": top,
        "lse": lse,
        "meta": np.frombuffer(json.dumps(info).encode(), dtype=np.uint8),
    }
    if with_last and not as_logprob:
        members["last_logits"] = logits[-1]
    np.savez(path, **members)
    return str(path)


def direct_kl(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    la = a - np.log(np.exp(a).sum())
    lb = b - np.log(np.exp(b).sum())
    return float(np.sum(np.exp(la) * (la - lb)))


@pytest.fixture
def base():
    rng = np.random.default_rng(7)
    return rng.normal(0.0, 2.0, size=(6, 40)).astype(np.float32)


def test_identical_dumps_have_no_difference(tmp_path, base):
    a = cl.load_dump(make_dump(tmp_path / "a.npz", base))
    b = cl.load_dump(make_dump(tmp_path / "b.npz", base))
    rows, tot = cl.compare(a, b)
    assert len(rows) == 6 and tot["positions"] == 6
    assert tot["top1_agreement"] == 1.0 and tot["top1_different"] == 0
    assert tot["top5_agreement"] == 1.0 and tot["top5_same_set"] == 1.0
    assert tot["kl_max"] == 0.0 and tot["kl_mean"] == 0.0
    assert tot["max_abs_logprob_diff"] == 0.0 and tot["max_abs_logit_diff"] == 0.0
    assert tot["first_different_greedy_pos"] == -1
    assert tot["min_common"] == 40 and tot["raw_logits"] is True
    assert tot["last_full_kl"] == 0.0 and tot["last_full_max_abs_logit_diff"] == 0.0 and tot["last_argmax_same"] is True


def test_full_vocabulary_kl_is_the_direct_kl(tmp_path, base):
    new = base.copy()
    new[2] += np.linspace(-0.3, 0.3, 40, dtype=np.float32)
    a = cl.load_dump(make_dump(tmp_path / "a.npz", base))
    b = cl.load_dump(make_dump(tmp_path / "b.npz", new))
    rows, tot = cl.compare(a, b)
    want = direct_kl(base[2], new[2])
    assert rows[2]["kl"] == pytest.approx(want, rel=1e-4, abs=1e-7)
    assert tot["kl_max_pos"] == 2 and tot["kl_max"] == pytest.approx(want, rel=1e-4, abs=1e-7)
    assert tot["kl_mean"] == pytest.approx(want / 6, rel=1e-4, abs=1e-7)
    assert rows[0]["kl"] == 0.0
    assert tot["max_abs_logit_diff"] == pytest.approx(0.3, abs=1e-6)


def test_top_k_kl_is_a_lower_bound_and_close(tmp_path, base):
    new = base + np.random.default_rng(3).normal(0.0, 0.05, size=base.shape).astype(np.float32)
    a = cl.load_dump(make_dump(tmp_path / "a.npz", base, k=12))
    b = cl.load_dump(make_dump(tmp_path / "b.npz", new, k=12))
    rows, tot = cl.compare(a, b)
    for p, r in enumerate(rows):
        full = direct_kl(base[p], new[p])
        assert 0.0 <= r["kl"] <= full + 1e-9
        assert r["common"] <= 12
    assert tot["min_common"] >= 1
    assert tot["last_full_kl"] == pytest.approx(direct_kl(base[-1], new[-1]), rel=1e-4, abs=1e-8)


def test_greedy_flip_is_found(tmp_path, base):
    new = base.copy()
    p = 3
    second = int(np.argsort(-base[p])[1])
    new[p, second] = base[p].max() + 1.0
    a = cl.load_dump(make_dump(tmp_path / "a.npz", base))
    b = cl.load_dump(make_dump(tmp_path / "b.npz", new))
    rows, tot = cl.compare(a, b)
    assert tot["first_different_greedy_pos"] == p and tot["top1_different"] == 1
    assert tot["top1_agreement"] == pytest.approx(5 / 6)
    assert rows[p]["top1_same"] is False and rows[p]["top1_new"] == second
    assert rows[p]["top5_overlap"] == 1.0  # the same 5 tokens in another order
    assert tot["last_argmax_same"] is True


def test_top5_overlap_counts_the_common_tokens(tmp_path):
    ref = np.zeros((1, 10), dtype=np.float32)
    ref[0, :5] = [9, 8, 7, 6, 5]
    new = np.zeros((1, 10), dtype=np.float32)
    new[0, [0, 1, 2, 8, 9]] = [9, 8, 7, 6, 5]
    a = cl.load_dump(make_dump(tmp_path / "a.npz", ref, k=5))
    b = cl.load_dump(make_dump(tmp_path / "b.npz", new, k=5))
    rows, tot = cl.compare(a, b)
    assert rows[0]["top5_overlap"] == pytest.approx(3 / 5)
    assert rows[0]["common"] == 3 and tot["top5_same_set"] == 0.0


def test_log_probability_dump_against_raw_dump(tmp_path, base):
    a = cl.load_dump(make_dump(tmp_path / "a.npz", base, as_logprob=True))
    b = cl.load_dump(make_dump(tmp_path / "b.npz", base + 3.0))  # a constant shift does not change the distribution
    assert cl.is_raw(a) is False and cl.is_raw(b) is True
    rows, tot = cl.compare(a, b)
    assert tot["raw_logits"] is False and "max_abs_logit_diff" not in tot and "last_full_kl" not in tot
    assert "max_abs_logit_diff" not in rows[0]
    assert tot["max_abs_logprob_diff"] < 1e-5 and tot["kl_max"] < 1e-6  # only the FP32 storage of the values differs


def test_no_common_token_gives_nan_difference(tmp_path):
    ref = np.zeros((1, 6), dtype=np.float32)
    ref[0, 0] = 5
    new = np.zeros((1, 6), dtype=np.float32)
    new[0, 5] = 5
    a = cl.load_dump(make_dump(tmp_path / "a.npz", ref, k=1))
    b = cl.load_dump(make_dump(tmp_path / "b.npz", new, k=1))
    rows, tot = cl.compare(a, b)
    assert rows[0]["common"] == 0 and np.isnan(rows[0]["max_abs_logprob_diff"]) and np.isnan(rows[0]["max_abs_logit_diff"])
    assert rows[0]["kl"] == 0.0 and tot["min_common"] == 0
    assert np.isnan(tot["max_abs_logprob_diff"]) and np.isnan(tot["max_abs_logit_diff"])
    assert cl.max_ignoring_nan([float("nan"), 2.0, 1.0]) == 2.0


def test_length_and_token_checks(tmp_path, base):
    a = cl.load_dump(make_dump(tmp_path / "a.npz", base))
    short = cl.load_dump(make_dump(tmp_path / "s.npz", base[:4]))
    with pytest.raises(cl.DumpError, match="different number of tokens"):
        cl.compare(a, short)
    rows, tot = cl.compare(a, short, allow_prefix=True)
    assert tot["positions"] == 4 and "last_full_kl" not in tot
    other = cl.load_dump(make_dump(tmp_path / "o.npz", base, tokens=[0, 1, 9, 3, 4, 5]))
    with pytest.raises(cl.DumpError, match="different at position 2"):
        cl.compare(a, other)
    empty = dict(a)
    empty["tokens"] = a["tokens"][:0]
    with pytest.raises(cl.DumpError, match="no positions"):
        cl.compare(empty, empty, allow_prefix=True)
    wrong_last = dict(a)
    wrong_last["last_logits"] = a["last_logits"][:10]
    with pytest.raises(cl.DumpError, match="different sizes"):
        cl.compare(a, wrong_last)


def test_load_dump_format_errors(tmp_path, base):
    np.savez(tmp_path / "m.npz", tokens=np.zeros(2, dtype=np.int32))
    with pytest.raises(cl.DumpError, match="missing members"):
        cl.load_dump(str(tmp_path / "m.npz"))
    np.savez(tmp_path / "s.npz", tokens=np.zeros(2, np.int32), topk_idx=np.zeros((2, 3), np.int32), topk_logit=np.zeros((2, 4), np.float32),
             lse=np.zeros(2, np.float32))
    with pytest.raises(cl.DumpError, match="same shape"):
        cl.load_dump(str(tmp_path / "s.npz"))
    np.savez(tmp_path / "r.npz", tokens=np.zeros(2, np.int32), topk_idx=np.zeros((3, 3), np.int32), topk_logit=np.zeros((3, 3), np.float32),
             lse=np.zeros(2, np.float32))
    with pytest.raises(cl.DumpError, match="number of rows"):
        cl.load_dump(str(tmp_path / "r.npz"))
    # A dump without meta is read as raw logits.
    np.savez(tmp_path / "n.npz", tokens=np.zeros(1, np.int32), topk_idx=np.zeros((1, 1), np.int32), topk_logit=np.zeros((1, 1), np.float32),
             lse=np.zeros(1, np.float32))
    d = cl.load_dump(str(tmp_path / "n.npz"))
    assert d["meta"] == {} and cl.is_raw(d)


def test_kl_helpers():
    logp = np.log(np.array([0.5, 0.25]))
    logq = np.log(np.array([0.25, 0.5]))
    want = 0.5 * np.log(2) + 0.25 * np.log(0.5) + 0.25 * np.log(0.25 / 0.25)
    assert cl.lumped_kl(logp, logq) == pytest.approx(want)
    # No rest mass: only the listed classes count.
    full_p = np.log(np.array([0.5, 0.5]))
    full_q = np.log(np.array([0.25, 0.75]))
    assert cl.lumped_kl(full_p, full_q) == pytest.approx(0.5 * np.log(2) + 0.5 * np.log(0.5 / 0.75))
    assert cl.lumped_kl(full_p, full_p) == 0.0
    assert cl.full_kl(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]) + 7.0) == pytest.approx(0.0, abs=1e-12)
    assert cl.full_kl(np.array([0.0, 0.0]), np.array([0.0, np.log(3.0)])) == pytest.approx(direct_kl([0.0, 0.0], [0.0, np.log(3.0)]))


def test_main_report_and_json(tmp_path, base, capsys):
    new = base.copy()
    new[1] += np.linspace(0.2, -0.2, 40, dtype=np.float32)
    a = make_dump(tmp_path / "a.npz", base, meta={"producer": "ref"})
    b = make_dump(tmp_path / "b.npz", new, meta={"producer": "new"})
    out_json = tmp_path / "out.json"
    assert cl.main([a, b, "--json", str(out_json), "--rows", "2"]) == 0
    text = capsys.readouterr().out
    assert "top-1 agreement" in text and "max |logit difference|" in text and "last position, full vocab" in text
    assert "positions with the largest KL" in text and text.count("\n") >= 12
    data = json.loads(out_json.read_text())
    assert data["totals"]["positions"] == 6 and len(data["positions"]) == 6
    assert data["ref_meta"]["producer"] == "ref" and data["new_meta"]["producer"] == "new"
    # No worst-position table with --rows 0, and no raw-logit lines for a log-probability dump.
    c = make_dump(tmp_path / "c.npz", base, as_logprob=True)
    assert cl.main([c, b, "--rows", "0"]) == 0
    text = capsys.readouterr().out
    assert "positions with the largest KL" not in text and "max |logit difference|" not in text and "last position" not in text


def test_main_error_exit_code(tmp_path, base, capsys):
    a = make_dump(tmp_path / "a.npz", base)
    s = make_dump(tmp_path / "s.npz", base[:3])
    assert cl.main([a, s]) == 2
    assert "different number of tokens" in capsys.readouterr().err
    assert cl.main([a, s, "--prefix"]) == 0
    capsys.readouterr()
    assert cl.main([a, str(tmp_path / "no_such_file.npz")]) == 2
    assert "compare_logits: error" in capsys.readouterr().err
