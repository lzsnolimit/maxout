"""Unit tests of tools/quality/nll_paired.py (synthetic dumps in the format of vllm_nll.py)."""
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools" / "quality"))
import nll_paired as npd  # noqa: E402


def dump(path, names, lengths, tokens, tgt, top, proof_flag):
    meta = {"names": names, "proof": {"sm120_flags": [["Inkling2Experts", proof_flag]], "moe_forward": 5},
            "producer": "vllm fake", "chunk_tokens": 128, "passes": {"A": {"seconds": 1.0}, "B": {"seconds": 2.0}}}
    np.savez(path, tokens=np.asarray(tokens, dtype=np.int32), lengths=np.asarray(lengths, dtype=np.int64),
             tgt_A=np.asarray(tgt[0], dtype=np.float32), tgt_B=np.asarray(tgt[1], dtype=np.float32),
             top_A=np.asarray(top[0], dtype=np.int32), top_B=np.asarray(top[1], dtype=np.int32),
             toplp_A=np.zeros(len(tgt[0]), np.float32), toplp_B=np.zeros(len(tgt[0]), np.float32),
             meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(npd, "BLOCK", 4)
    monkeypatch.setattr(npd, "LONG_MIN", 8)


def make_items(rng):
    names = ["corpus_0_6", "source_0_6", "agent_0_6", "corpus_1_7", "agent_long_13"]
    lengths = [6, 6, 6, 7, 13]
    tokens = rng.integers(0, 5, size=sum(lengths))
    npos = sum(lengths) - len(lengths)
    return names, lengths, tokens, npos


def test_layout_blocks_long_sequences(small):
    unit, src, tok_idx, n_units = npd.layout(["corpus_0", "agent_long_x"], [3, 11])
    # corpus: 2 positions in one unit; agent_long: 10 positions > LONG_MIN=8 -> blocks of 4: 4 + 4 + 2
    assert list(unit) == [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3] and n_units == 4
    assert list(src) == ["corpus"] * 2 + ["agent_long"] * 10
    assert list(tok_idx) == [1, 2] + list(range(4, 14))


def test_check_same_items():
    base = {"meta": {"names": ["a"]}, "lengths": np.array([3]), "tokens": np.array([1, 2, 3])}
    npd.check_same_items(base, dict(base))
    for k, v in (("meta", {"names": ["b"]}), ("lengths", np.array([4])), ("tokens", np.array([1, 2, 4]))):
        other = dict(base)
        other[k] = v
        with pytest.raises(ValueError):
            npd.check_same_items(base, other)


def test_interval_constant_and_mean():
    unit = np.array([0, 0, 1, 2])
    idx = np.random.default_rng(1).integers(0, 3, size=(200, 3))
    r = npd.interval(np.full(4, 0.5), unit, 3, idx)
    assert r == {"point": 0.5, "lo": 0.5, "hi": 0.5}
    vals = np.array([1.0, 3.0, 0.0, 4.0])
    r = npd.interval(vals, unit, 3, idx)
    assert r["point"] == 2.0 and 0.0 <= r["lo"] <= r["hi"] <= 4.0


@pytest.mark.parametrize("d,bb,floor,exp,m", [
    ({"point": 0.0, "lo": -1e-4, "hi": 1e-4}, {"point": 3e-4, "lo": 1e-4, "hi": 5e-4}, 1e-3, npd.INSTRUMENT, 1e-3),
    ({"point": 3e-3, "lo": 2e-3, "hi": 4e-3}, {"point": 0.0, "lo": -2e-4, "hi": 1e-4}, 1e-3, npd.WENT_DOWN, 1e-3),
    ({"point": 5e-4, "lo": 1e-4, "hi": 9e-4}, {"point": 0.0, "lo": -2e-4, "hi": 1e-4}, 1e-3, npd.NO_DROP, 1e-3),
    ({"point": 5e-4, "lo": -1e-3, "hi": 2e-3}, {"point": 0.0, "lo": -2e-4, "hi": 1e-4}, 1e-3, npd.NOT_SHOWN, 1e-3),
    ({"point": 1.5e-3, "lo": 1e-4, "hi": 1.9e-3}, {"point": 0.0, "lo": -2e-3, "hi": 1e-3}, 1e-3, npd.NO_DROP, 2e-3),
])
def test_verdict_rule(d, bb, floor, exp, m):
    v = npd.verdict(d, bb, floor)
    assert v["verdict"] == exp and v["margin"] == pytest.approx(m)


def run_main(tmp_path, shift, noise=0.0, seed=3):
    rng = np.random.default_rng(seed)
    names, lengths, tokens, npos = make_items(rng)
    base = -rng.uniform(0.1, 3.0, size=npos)
    tok_idx = npd.layout(names, lengths)[2]
    actual = tokens[tok_idx]
    top_ok = actual.copy()
    top_bad = (actual + 1) % 5
    jit = rng.normal(0.0, noise, size=npos) if noise else np.zeros(npos)
    dump(tmp_path / "b.npz", names, lengths, tokens, (base, base + jit), (top_ok, top_ok), False)
    dump(tmp_path / "n.npz", names, lengths, tokens, (base - shift, base - shift), (top_bad, top_ok), True)
    return npd.main([str(tmp_path / "n.npz"), str(tmp_path / "b.npz"), str(tmp_path / "r"), "--n-boot", "500"])


def test_main_went_down(tmp_path, small):
    r = run_main(tmp_path, shift=0.01)
    assert r["verdict"]["verdict"] == npd.WENT_DOWN
    s = r["stats"]
    assert s["D"]["point"] == pytest.approx(0.01, abs=1e-6) and s["D_BB"] == {"point": 0.0, "lo": 0.0, "hi": 0.0}
    assert s["acc_native-acc_bf16"]["point"] == pytest.approx(-0.5)
    assert r["bit_equal_passes"] == {"bf16 A==B": True, "native A==B": True}
    assert r["top1_agreement"]["nativeA-bf16A"] == 0.0 and r["top1_agreement"]["nativeB-bf16B"] == 1.0
    assert r["passes"]["bf16_A"]["top1_acc"] == 1.0 and r["passes"]["native_A"]["top1_acc"] == 0.0
    assert set(r["per_source"]) == {"agent", "agent_long", "corpus", "source"}
    assert r["per_source"]["agent_long"]["units"] == 3 and r["per_source"]["corpus"]["positions"] == 11
    assert r["units"] == 7 and r["positions"] == 33
    assert r["pass_seconds"]["native"] == {"A": 1.0, "B": 2.0}
    j = json.loads((tmp_path / "r.json").read_text())
    assert j["verdict"] == r["verdict"]
    md = (tmp_path / "r.md").read_text()
    assert md.startswith("Verdict: **quality went down**") and "| agent_long |" in md


def test_main_no_drop(tmp_path, small):
    r = run_main(tmp_path, shift=0.0, noise=1e-4)
    assert r["verdict"]["verdict"] == npd.NO_DROP and r["verdict"]["margin"] == 1e-3
    assert r["stats"]["D_BB"]["lo"] < 0.0 < r["stats"]["D_BB"]["hi"]
    assert r["bit_equal_passes"]["bf16 A==B"] is False


def test_main_second_step_size(tmp_path, small):
    rng = np.random.default_rng(5)
    names, lengths, tokens, npos = make_items(rng)
    base = -rng.uniform(0.1, 3.0, size=npos)
    actual = tokens[npd.layout(names, lengths)[2]]
    z = np.zeros(npos)
    dump(tmp_path / "b1.npz", names, lengths, tokens, (base, z), (actual, actual), False)
    dump(tmp_path / "n1.npz", names, lengths, tokens, (base - 0.02, z), (actual, actual), True)
    dump(tmp_path / "b2.npz", names, lengths, tokens, (base - 0.001, z), (actual, actual), False)
    dump(tmp_path / "n2.npz", names, lengths, tokens, (base - 0.03, z), (actual, actual), True)
    r = npd.main([str(tmp_path / "n1.npz"), str(tmp_path / "b1.npz"), str(tmp_path / "r2"), "--n-boot", "200",
                  "--second", str(tmp_path / "n2.npz"), str(tmp_path / "b2.npz")])
    s = r["stats"]
    assert s["D_BB"]["point"] == pytest.approx(0.001, abs=1e-6) and s["D_NN"]["point"] == pytest.approx(0.01, abs=1e-6)
    assert s["D"]["point"] == pytest.approx(0.0245, abs=1e-6)
    assert r["verdict"]["verdict"] == npd.INSTRUMENT
    assert r["chunk_tokens"] == [128, 128] and len(r["proof"]["native"]) == 2
    bad = dict(npd.load(tmp_path / "b1.npz"))
    bad["tokens"] = bad["tokens"] + 1
    with pytest.raises(ValueError):
        npd.combine(npd.load(tmp_path / "b1.npz"), bad)
