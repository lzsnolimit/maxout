"""Unit tests of tools/meas/c_compare.py with the numpy-backed fake torch and a fake safetensors module."""
import json
import pickle
import runpy
import sys
import types

import numpy as np
import pytest

import test_meas_fakes as fk

SCRIPT = str(fk.MEAS / "c_compare.py")
HID = 2304          # hidden size (fixed in c_compare.py)
VOCAB, VPAD, CAP = 80, 96, 30.0


@pytest.fixture
def torch(monkeypatch):
    t = fk.make_torch()
    monkeypatch.setitem(sys.modules, "torch", t)
    return t


@pytest.fixture
def cc(torch):
    return fk.load(SCRIPT, "c_compare_t")


def bf16(a):
    return fk.bits_to_bf16(fk.bf16_to_bits(np.asarray(a, dtype=np.float32)))


def weights(seed=3):
    return bf16(np.random.default_rng(seed).normal(0, 0.05, size=(VPAD, HID)))


def ref_logits(bits, w):
    """Independent reference: BF16 bits -> FP32, unembedding (first VOCAB rows), soft cap."""
    h = fk.bits_to_bf16(bits).astype(np.float64)
    return np.tanh((h @ w[:VOCAB].astype(np.float64).T) / CAP) * CAP


def hidden_bits(rows, seed):
    return fk.bf16_to_bits(bf16(np.random.default_rng(seed).normal(0, 2.0, size=(rows, HID))))


@pytest.fixture
def unembed(torch, cc, monkeypatch, tmp_path):
    w = weights()
    opened = []

    class Safe:
        def __init__(self, path, framework):
            opened.append((path, framework))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_tensor(self, name):
            assert name == "model.llm.unembed.weight"
            return fk.FT(w, torch.bfloat16)

    monkeypatch.setitem(sys.modules, "safetensors", types.SimpleNamespace(safe_open=Safe))
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"text_config": {"final_logit_softcapping": CAP, "unpadded_vocab_size": VOCAB}}))
    un = cc.Unembed(str(tmp_path / "model.safetensors"), str(cfg))
    un.opened, un.w_np, un.cfg = opened, w, str(cfg)
    return un


def test_split_segments(cc):
    segs = cc.split_segments(np.array([5, 6, 7, 0, 1, 9]))
    assert [s.tolist() for s in segs] == [[0, 1, 2], [3, 4], [5]]


def test_unembed_logits_and_token_diff(cc, unembed):
    assert (unembed.cap, unembed.vocab) == (CAP, VOCAB) and unembed.opened[0][1] == "pt"
    bits = hidden_bits(3, 1)
    got = unembed.logits(bits).numpy()
    assert got.shape == (3, VOCAB) and np.allclose(got, ref_logits(bits, unembed.w_np), atol=1e-4)
    assert cc.token_diff([1, 2, 3], [1, 5, 3, 4]) == {"n": 3, "changed": 1, "first_changed": 1}
    assert cc.token_diff([1, 2], [1, 2]) == {"n": 2, "changed": 0, "first_changed": None}
    assert cc.token_diff(None, [1]) is None and cc.token_diff([], [1]) is None
    assert cc.stats([]) is None
    assert cc.stats([1.0, 3.0]) == pytest.approx({"n": 2, "mean": 2.0, "p50": 2.0, "p99": 2.98, "max": 3.0})


def test_compare_metrics(cc, unembed):
    a = hidden_bits(5, 1)
    b = a.copy()
    b[1] = hidden_bits(1, 2)[0]                    # rows 1 and 4 differ, rows 0, 2, 3 are bit-identical
    b[4, :10] = 0
    m = cc.compare(unembed, a, b, chunk=2)         # 3 chunks
    la, lb = ref_logits(a, unembed.w_np), ref_logits(b, unembed.w_np)
    assert np.allclose(m["maxabs"], np.abs(la - lb).max(1), atol=1e-4)
    pa = la - np.log(np.exp(la).sum(1, keepdims=True))
    pb = lb - np.log(np.exp(lb).sum(1, keepdims=True))
    assert np.allclose(m["kl_ab"], (np.exp(pa) * (pa - pb)).sum(1), atol=1e-6)
    assert np.allclose(m["kl_ba"], (np.exp(pb) * (pb - pa)).sum(1), atol=1e-6)
    ta, tb = np.argsort(-la, 1)[:, :5], np.argsort(-lb, 1)[:, :5]
    assert m["top1"].tolist() == (ta[:, 0] == tb[:, 0]).tolist()
    ov = np.array([len(set(x) & set(y)) for x, y in zip(ta, tb)])
    assert m["top5_overlap"].tolist() == pytest.approx((ov / 5).tolist())
    assert m["top5_set"].tolist() == (ov == 5).tolist()
    assert m["top1_a_in_top5_b"].tolist() == [ta[i, 0] in tb[i] for i in range(5)]
    assert m["hidden_bit_identical"].tolist() == [True, False, True, True, False]
    assert m["maxabs"][[0, 2, 3]].tolist() == [0.0, 0.0, 0.0] and m["kl_ab"][0] == 0.0
    assert m["maxabs"][1] > 0


# --- a vLLM path directory and an HF path directory -------------------------------------------------------

L_S = 40
IDS_S = list(range(100, 100 + L_S))
IDS_LONG = list(range(2049))


def truth(seed=1):
    return hidden_bits(L_S, seed)


def vllm_dir(tmp_path, w):
    """Path "native": pass split (prefix request t 10..11, full request t 20..21) and pass single (t 30..31)."""
    d = tmp_path / "native"
    (d / "hook").mkdir(parents=True)
    H = truth()
    other = hidden_bits(2, 9)

    def npz(name, t0, pos, ids, h, last=None):
        np.savez(d / "hook" / name, t0=t0, ids=np.asarray(ids, dtype=np.int32), pos=np.asarray(pos, dtype=np.int32),
                 hidden_bf16_bits=h, last_logits=np.zeros(VOCAB, np.float32) if last is None else last)

    # split, prefix request: positions 0..31 (last row is not the end of the sequence: no engine logits)
    npz("h_1_0000001.npz", 10.5, range(32), IDS_S[:32], H[:32])
    # single: another sequence (ids differ) at positions 7, 8, then the whole sequence; engine logits of the end
    last = ref_logits(H[-1:], w)[0].astype(np.float32)
    last[3] += 0.25
    npz("h_1_0000002.npz", 30.5, [7, 8] + list(range(L_S)), [1, 2] + IDS_S, np.concatenate([other, H]), last)
    npz("h_1_0000003.npz", 50.0, range(L_S), IDS_S, hidden_bits(L_S, 5))          # outside every window
    recs = [
        # split, full request: positions 30..39 (30, 31 seen twice), a segment past the end (50, 51)
        {"t0": 20.5, "hid_ids": np.asarray(IDS_S[30:] + [0, 0], np.int32),
         "hid_pos": np.asarray(list(range(30, 40)) + [50, 51], np.int32),
         "hidden_bf16_bits": np.concatenate([H[30:], other])},
        # no ids (input given as embeddings): accepted without the id check; positions 38, 39 seen again
        {"t0": 21.04, "hid_ids": np.zeros((0,), np.int32), "hid_pos": np.asarray([38, 39], np.int32),
         "hidden_bf16_bits": H[38:]},
        {"t0": 20.7, "T": 300},                                                      # no hidden state
    ]
    with open(d / "hook" / "exp_1_000001.pkl", "wb") as f:
        pickle.dump(recs, f)
    client = {"passes": {
        "single": {"requests": {"s": {"t0": 30.0, "t1": 31.0, "tokens": [1, 2, 3, 4]},
                                "long": {"t0": 40.0, "t1": 41.0, "tokens": None}}},
        "split": {"requests": {"s": {"t0": 20.0, "t1": 21.0, "tokens": [1, 2, 3, 4],
                                     "prefix_request": {"t0": 10.0, "t1": 11.0}},
                               "long": {"t0": 42.0, "t1": 43.0}}}}}
    (d / "client.json").write_text(json.dumps(client))
    (d / "hook_counters.json").write_text(json.dumps({"model_forward": 3}))
    return d, H


def hf_dir(tmp_path, w, H):
    d = tmp_path / "hf"
    d.mkdir()
    hb = H.copy()
    hb[3] = hidden_bits(1, 7)[0]                  # one position differs from the vLLM path
    np.savez(d / "s.hidden.npz", ids=np.asarray(IDS_S, np.int32), hidden_bf16_bits=hb,
             last_logits=ref_logits(hb[-1:], w)[0].astype(np.float32))
    np.savez(d / "s.npz", greedy_tokens=np.asarray([1, 2, 9, 4, 5], np.int32))
    hl = np.zeros((len(IDS_LONG), HID), np.int16)
    np.savez(d / "long.hidden.npz", ids=np.asarray(IDS_LONG, np.int32), hidden_bf16_bits=hl,
             last_logits=np.zeros(VOCAB, np.float32))
    np.savez(d / "long.npz", top_val=np.zeros(1))
    (d / "hf_run.json").write_text(json.dumps({"experts": {"modules": 24}}))
    return d, hb


def seqs_file(tmp_path):
    p = tmp_path / "seqs.json"
    p.write_text(json.dumps({"seqs": [{"name": "s", "ids": IDS_S}, {"name": "long", "ids": IDS_LONG}]}))
    return p


def test_vllm_path_hidden_assembly(cc, unembed, tmp_path):
    d, H = vllm_dir(tmp_path, unembed.w_np)
    seq = {"name": "s", "ids": IDS_S}
    p = cc.VllmPath("native", str(d), [seq])
    assert p.passes() == ["single", "split"] and p.counters == {"model_forward": 3}
    Hs, filled, last, twice = p.hidden("split", seq)
    assert np.array_equal(Hs, H) and filled == L_S and last is None and twice == 4    # 30, 31, 38, 39
    assert p.hidden("split", seq) is p.cache[("split", "s")]                            # cached
    H1, filled1, last1, twice1 = p.hidden("single", seq)
    assert np.array_equal(H1, H) and filled1 == L_S and twice1 == 0
    assert last1[3] == pytest.approx(ref_logits(H[-1:], unembed.w_np)[0, 3] + 0.25, abs=1e-5)
    assert list(p.cache) == [("single", "s")]                                           # only the last entry kept
    assert p.tokens("single", seq) == [1, 2, 3, 4]
    Hl, fl, _, _ = p.hidden("single", {"name": "long", "ids": IDS_LONG})
    assert fl == 0 and not Hl.any()


def test_hf_path(cc, unembed, tmp_path):
    d, hb = hf_dir(tmp_path, unembed.w_np, truth())
    p = cc.HfPath("hf", str(d))
    assert p.passes() == ["single"] and p.counters == {"experts": {"modules": 24}}
    h, filled, last, twice = p.hidden("single", {"name": "s", "ids": IDS_S})
    assert np.array_equal(h, hb) and filled == L_S and twice == 0 and last.shape == (VOCAB,)
    assert p.tokens("single", {"name": "s"}) == [1, 2, 9, 4, 5]
    assert p.tokens("single", {"name": "long"}) is None
    assert cc.HfPath("x", str(tmp_path)).counters == {}
    with pytest.raises(AssertionError):
        p.hidden("single", {"name": "s", "ids": IDS_S[::-1]})


def test_main_report_and_reference_files(unembed, tmp_path, monkeypatch, capsys):
    w = unembed.w_np
    dv, H = vllm_dir(tmp_path, w)
    dh, hb = hf_dir(tmp_path, w, H)
    ref, out = tmp_path / "ref", tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", [
        "c_compare.py", "--seqs", str(seqs_file(tmp_path)), "--weights", "m.safetensors", "--config", unembed.cfg,
        "--vllm", "native=%s" % dv, "--hf", "hf=%s" % dh, "--pair", "native:single,hf:single",
        "--pair", "native:split,native:single", "--pair", "hf:single,hf:single", "--ref-out", str(ref),
        "--out", str(out)])
    runpy.run_path(SCRIPT, run_name="__main__")
    res = json.loads(out.read_text())
    assert (res["device"], res["softcap"], res["vocab"]) == ("cpu", CAP, VOCAB)
    nat = res["paths"]["native"]
    assert nat["counters"] == {"model_forward": 3}
    assert nat["passes"]["single"]["sequences_complete"] == 1 and nat["passes"]["single"]["sequences"] == 2
    assert nat["passes"]["split"]["positions_seen_twice"] == 4
    chk = nat["passes"]["single"]["logits_function_check_max_abs_diff_vs_engine"]
    assert chk["n"] == 1 and chk["max"] == pytest.approx(0.25, abs=1e-4)                # the offset of the fake engine
    assert nat["passes"]["split"]["logits_function_check_max_abs_diff_vs_engine"] is None
    hf = res["paths"]["hf"]["passes"]["single"]
    assert hf["sequences_complete"] == 2 and hf["logits_function_check_max_abs_diff_vs_engine"]["max"] < 1e-4
    # pair 1: native single against HF, short group only (the long sequence is incomplete in vLLM)
    p1 = res["pairs"][0]
    assert (p1["a"], p1["b"]) == ("native:single", "hf:single") and list(p1["groups"]) == ["short_512_2048"]
    g = p1["groups"]["short_512_2048"]
    la, lb = ref_logits(H, w), ref_logits(hb, w)
    assert (g["sequences"], g["positions"]) == (1, L_S)
    assert g["positions_hidden_bit_identical"] == pytest.approx(39 / 40)
    assert g["max_abs_logit_diff"]["max"] == pytest.approx(np.abs(la - lb).max(), abs=1e-4)
    assert g["top1_agreement"] == pytest.approx(np.mean(la.argmax(1) == lb.argmax(1)))
    assert g["top1_disagree_positions"] == int((la.argmax(1) != lb.argmax(1)).sum())
    assert g["greedy_256"] == {"sequences": 1, "sequences_with_change": 1, "changed_tokens_total": 1,
                               "tokens_total": 4, "first_changed_index": [2]}
    assert p1["per_sequence"][0]["name"] == "s" and p1["per_sequence"][0]["greedy"]["first_changed"] == 2
    assert p1["per_sequence"][1] == {"name": "long", "skipped": "incomplete", "a": 0, "b": len(IDS_LONG)}
    # pair 2: the same hidden states on both sides
    g2 = res["pairs"][1]["groups"]["short_512_2048"]
    assert g2["positions_hidden_bit_identical"] == 1.0 and g2["max_abs_logit_diff"]["max"] == 0.0
    assert g2["kl_a_b_nats"]["max"] == 0.0 and g2["top5_same_set"] == 1.0
    assert g2["greedy_256"]["sequences_with_change"] == 0
    # pair 3: HF against itself; the long sequence has no greedy tokens (no token comparison)
    g3 = res["pairs"][2]["groups"]
    assert g3["long_16384"]["positions"] == len(IDS_LONG) and g3["long_16384"]["greedy_256"] is None
    assert res["pairs"][2]["per_sequence"][1]["greedy"] is None
    # reference files: top 64 of every position, engine-independent last logits, greedy tokens
    z = np.load(ref / "native" / "s.npz")
    assert z["ids"].tolist() == IDS_S and z["top_idx"].shape == (L_S, 64) and z["top_idx"].dtype == np.int32
    assert z["top_idx"][:, 0].tolist() == la.argmax(1).tolist()
    assert np.allclose(z["top_val"][:, 0], la.max(1), atol=1e-4)
    assert np.allclose(z["last_logits"], la[-1], atol=1e-4) and z["greedy_tokens"].tolist() == [1, 2, 3, 4]
    zh = np.load(ref / "native" / "s.hidden.npz")
    assert np.array_equal(zh["hidden_bf16_bits"], H)
    assert (ref / "hf" / "long.npz").exists() and np.load(ref / "hf" / "long.npz")["greedy_tokens"].size == 0
    assert not (ref / "hf" / "s.hidden.npz").exists()             # no hidden copy for the HF path
    assert not (ref / "native" / "long.npz").exists()             # incomplete sequence
    text = capsys.readouterr().out
    assert "native:single vs hf:single" in text and text.startswith("native {")
