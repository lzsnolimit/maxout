"""Unit tests of tools/meas/a_analyze.py and tools/meas/b_analyze.py on small hand-made inputs."""
import json
import pickle
import runpy
import sys

import numpy as np
import pytest

from test_meas_fakes import MEAS, load

A_SCRIPT = str(MEAS / "a_analyze.py")
B_SCRIPT = str(MEAS / "b_analyze.py")
B_NVFP4, B_MXFP8 = 4478984, 8211456


def run_main(monkeypatch, capsys, script, args):
    monkeypatch.setattr(sys, "argv", [script] + args)
    runpy.run_path(script, run_name="__main__")
    return capsys.readouterr().out


# ---------------------------------------------------------------------------
# a_analyze.py
# ---------------------------------------------------------------------------

def summ(round_p50, tps, ttft_p50, ttft_max, errors=0):
    return {"errors": errors, "itl_chunk_ms": {"p50": round_p50, "p95": round_p50 + 1},
            "agg_decode_tps_excl_ttft": tps, "agg_output_tps_incl_ttft": None if tps is None else tps / 2,
            "per_stream_decode_tps": {"p50": 7.0}, "ttft_ms": {"p50": ttft_p50, "p95": ttft_p50 + 5, "max": ttft_max},
            "prompt_tokens": {"p50": 120}, "cached_tokens_total": 64, "agg_prefill_est_tps": 1000.0}


def put(root, phase, rep, name, j):
    d = root / phase / ("rep%d" % rep)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(j))


def a_file(conc, cold=None, warm=None, complete=True, gpu=True):
    rows = [{"prompt_tokens": 100}, {"prompt_tokens": None}, {"prompt_tokens": 50}]
    j = {"complete": complete, "workload": "chat", "concurrency": conc, "started_utc": "2026-12-09T00:00:00Z"}
    if gpu:
        j["gpu_before"] = {"gpus": [{"memory_used_mib": 100}]}
        j["gpu_after"] = {"gpus": [{"memory_used_mib": 200}]}
    for k, s in (("cold", cold), ("warm", warm)):
        if s is not None:
            j[k] = {"summary": s, "rows": rows}
    return j


def test_a_analyze_ranges_rep0_and_table(tmp_path, monkeypatch, capsys):
    root = tmp_path / "A"
    # phase p1, 4 streams, repeats 0..2: warm uses all repeats, cold drops repeat 0 (listed apart)
    put(root, "p1", 0, "x.json", a_file(4, cold=summ(50, 80.0, 900, 1500), warm=summ(10, 100.0, 300, 400)))
    put(root, "p1", 1, "x.json", a_file(4, cold=summ(14, 90.0, 600, 1000), warm=summ(12, 110.0, 310, 400)))
    put(root, "p1", 2, "x.json", a_file(4, cold=summ(16, 95.0, 700, 750, errors=2), warm=summ(11, 90.0, 290, 400)))
    put(root, "p1", 3, "x.json", a_file(4, cold=summ(1, 1.0, 1, 1), complete=False))       # incomplete: skipped
    # phase p2: cold only, first repeat 1, decode rate missing, round time 0 (no relative range), TTFT max 0
    put(root, "p2", 1, "y.json", a_file(16, cold=summ(0, None, 500, 0), gpu=False))
    out_file = tmp_path / "a.json"
    text = run_main(monkeypatch, capsys, A_SCRIPT, [str(root), "--out", str(out_file)])
    out = json.loads(out_file.read_text())
    assert [(e["phase"], e["streams"]) for e in out] == [("p1", 4), ("p2", 16)]
    p1 = out[0]
    w = p1["warm"]
    assert w["reps"] == [0, 1, 2] and w["errors"] == 0 and w["prompt_tokens_p50"] == 120
    assert w["round_ms_p50"] == {"n": 3, "min": 10, "max": 12, "median": 11, "rel_range_pct": 2 / 11 * 100,
                                 "values": [10, 12, 11]}
    assert w["agg_decode_tps"]["rel_range_pct"] == pytest.approx(20 / 100 * 100)
    assert w["cached_tokens_total"] == [64, 64, 64]
    c = p1["cold"]
    assert c["reps"] == [1, 2] and c["errors"] == 2
    assert c["round_ms_p50"]["values"] == [14, 16] and c["round_ms_p50"]["median"] == 15
    assert p1["cold_rep0"] == {"ttft_ms_p50": 900, "ttft_ms_p95": 905, "round_ms_p50": 50}
    # 150 prompt tokens over the last first token (1.0 s and 0.75 s)
    assert c["prefill_tps_all_prompts_over_max_ttft"]["values"] == [150.0, 200.0]
    p2 = out[1]
    assert "warm" not in p2 and p2["cold_rep0"] is None
    assert p2["cold"]["agg_decode_tps"] is None and p2["cold"]["round_ms_p50"]["rel_range_pct"] is None
    assert p2["cold"]["prefill_tps_all_prompts_over_max_ttft"] is None
    lines = text.splitlines()
    assert lines[0].startswith("| phase | workload | streams | n |")
    assert lines[2] == ("| p1 | chat | 4 | 3 | 10.00..12.00 (18.2%) | 90.0..110.0 (20.0%) | 290..310 (6.7%) "
                        "| 600..700 (15.4%) | 150..200 (28.6%) |")
    assert lines[3] == "| p2 | chat | 16 | 0 | - | - | - | 500..500 (0.0%) | - |"
    # without --out: only the table
    assert run_main(monkeypatch, capsys, A_SCRIPT, [str(root)]) == text


def test_a_analyze_rng():
    mod = load(A_SCRIPT, "a_analyze_t")
    assert mod.rng([None, None]) is None
    assert mod.rng([0, 0])["rel_range_pct"] is None
    assert mod.rng([2, None, 4])["values"] == [2, 4]


# ---------------------------------------------------------------------------
# b_analyze.py
# ---------------------------------------------------------------------------

def visit_of(layer, p):
    """Visit index of (layer, pass) in the order of the model: L0-5, core L6-17 three times, L18-23."""
    if layer < 6:
        return layer
    if layer < 18:
        return 6 + 12 * p + (layer - 6)
    return layer + 24


def ids_two_rows():
    """48 x 2 x 8 expert ids. Row 0: experts 0-7, row 1: experts 4-11 (12 distinct per application).
    Exceptions: L20-23 (visits 44-47) row 1 = 0-7 (8 distinct); L6 pass 1 (visit 18) row 0 = 2-9 (10 distinct)."""
    ids = np.zeros((48, 2, 8), dtype=np.uint8)
    ids[:, 0] = np.arange(8)
    ids[:, 1] = np.arange(4, 12)
    ids[44:, 1] = np.arange(8)
    ids[visit_of(6, 1), 0] = np.arange(2, 10)
    return ids


def distinct(ids):
    return np.array([len(np.unique(a)) for a in ids], dtype=np.int16)


def rec(rnd, t0, ids, pos, rd=None, keep_ids=True):
    d = distinct(ids)
    r = {"round": rnd, "t0": t0, "T": ids.shape[1], "visit": np.arange(48, dtype=np.int16), "distinct": d,
         "route_distinct": d.copy() if rd is None else rd, "pos": np.asarray(pos, dtype=np.int32)}
    if keep_ids:
        r["ids"] = ids
    return r


def bench(root, tag, name, pmin):
    d = root / "bench" / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps({"cold": {"summary": {
        "prompt_tokens": {"min": pmin, "p50": 300}, "errors": 0, "agg_decode_tps_excl_ttft": 12.5,
        "itl_chunk_ms": {"p50": 40.0}}}}))


def b_dir(tmp_path, c1_route=None):
    root = tmp_path / "B"
    (root / "hook").mkdir(parents=True)
    ids2 = ids_two_rows()
    recs = []
    # cell c2 (2 streams, t 100..200): 8 consecutive decode rounds; route check differs in one application
    for i in range(8):
        rd = distinct(ids2)
        if i == 3:
            rd[5] = 99
        recs.append(rec(10 + i, 110.0 + i, ids2, [60, 61], rd))
    recs.append(rec(30, 150.0, ids2, [10, 61]))                       # position below the prompt: prefill
    recs.append(rec(31, 151.0, ids2, [60, 61], keep_ids=False))       # no ids (too many rows): not used
    recs.append(rec(32, 152.0, np.zeros((48, 5, 8), dtype=np.uint8), [60] * 5))   # 5 rows, one round only
    recs.append({"round": 33, "t0": 153.0, "T": 2})                   # no MoE application: not in the histogram
    recs.append(rec(34, 250.0, ids2, [60, 61]))                       # outside both cells
    # cell c1 (1 stream, t 300..400): 8 rounds with gaps in the round numbers
    ids1 = np.tile(np.arange(8, dtype=np.uint8), (48, 1, 1))
    for i in range(8):
        rd = None if c1_route is None else np.full(48, c1_route, dtype=np.int16)
        recs.append(rec(100 + 2 * i, 300.0 + i, ids1, [70], rd))
    recs = recs[::-1]
    with open(root / "hook" / "exp_1_000001.pkl", "wb") as f:
        pickle.dump(recs[:7], f)
    with open(root / "hook" / "exp_1_000002.pkl", "wb") as f:
        pickle.dump(recs[7:], f)
    (root / "cells.txt").write_text("noise line\nCELL c2 chat 2 8 100.0 200.0\nCELL short\n"
                                    "CELL c1 code 1 8 300.0 400.0\nCELL c0 chat 4 8 500.0 600.0\n")
    bench(root, "c2", "a.json", 50)
    bench(root, "c2", "b.json", 45)
    bench(root, "c1", "a.json", 70)
    return root


def run_b(monkeypatch, capsys, root, extra=()):
    out_file = root / "summary.json"
    run_main(monkeypatch, capsys, B_SCRIPT, [str(root), "--out", str(out_file)] + list(extra))
    return json.loads(out_file.read_text())


def test_b_visit_layer_pass_and_uniform():
    mod = load(B_SCRIPT, "b_analyze_t")
    got = [mod.visit_layer_pass(v) for v in range(48)]
    assert got[:6] == [(i, 0) for i in range(6)]
    assert got[6] == (6, 0) and got[17] == (17, 0) and got[18] == (6, 1) and got[41] == (17, 2)
    assert got[42:] == [(18, 0), (19, 0), (20, 0), (21, 0), (22, 0), (23, 0)]
    assert [visit_of(*lp) for lp in got] == list(range(48))
    assert mod.uniform_distinct(1) == 8.0 and mod.uniform_distinct(2) == 15.5
    assert mod.stats([]) is None and mod.pct([], 50) is None


def test_b_analyze_counts_bytes_and_floor(tmp_path, monkeypatch, capsys):
    root = b_dir(tmp_path)
    out = run_b(monkeypatch, capsys, root)
    assert out["records"] == 21
    assert [c["tag"] for c in out["cells"]] == ["c2", "c1", "c0"]
    c2 = out["cells"][0]
    assert c2["bench"] == {"errors": 0, "agg_decode_tps_excl_ttft": 12.5, "itl_p50_ms": 40.0, "prompt_tokens_p50": 300}
    assert c2["rows_histogram"] == {"2": 10, "5": 1}
    (e,) = c2["decode"]
    assert (e["rows"], e["rounds"]) == (2, 8)
    # per round: 43 NVFP4 applications with 12 experts, 1 with 10, 4 MXFP8 applications with 8
    assert e["distinct_per_application"] == {"n": 384, "mean": 558 / 48, "min": 8.0, "p10": 10.0, "p50": 12.0,
                                             "p90": 12.0, "max": 12.0}
    want_bytes = (43 * 12 + 10) * B_NVFP4 + 4 * 8 * B_MXFP8
    assert want_bytes == 2618712176
    assert e["expert_bytes_per_round"]["mean"] == want_bytes and e["expert_bytes_per_round"]["max"] == want_bytes
    assert e["uniform_distinct"] == 15.5
    assert e["uniform_expert_bytes"] == 15.5 * (44 * B_NVFP4 + 4 * B_MXFP8) == 3563777360
    assert e["ratio_to_uniform"] == pytest.approx((558 / 48) / 15.5)
    assert e["bytes_ratio_to_uniform"] == pytest.approx(2618712176 / 3563777360)
    assert e["floor_ms_at_1536GBps_mean"] == pytest.approx(2618712176 / 1536e9 * 1e3)
    assert e["by_visit_mean"][visit_of(6, 1)] == 10.0 and e["by_visit_mean"][44] == 8.0
    g = e["by_group"]
    assert g["prelude_L0-5"]["n"] == 48 and g["prelude_L0-5"]["mean"] == 12.0
    assert g["core_pass1_L6-17"]["mean"] == (11 * 12 + 10) / 12 and g["core_pass0_L6-17"]["mean"] == 12.0
    assert g["coda_L18-19_nvfp4"]["n"] == 16 and g["coda_L20-23_mxfp8"]["mean"] == 8.0
    ov = e["pass_overlap_same_layer_row"]
    # layer 6: pass 1 row 0 shares 6 of 8 with passes 0 and 2; the 11 other layers share all 8
    assert ov["p0_p1"] == pytest.approx(95 / 12) and ov["p1_p2"] == pytest.approx(95 / 12)
    assert ov["p0_p2"] == 8.0 and ov["all3"] == pytest.approx(95 / 12)
    assert ov["union3"] == pytest.approx(97 / 12) and ov["round_union3"] == 12.0
    assert ov["round_sum3"] == pytest.approx(430 / 12)
    assert ov["per_layer_p0_p1"][0] == 7.0 and ov["per_layer_p0_p1"][1:] == [8.0] * 11
    assert e["same_row_next_round_shared_of_8"] == 8.0
    c1 = out["cells"][1]
    (e1,) = c1["decode"]
    assert (e1["rows"], e1["rounds"]) == (1, 8) and e1["uniform_distinct"] == 8.0
    assert e1["expert_bytes_per_round"]["mean"] == 8 * (44 * B_NVFP4 + 4 * B_MXFP8)
    assert "same_row_next_round_shared_of_8" not in e1                  # round numbers with gaps
    c0 = out["cells"][2]
    assert c0["decode"] == [] and "bench" not in c0 and c0["rows_histogram"] == {}
    # the check of the route kernel: one application of 768 differs
    assert out["route_kernel_check"] == {"apps": 768, "mismatch": 1, "not_checked": 0}


def test_b_analyze_any_rows_and_stdout(tmp_path, monkeypatch, capsys):
    root = b_dir(tmp_path)
    monkeypatch.setattr(sys, "argv", [B_SCRIPT, str(root), "--any-rows"])
    runpy.run_path(B_SCRIPT, run_name="__main__")
    out = json.loads(capsys.readouterr().out)
    # the 5-row round is a group of 1 (fewer than 8 rounds): no entry
    assert [e["rows"] for e in out["cells"][0]["decode"]] == [2]


def test_b_analyze_visit_order_assertion(tmp_path, monkeypatch, capsys):
    root = b_dir(tmp_path)
    with open(root / "hook" / "exp_1_000003.pkl", "wb") as f:
        r = rec(18, 118.5, ids_two_rows(), [60, 61])
        r["visit"] = r["visit"][::-1].copy()
        pickle.dump([r], f)
    with pytest.raises(AssertionError, match="visit order"):
        run_b(monkeypatch, capsys, root)


def test_b_analyze_route_check_not_run_is_not_a_mismatch(tmp_path, monkeypatch, capsys):
    root = b_dir(tmp_path, c1_route=-1)
    out = run_b(monkeypatch, capsys, root)
    # cell 1 (8 rounds x 48 applications) has route_distinct == -1: not checked; the one real mismatch stays
    assert out["route_kernel_check"] == {"apps": 384, "mismatch": 1, "not_checked": 384}
