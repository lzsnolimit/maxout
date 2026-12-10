"""Tests of tools/protocol/verdict.py.

Requirement (docs/PROTOCOL.md section 3 and the review of 2026-12-09, finding B4 and item N4): per cell the
range of each engine over the repeats, the higher engine, and "exceeds" only when the ranges do not overlap,
with 3 or more runs (5 when the gain is under twice the larger range), on an exclusive card, and with prompt
token counts within 0.1 %; the metric of cell D is the warm aggregate decode rate without TTFT.
"""
import contextlib
import io
import json
import pathlib
import sys

sys.dont_write_bytecode = True
PROTOCOL = pathlib.Path(__file__).resolve().parent.parent / "tools" / "protocol"
if str(PROTOCOL) not in sys.path:
    sys.path.insert(0, str(PROTOCOL))
import verdict as v  # noqa: E402


def rec(label, rep, d_warm, w="chat", c=8, m=256, card="exclusive", errors=0, pt=1000, d_all=None, warm=True,
        tool="bench_http 2", pt_in_summary=True):
    cold = {"summary": {"agg_decode_tps_excl_ttft": 1.0, "agg_decode_tps_all_streams": d_all,
                        "agg_prefill_est_tps": 5000.0, "errors": 0},
            "rows": [{"prompt_tokens": pt // 2}, {"prompt_tokens": pt - pt // 2}]}
    if pt_in_summary:
        cold["summary"]["prompt_tokens_total"] = pt
    r = {"tool": tool, "complete": True, "label": label, "rep": rep, "workload": w, "concurrency": c,
         "max_tokens": m, "card": {"status": card}, "cold": cold,
         "warm": {"summary": {"agg_decode_tps_excl_ttft": d_warm, "errors": errors,
                              "per_stream_decode_tps": {"p50": d_warm / c}}} if warm else None}
    return r


def write(dirp, recs):
    dirp.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(recs):
        (dirp / ("%s_rep%d_%d.json" % (r["label"], r["rep"], i))).write_text(json.dumps(r))


def cells_of(recs, metric="d_warm"):
    return v.collect(recs, metric)


def test_exceeds_needs_non_overlap_three_runs_exclusive_card():
    recs = [rec("own", i, x) for i, x in enumerate((110, 112, 111))] + \
           [rec("riv", i, x) for i, x in enumerate((100, 102, 101))]
    out = v.judge_cell(cells_of(recs)[("chat", 8, 256)], "own")
    assert out["verdict"] == "own exceeds" and out["higher"] == "own" and out["flags"] == []
    assert out["ranges"]["own"] == (110, 111, 112, 3) and out["ranges"]["riv"] == (100, 101, 102, 3)
    # without --own: the leader is judged against all others
    assert v.judge_cell(cells_of(recs)[("chat", 8, 256)])["verdict"] == "own exceeds"


def test_overlap_lost_and_close_gain_needs_five_runs():
    over = [rec("own", i, x) for i, x in enumerate((100, 110, 120))] + \
           [rec("riv", i, x) for i, x in enumerate((105, 106, 107))]
    assert v.judge_cell(cells_of(over)[("chat", 8, 256)], "own")["verdict"] == "no provable difference"
    lost = [rec("own", i, x) for i, x in enumerate((90, 91, 92))] + \
           [rec("riv", i, x) for i, x in enumerate((100, 101, 102))]
    out = v.judge_cell(cells_of(lost)[("chat", 8, 256)], "own")
    assert out["verdict"] == "lost (riv above own)" and out["higher"] == "riv"
    # the leader without --own: riv exceeds own
    assert v.judge_cell(cells_of(lost)[("chat", 8, 256)])["verdict"] == "riv exceeds"
    # gain 3 < 2 x range 2: 5 runs needed
    close = [rec("own", i, x) for i, x in enumerate((103, 104, 105))] + \
            [rec("riv", i, x) for i, x in enumerate((100, 101, 102))]
    out = v.judge_cell(cells_of(close)[("chat", 8, 256)], "own")
    assert out["verdict"] == "not claimable (fewer than 5 runs: own,riv)"
    # two runs only
    few = [rec("own", i, x) for i, x in enumerate((110, 111))] + [rec("riv", i, x) for i, x in enumerate((50, 51, 52))]
    assert v.judge_cell(cells_of(few)[("chat", 8, 256)], "own")["verdict"] == "not claimable (fewer than 3 runs: own)"


def test_gates_card_prompt_tokens_and_left_out_runs():
    recs = [rec("own", i, x, card="unverified") for i, x in enumerate((110, 111, 112))] + \
           [rec("riv", i, x, pt=1002) for i, x in enumerate((100, 101, 102))] + \
           [rec("riv", 7, 200.0, card="shared"), rec("riv", 8, 300.0, errors=2), rec("riv", 9, 0, warm=False)]
    out = v.judge_cell(cells_of(recs)[("chat", 8, 256)], "own")
    assert out["verdict"] == ("not claimable (card not proven exclusive (unverified); prompt tokens differ)")
    assert out["flags"] == ["riv: 1 run(s) left out (errors)", "riv: 1 run(s) left out (no value)",
                            "riv: 1 run(s) left out (shared card)", "prompt tokens differ by 0.20 % (1000..1002)"]
    assert out["ranges"]["riv"][3] == 3  # the shared, failed and incomplete runs are not in the range


def test_degenerate_cells():
    only = cells_of([rec("own", 0, 1.0)])[("chat", 8, 256)]
    assert v.judge_cell(only, "own")["verdict"] == "one label only"
    none = cells_of([rec("own", 0, 1.0, warm=False)])[("chat", 8, 256)]
    out = v.judge_cell(none, "own")
    assert out["verdict"] == "no data" and out["higher"] is None
    two = cells_of([rec("a", 0, 1.0), rec("b", 0, 2.0)])[("chat", 8, 256)]
    assert v.judge_cell(two, "own")["verdict"] == "no data for own"


def test_metrics_and_prompt_total_fallback():
    r = rec("own", 0, 80.0, d_all=95.0, pt_in_summary=False)
    assert v.prompt_total(r) == 1000
    assert v.prompt_total({"cold": {"rows": [{"prompt_tokens": None}]}}) is None
    assert v.prompt_total({}) is None
    assert cells_of([r], "d_all_cold")[("chat", 8, 256)]["own"]["values"] == [95.0]
    assert cells_of([r], "p_cold")[("chat", 8, 256)]["own"]["values"] == [5000.0]
    assert cells_of([r], "s_warm")[("chat", 8, 256)]["own"]["values"] == [10.0]
    assert cells_of([r], "d_all_warm")[("chat", 8, 256)]["own"]["left_out"] == {"no value": 1}
    r["cold"]["rows"] = [{"prompt_tokens": None}]
    assert cells_of([r])[("chat", 8, 256)]["own"]["prompt_tokens"] == set()  # counted, no token count


def test_load_report_and_main(tmp_path):
    good = [rec("own", i, x) for i, x in enumerate((110, 112, 111))] + \
           [rec("riv", i, x) for i, x in enumerate((100, 102, 101))] + [rec("riv", 0, 50.0, w="agent16k")]
    write(tmp_path / "a" / "sub", good)
    (tmp_path / "a" / "broken.json").write_text("{")
    (tmp_path / "a" / "other.json").write_text(json.dumps({"tool": "x", "complete": True}))
    (tmp_path / "a" / "list.json").write_text("[1]")
    (tmp_path / "a" / "part.json").write_text(json.dumps(dict(rec("riv", 5, 1.0), complete=False)))
    (tmp_path / "a" / "notes.txt").write_text("x")
    recs = v.load([str(tmp_path / "a")])
    assert len(recs) == 7 and all(r["_file"].endswith(".json") for r in recs)
    lines, result = v.report(v.collect(recs, "d_warm"), "d_warm", "own")
    assert lines[0] == "verdict: metric d_warm (warm), docs/PROTOCOL.md section 3, own label own"
    assert lines[1].startswith("agent16k  c8   m256  riv 50.0..50.0 (median 50.0, n=1) | higher: riv | one label only")
    assert lines[2] == ("chat      c8   m256  own 110.0..112.0 (median 111.0, n=3); riv 100.0..102.0 (median 101.0, "
                        "n=3) | higher: own | own exceeds")
    assert result[1]["ranges"]["own"] == {"min": 110, "median": 111, "max": 112, "n": 3}
    out_json = tmp_path / "v.json"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = v.main([str(tmp_path / "a"), "--own", "own", "--json", str(out_json)])
    assert rc == 0 and "own exceeds" in buf.getvalue()
    assert json.loads(out_json.read_text())["cells"][1]["verdict"] == "own exceeds"
    with contextlib.redirect_stdout(buf):
        assert v.main([str(tmp_path / "a"), "--metric", "p_cold"]) == 0
    lines, _ = v.report(v.collect([rec("own", 0, 1.0, warm=False)], "d_warm"), "d_warm")
    assert lines[1].endswith("own: 1 run(s) left out (no value)") or lines[2].endswith("(no value)")
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert v.main([str(tmp_path / "empty")]) == 2
    assert "no complete bench_http cell JSON" in err.getvalue()
