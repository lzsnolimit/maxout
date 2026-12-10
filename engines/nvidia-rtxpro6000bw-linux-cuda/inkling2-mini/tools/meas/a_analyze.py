#!/usr/bin/env python3
"""Measurement A analysis: run-to-run range of the bench_http.py metrics.

Usage: a_analyze.py /content/mx/meas/A [--out a_summary.json]
Reads <A>/<phase>/rep<N>/*.json. For each phase, workload and stream count: min..max and relative range
((max - min) / median) over the repeats of: chunk interval p50 (round time), aggregate decode tokens/s without
TTFT, TTFT p50; for the warm pass and for the cold pass. Repeat 0 of a phase is listed apart for the cold pass
(first use of each shape in a new server process: JIT compilation).
"""
import argparse
import glob
import json
import os
import statistics


def rng(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    med = statistics.median(v)
    return {"n": len(v), "min": min(v), "max": max(v), "median": med,
            "rel_range_pct": (max(v) - min(v)) / med * 100.0 if med else None, "values": v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    cells = {}
    for f in sorted(glob.glob(os.path.join(args.dir, "*", "rep*", "*.json"))):
        phase, rep = f.split(os.sep)[-3], int(f.split(os.sep)[-2][3:])
        with open(f) as fh:
            j = json.load(fh)
        if not j.get("complete"):
            continue
        key = (phase, j["workload"], j["concurrency"])
        for pas in ("cold", "warm"):
            if not j.get(pas):
                continue
            s = j[pas]["summary"]
            g0, g1 = j.get("gpu_before") or {}, j.get("gpu_after") or {}
            cells.setdefault(key, {}).setdefault(pas, []).append({
                "rep": rep, "errors": s["errors"], "round_ms_p50": s["itl_chunk_ms"]["p50"],
                "round_ms_p95": s["itl_chunk_ms"]["p95"],
                "agg_decode_tps": s.get("agg_decode_tps_excl_ttft"), "agg_tps_incl_ttft": s.get("agg_output_tps_incl_ttft"),
                "per_stream_tps_p50": s["per_stream_decode_tps"]["p50"],
                "ttft_ms_p50": s["ttft_ms"]["p50"], "ttft_ms_p95": s["ttft_ms"]["p95"],
                "ttft_ms_max": s["ttft_ms"]["max"],
                "prompt_tokens_p50": s["prompt_tokens"]["p50"], "prompt_tokens_sum": sum(
                    r["prompt_tokens"] or 0 for r in j[pas]["rows"]),
                "cached_tokens_total": s.get("cached_tokens_total"),
                "agg_prefill_est_tps": s.get("agg_prefill_est_tps"),
                "started_utc": j["started_utc"],
                "gpu_mem_before": [g.get("memory_used_mib") for g in g0.get("gpus", [])],
                "gpu_mem_after": [g.get("memory_used_mib") for g in g1.get("gpus", [])]})
    out = []
    for (phase, w, c), d in sorted(cells.items()):
        e = {"phase": phase, "workload": w, "streams": c}
        for pas in ("warm", "cold"):
            rows = sorted(d.get(pas, []), key=lambda r: r["rep"])
            if not rows:
                continue
            sel = rows if pas == "warm" else [r for r in rows if r["rep"] > 0]
            e[pas] = {"reps": [r["rep"] for r in sel], "errors": sum(r["errors"] for r in sel),
                      "prompt_tokens_p50": rows[0]["prompt_tokens_p50"]}
            for m in ("round_ms_p50", "agg_decode_tps", "ttft_ms_p50", "ttft_ms_p95", "ttft_ms_max",
                      "per_stream_tps_p50", "agg_tps_incl_ttft", "agg_prefill_est_tps"):
                e[pas][m] = rng([r[m] for r in sel])
            e[pas]["cached_tokens_total"] = [r["cached_tokens_total"] for r in sel]
            if pas == "cold":
                e["cold_rep0"] = {m: rows[0][m] for m in ("ttft_ms_p50", "ttft_ms_p95", "round_ms_p50")} if rows[0]["rep"] == 0 else None
                # cold prefill rate of the repeat: all prompt tokens / time to the last first token
                e[pas]["prefill_tps_all_prompts_over_max_ttft"] = rng(
                    [r["prompt_tokens_sum"] / (r["ttft_ms_max"] / 1e3) for r in sel if r["ttft_ms_max"]])
        out.append(e)
    text = json.dumps(out, indent=1)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)

    def f(x, nd=2):
        return "-" if x is None else "%.*f" % (nd, x)

    def cell(r, nd=2):
        return "-" if r is None else "%s..%s (%s%%)" % (f(r["min"], nd), f(r["max"], nd), f(r["rel_range_pct"], 1))

    print("| phase | workload | streams | n | round ms p50 min..max (rel range) | agg decode tok/s | TTFT p50 ms warm | TTFT p50 ms cold, reps>=1 | cold prefill tok/s (all prompts / last TTFT) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for e in out:
        w, c = e.get("warm"), e.get("cold")
        print("| %s | %s | %d | %d | %s | %s | %s | %s | %s |" % (
            e["phase"], e["workload"], e["streams"], w["round_ms_p50"]["n"] if w else 0,
            cell(w["round_ms_p50"]) if w else "-", cell(w["agg_decode_tps"], 1) if w else "-",
            cell(w["ttft_ms_p50"], 0) if w else "-", cell(c["ttft_ms_p50"], 0) if c else "-",
            cell(c["prefill_tps_all_prompts_over_max_ttft"], 0) if c else "-"))


if __name__ == "__main__":
    main()
