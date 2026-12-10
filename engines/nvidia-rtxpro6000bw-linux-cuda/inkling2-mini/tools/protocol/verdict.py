#!/usr/bin/env python3
"""Claim verdict of docs/PROTOCOL.md section 3 over the cell JSON files of baselines/bench_http.py.

Standard library only. For each cell (workload, streams, max_tokens) and engine label it gives the range
min..max of one metric over the repeats, the label with the highest median, and the verdict:

  exceeds                  the minimum of the leader (or of --own) is above the maximum of every other label,
                           with enough repeats (3; 5 when the gain is under twice the larger range), every
                           counted run on an exclusive card, and the prompt token counts of the labels within
                           0.1 % of each other.
  not claimable (...)      the ranges do not overlap, but a gate above fails (the reason is given).
  lost                     only with --own: the best rival's minimum is above the maximum of --own.
  no provable difference   otherwise.

Runs that are left out of the ranges (and counted per reason): no value of the metric, errors in the pass of
the metric, a card marked "shared". A run whose card is "unverified" or "off" (no process check) is counted,
but it blocks "exceeds".

Metrics (all: higher is better):
  d_warm      warm agg_decode_tps_excl_ttft: protocol cell D, version 1 (the default)
  d_all_cold  cold agg_decode_tps_all_streams: the window in which all streams decode (PROTOCOL.md proposal)
  d_all_warm  warm agg_decode_tps_all_streams
  p_cold      cold agg_prefill_est_tps: protocol cell P (prompt tokens of all streams / last first token)
  s_warm      warm per-stream decode tokens/s p50: protocol cell S

  python3 verdict.py RESULT_DIR [RESULT_DIR ...] [--own LABEL] [--metric d_warm] [--json out.json]
"""

import argparse
import json
import os
import statistics
import sys

METRICS = {
    "d_warm": ("warm", lambda s: s.get("agg_decode_tps_excl_ttft")),
    "d_all_cold": ("cold", lambda s: s.get("agg_decode_tps_all_streams")),
    "d_all_warm": ("warm", lambda s: s.get("agg_decode_tps_all_streams")),
    "p_cold": ("cold", lambda s: s.get("agg_prefill_est_tps")),
    "s_warm": ("warm", lambda s: (s.get("per_stream_decode_tps") or {}).get("p50")),
}
PROMPT_TOL = 0.001
MIN_RUNS, MIN_RUNS_CLOSE = 3, 5


def load(dirs):
    """Complete bench_http cell records under the directories (recursive)."""
    recs = []
    for d in dirs:
        for root, _, files in os.walk(d):
            for name in sorted(files):
                if not name.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(root, name), encoding="utf-8") as f:
                        r = json.load(f)
                except (OSError, ValueError):
                    continue
                if isinstance(r, dict) and str(r.get("tool", "")).startswith("bench_http") and r.get("complete"):
                    r["_file"] = os.path.join(root, name)
                    recs.append(r)
    return recs


def prompt_total(r):
    s = (r.get("cold") or {}).get("summary") or {}
    if s.get("prompt_tokens_total") is not None:
        return s["prompt_tokens_total"]
    rows = (r.get("cold") or {}).get("rows") or []
    pts = [x.get("prompt_tokens") for x in rows]
    return sum(pts) if pts and None not in pts else None


def collect(recs, metric):
    phase, get = METRICS[metric]
    cells = {}
    for r in recs:
        key = (r["workload"], r["concurrency"], r["max_tokens"])
        lab = cells.setdefault(key, {}).setdefault(r["label"], {"values": [], "reps": [], "left_out": {},
                                                                 "card": set(), "prompt_tokens": set()})
        card = (r.get("card") or {}).get("status", "off")
        s = (r.get(phase) or {}).get("summary") or {}
        v = get(s) if s else None
        reason = None
        if v is None:
            reason = "no value"
        elif s.get("errors"):
            reason = "errors"
        elif card == "shared":
            reason = "shared card"
        if reason:
            lab["left_out"][reason] = lab["left_out"].get(reason, 0) + 1
            continue
        lab["values"].append(v)
        lab["reps"].append(r.get("rep"))
        lab["card"].add(card)
        pt = prompt_total(r)
        if pt is not None:
            lab["prompt_tokens"].add(pt)
    return cells


def judge_cell(d, own=None):
    """d: label -> collected data. Returns the verdict dict of one cell."""
    ranges = {l: (min(x["values"]), statistics.median(x["values"]), max(x["values"]), len(x["values"]))
              for l, x in d.items() if x["values"]}
    out = {"ranges": ranges, "higher": None, "verdict": "no data", "flags": []}
    for l, x in sorted(d.items()):
        for reason, n in sorted(x["left_out"].items()):
            out["flags"].append("%s: %d run(s) left out (%s)" % (l, n, reason))
    pts = [p for x in d.values() for p in x["prompt_tokens"]]
    if pts and (max(pts) - min(pts)) > PROMPT_TOL * min(pts):
        out["flags"].append("prompt tokens differ by %.2f %% (%d..%d)" % (100.0 * (max(pts) - min(pts)) / min(pts),
                                                                        min(pts), max(pts)))
    if not ranges:
        return out
    order = sorted(ranges, key=lambda l: -ranges[l][1])
    out["higher"] = order[0]
    if len(ranges) < 2:
        out["verdict"] = "one label only"
        return out
    lead = own if own is not None else order[0]
    if lead not in ranges:
        out["verdict"] = "no data for %s" % lead
        return out
    rivals = [l for l in order if l != lead]
    best = rivals[0]
    lo, med, _, n = ranges[lead]
    if lo > max(ranges[l][2] for l in rivals):
        gain = med - ranges[best][1]
        width = max(ranges[lead][2] - lo, ranges[best][2] - ranges[best][0])
        need = MIN_RUNS_CLOSE if gain < 2 * width else MIN_RUNS
        gates = []
        short = [l for l in [lead] + rivals if ranges[l][3] < need]
        if short:
            gates.append("fewer than %d runs: %s" % (need, ",".join(short)))
        cards = sorted({c for l in [lead] + rivals for c in d[l]["card"]} - {"exclusive"})
        if cards:
            gates.append("card not proven exclusive (%s)" % ",".join(cards))
        if any(f.startswith("prompt tokens differ") for f in out["flags"]):
            gates.append("prompt tokens differ")
        out["verdict"] = ("%s exceeds" % lead) if not gates else ("not claimable (%s)" % "; ".join(gates))
    elif own is not None and ranges[best][0] > ranges[lead][2]:
        out["verdict"] = "lost (%s above %s)" % (best, lead)
    else:
        out["verdict"] = "no provable difference"
    return out


def fmt(v):
    return "%.1f" % v


def report(cells, metric, own=None):
    lines = ["verdict: metric %s (%s), docs/PROTOCOL.md section 3%s" % (
        metric, METRICS[metric][0], (", own label %s" % own) if own else "")]
    result = []
    for key in sorted(cells):
        v = judge_cell(cells[key], own)
        parts = ["%s %s..%s (median %s, n=%d)" % (l, fmt(r[0]), fmt(r[2]), fmt(r[1]), r[3])
                 for l, r in sorted(v["ranges"].items())]
        lines.append("%-9s c%-3d m%-4d %s | higher: %s | %s" % (key[0], key[1], key[2], "; ".join(parts) or "-",
                                                               v["higher"] or "-", v["verdict"]))
        for f in v["flags"]:
            lines.append("    flag: %s" % f)
        result.append({"workload": key[0], "concurrency": key[1], "max_tokens": key[2], "higher": v["higher"],
                       "verdict": v["verdict"], "flags": v["flags"],
                       "ranges": {l: {"min": r[0], "median": r[1], "max": r[2], "n": r[3]}
                                  for l, r in v["ranges"].items()}})
    return lines, result


def main(argv=None):
    ap = argparse.ArgumentParser(description="Claim verdict over bench_http cell JSON files (docs/PROTOCOL.md)")
    ap.add_argument("dirs", nargs="+", help="result directories (searched recursively)")
    ap.add_argument("--metric", choices=sorted(METRICS), default="d_warm")
    ap.add_argument("--own", default="", help="label of this engine: compare it with the best rival")
    ap.add_argument("--json", default="", help="write the verdicts to this JSON file")
    args = ap.parse_args(argv)
    recs = load(args.dirs)
    if not recs:
        print("no complete bench_http cell JSON under %s" % ", ".join(args.dirs), file=sys.stderr)
        return 2
    lines, result = report(collect(recs, args.metric), args.metric, args.own or None)
    print("\n".join(lines))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"metric": args.metric, "own": args.own or None, "cells": result}, f, indent=1)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
