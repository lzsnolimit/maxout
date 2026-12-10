#!/usr/bin/env python3
"""Measurement B analysis: distinct experts per MoE application of real decode rounds.

Input: the directory of one variant (b_experts_run.sh): hook/exp_*.pkl, cells.txt, bench/<cell>/*.json.
Output: JSON on stdout (or --out), one entry per cell. Usage: b_analyze.py /content/mx/meas/B/plain [--out f.json]

A decode round of a cell with N streams is a model forward with exactly N rows (plain) or a row count in
--rows-per-stream x N (draft model), whose smallest position is at least the smallest prompt length of the cell.
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np

B_NVFP4 = 4478984   # bytes of one expert, layers 0-19 (MODEL_FACTS.md)
B_MXFP8 = 8211456   # bytes of one expert, layers 20-23
N_EXP = 128


def visit_layer_pass(v):
    if v < 6:
        return v, 0
    if v < 42:
        return 6 + (v - 6) % 12, (v - 6) // 12
    return v - 24, 0


def uniform_distinct(rows):
    return N_EXP * (1.0 - (1.0 - 8.0 / N_EXP) ** rows)


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else None


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": float(a.mean()), "min": float(a.min()), "p10": pct(a, 10), "p50": pct(a, 50),
            "p90": pct(a, 90), "max": float(a.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default="")
    ap.add_argument("--rows-per-stream", type=int, default=1, help="8 for the draft model")
    ap.add_argument("--any-rows", action="store_true", help="report every row count that occurs in decode")
    args = ap.parse_args()
    recs = []
    for f in sorted(glob.glob(os.path.join(args.dir, "hook", "exp_*.pkl"))):
        with open(f, "rb") as fh:
            recs.extend(pickle.load(fh))
    recs.sort(key=lambda r: r["t0"])
    cells = []
    with open(os.path.join(args.dir, "cells.txt")) as fh:
        for line in fh:
            p = line.split()
            if len(p) == 7 and p[0] == "CELL":
                cells.append({"tag": p[1], "workload": p[2], "streams": int(p[3]), "max_tokens": int(p[4]),
                              "t0": float(p[5]), "t1": float(p[6])})
    out = {"dir": args.dir, "records": len(recs), "cells": [],
           "route_kernel_check": {"apps": 0, "mismatch": 0, "not_checked": 0}}
    for c in cells:
        prompt_min = None
        for jf in glob.glob(os.path.join(args.dir, "bench", c["tag"], "*.json")):
            with open(jf) as fh:
                j = json.load(fh)
            pm = j["cold"]["summary"]["prompt_tokens"]["min"]
            prompt_min = pm if prompt_min is None else min(prompt_min, pm)
            c["bench"] = {k: j["cold"]["summary"].get(k) for k in ("errors", "agg_decode_tps_excl_ttft")}
            c["bench"]["itl_p50_ms"] = j["cold"]["summary"]["itl_chunk_ms"]["p50"]
            c["bench"]["prompt_tokens_p50"] = j["cold"]["summary"]["prompt_tokens"]["p50"]
        rs = [r for r in recs if c["t0"] <= r["t0"] < c["t1"] and "visit" in r]
        hist = {}
        for r in rs:
            hist[r["T"]] = hist.get(r["T"], 0) + 1
        c["rows_histogram"] = {str(k): v for k, v in sorted(hist.items())}
        want = c["streams"] * args.rows_per_stream
        groups = {}
        for r in rs:
            if "ids" not in r or "pos" not in r or prompt_min is None:
                continue
            if int(r["pos"].min()) < prompt_min:
                continue
            if r["T"] == want or args.any_rows:
                groups.setdefault(r["T"], []).append(r)
        c["decode"] = []
        for T, g in sorted(groups.items()):
            if len(g) < 8:
                continue
            visits = g[0]["visit"]
            assert all((r["visit"] == visits).all() for r in g) and len(visits) == 48, "visit order"
            D = np.stack([r["distinct"] for r in g]).astype(np.float64)       # rounds x 48
            RD = np.stack([r["route_distinct"] for r in g])
            # route_distinct is -1 when the route kernel did not run or was not captured: not checked, not a mismatch.
            checked = RD >= 0
            out["route_kernel_check"]["apps"] += int(checked.sum())
            out["route_kernel_check"]["mismatch"] += int((checked & (RD != D)).sum())
            out["route_kernel_check"]["not_checked"] += int((~checked).sum())
            lp = [visit_layer_pass(int(v)) for v in visits]
            is8 = np.array([l >= 20 for l, _ in lp])
            byt = D[:, ~is8].sum(1) * B_NVFP4 + D[:, is8].sum(1) * B_MXFP8
            uni = uniform_distinct(T)
            uni_bytes = uni * (44 * B_NVFP4 + 4 * B_MXFP8)
            e = {"rows": int(T), "rounds": len(g),
                 "distinct_per_application": stats(D.ravel()),
                 "distinct_mean_per_round": stats(D.mean(1)),
                 "uniform_distinct": uni, "ratio_to_uniform": float(D.mean() / uni),
                 "expert_bytes_per_round": stats(byt), "uniform_expert_bytes": uni_bytes,
                 "bytes_ratio_to_uniform": float(byt.mean() / uni_bytes),
                 "floor_ms_at_1536GBps_mean": float(byt.mean() / 1536e9 * 1e3),
                 "by_group": {}, "by_visit_mean": [float(x) for x in D.mean(0)],
                 "by_visit_p90": [float(np.percentile(D[:, i], 90)) for i in range(48)]}
            grp = {"prelude_L0-5": [i for i, (l, p) in enumerate(lp) if l < 6],
                   "core_pass0_L6-17": [i for i, (l, p) in enumerate(lp) if 6 <= l < 18 and p == 0],
                   "core_pass1_L6-17": [i for i, (l, p) in enumerate(lp) if 6 <= l < 18 and p == 1],
                   "core_pass2_L6-17": [i for i, (l, p) in enumerate(lp) if 6 <= l < 18 and p == 2],
                   "coda_L18-19_nvfp4": [i for i, (l, p) in enumerate(lp) if 18 <= l < 20],
                   "coda_L20-23_mxfp8": [i for i, (l, p) in enumerate(lp) if l >= 20]}
            for name, idx in grp.items():
                e["by_group"][name] = stats(D[:, idx].ravel())
            # overlap of the expert sets of the three passes, same layer and row
            ids = np.stack([r["ids"] for r in g])                               # rounds x 48 x T x 8
            onehot = np.zeros(ids.shape[:3] + (256,), dtype=bool)
            np.put_along_axis(onehot, ids.astype(np.int64), True, axis=3)
            onehot = onehot[..., :N_EXP]
            ov = {"p0_p1": [], "p0_p2": [], "p1_p2": [], "all3": [], "union3": [], "round_union3": [],
                  "round_sum3": []}
            vis_index = {lp_: i for i, lp_ in enumerate(lp)}
            for layer in range(6, 18):
                a, b, cc = (onehot[:, vis_index[(layer, p)]] for p in range(3))   # rounds x T x 128
                ov["p0_p1"].append((a & b).sum(-1).mean())
                ov["p0_p2"].append((a & cc).sum(-1).mean())
                ov["p1_p2"].append((b & cc).sum(-1).mean())
                ov["all3"].append((a & b & cc).sum(-1).mean())
                ov["union3"].append((a | b | cc).sum(-1).mean())
                ra, rb, rc = a.any(1), b.any(1), cc.any(1)                         # rounds x 128
                ov["round_union3"].append((ra | rb | rc).sum(-1).mean())
                ov["round_sum3"].append((ra.sum(-1) + rb.sum(-1) + rc.sum(-1)).mean())
            e["pass_overlap_same_layer_row"] = {
                "note": "mean count of experts (of 8 per pass) shared by the passes of one layer for one row; "
                        "union3 = distinct experts of the row over its 3 passes (8..24); round_union3 = distinct "
                        "experts of all rows of the round over the 3 passes of a layer; round_sum3 = sum of the "
                        "3 per-pass distinct counts",
                **{k: float(np.mean(v)) for k, v in ov.items()},
                "per_layer_p0_p1": [float(x) for x in ov["p0_p1"]],
                "per_layer_p1_p2": [float(x) for x in ov["p1_p2"]]}
            # repeat of the expert set of one row and application from one round to the next (same row index)
            if len(g) > 1 and all(r["round"] == g[0]["round"] + i for i, r in enumerate(g)):
                same = (onehot[1:] & onehot[:-1]).sum(-1).mean()
                e["same_row_next_round_shared_of_8"] = float(same)
            c["decode"].append(e)
        out["cells"].append(c)
    text = json.dumps(out, indent=1)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
