#!/usr/bin/env python3
"""Paired teacher-forced NLL: native expert path against the BF16 expert path, with the fixed verdict rule.

Input: two dumps of vllm_nll.py (one per path, each with pass A and pass B over the same sequences).
Per position: n = -log p(actual token). Statistics (token-weighted means over positions):
  D    = mean[(nA_native + nB_native)/2 - (nA_bf16 + nB_bf16)/2]   primary
  D_BB = mean[nB_bf16 - nA_bf16]                                     noise baseline (margin)
  D_NN = mean[nB_native - nA_native]                                 reported only
95 % intervals: percentile bootstrap over units (a sequence; a sequence with more than LONG_MIN positions is
cut into blocks of BLOCK positions), the same resamples for all whole-sample statistics.
Margin m = max(floor, max(|lo_BB|, |hi_BB|)). Verdict (in this order): the interval of D_BB does not contain 0
-> "not shown (instrument check failed)"; lo_D > 0 and D > m -> "quality went down"; hi_D <= m ->
"no drop shown inside the margin"; otherwise "not shown".

Usage: nll_paired.py NATIVE.npz BF16.npz OUT_PREFIX [--n-boot 10000] [--seed 20261210] [--floor 1e-3]
                     [--second NATIVE2.npz BF16_2.npz]
Writes OUT_PREFIX.json and OUT_PREFIX.md. With --second, pass "B" of each path is pass A of the second dump
(another step size), so D_BB is the step-size noise of the BF16 path.
"""
import argparse
import json

import numpy as np

BLOCK = 2048
LONG_MIN = 4096
WENT_DOWN = "quality went down"
NO_DROP = "no drop shown inside the margin"
NOT_SHOWN = "not shown"
INSTRUMENT = "not shown (instrument check failed)"


def load(path):
    d = np.load(path)
    out = {k: d[k] for k in d.files if k != "meta"}
    out["meta"] = json.loads(bytes(d["meta"]))
    return out


def check_same_items(a, b):
    if a["meta"]["names"] != b["meta"]["names"] or not np.array_equal(a["lengths"], b["lengths"]) \
            or not np.array_equal(a["tokens"], b["tokens"]):
        raise ValueError("the two dumps do not have the same sequences")


def combine(first, second):
    """A dump with pass A of `first` as pass "A" and pass A of `second` as pass "B" (two step sizes)."""
    check_same_items(first, second)
    out = dict(first)
    for k in ("tgt", "top", "toplp"):
        out[k + "_B"] = second[k + "_A"]
    meta = dict(first["meta"])
    meta["passes"] = {"A": first["meta"]["passes"]["A"], "B": second["meta"]["passes"]["A"]}
    meta["chunk_tokens"] = [first["meta"]["chunk_tokens"], second["meta"]["chunk_tokens"]]
    meta["proof"] = [first["meta"]["proof"], second["meta"]["proof"]]
    out["meta"] = meta
    return out


def layout(names, lengths):
    """Per position: unit index, source label and actual token index; plus the unit count."""
    unit, src, tok_idx = [], [], []
    u, off = 0, 0
    for name, n in zip(names, lengths):
        n = int(n)
        npos = n - 1
        label = "agent_long" if name.startswith("agent_long") else name.split("_")[0]
        cut = BLOCK if npos > LONG_MIN else npos
        for p in range(npos):
            unit.append(u + p // cut)
        u += (npos + cut - 1) // cut
        src.extend([label] * npos)
        tok_idx.extend(range(off + 1, off + n))
        off += n
    return np.asarray(unit), np.asarray(src), np.asarray(tok_idx), u


def interval(values, unit, n_units, idx):
    """Point value (token-weighted mean) and percentile 95 % interval over the resampled units."""
    sums = np.bincount(unit, weights=values, minlength=n_units)
    cnts = np.bincount(unit, minlength=n_units).astype(np.float64)
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"point": float(values.mean()), "lo": float(lo), "hi": float(hi)}


def verdict(d, bb, floor):
    m_noise = max(abs(bb["lo"]), abs(bb["hi"]))
    m = max(floor, m_noise)
    if not bb["lo"] <= 0.0 <= bb["hi"]:
        v = INSTRUMENT
    elif d["lo"] > 0.0 and d["point"] > m:
        v = WENT_DOWN
    elif d["hi"] <= m:
        v = NO_DROP
    else:
        v = NOT_SHOWN
    return {"verdict": v, "margin": m, "m_noise": m_noise, "m_floor": floor}


def analyse(nat, bf, n_boot=10000, seed=20261210, floor=1e-3):
    check_same_items(nat, bf)
    names = nat["meta"]["names"]
    unit, src, tok_idx, n_units = layout(names, nat["lengths"])
    actual = nat["tokens"][tok_idx]
    n = {("native", p): -nat["tgt_" + p].astype(np.float64) for p in "AB"}
    n.update({("bf16", p): -bf["tgt_" + p].astype(np.float64) for p in "AB"})
    top = {("native", p): nat["top_" + p] for p in "AB"}
    top.update({("bf16", p): bf["top_" + p] for p in "AB"})
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_units, size=(n_boot, n_units))
    nat_avg = (n["native", "A"] + n["native", "B"]) / 2
    bf_avg = (n["bf16", "A"] + n["bf16", "B"]) / 2
    diffs = {
        "D": nat_avg - bf_avg,
        "D_BB": n["bf16", "B"] - n["bf16", "A"],
        "D_NN": n["native", "B"] - n["native", "A"],
        "nA-bA": n["native", "A"] - n["bf16", "A"],
        "nB-bB": n["native", "B"] - n["bf16", "B"],
        "nA-bB": n["native", "A"] - n["bf16", "B"],
        "nB-bA": n["native", "B"] - n["bf16", "A"],
    }
    acc = {k: (v == actual).astype(np.float64) for k, v in top.items()}
    diffs["acc_native-acc_bf16"] = (acc["native", "A"] + acc["native", "B"]) / 2 - (acc["bf16", "A"] + acc["bf16", "B"]) / 2
    stats = {k: interval(v, unit, n_units, idx) for k, v in diffs.items()}
    per_source = {}
    for label in sorted(set(src.tolist())):
        sel = src == label
        u_sel = np.unique(unit[sel])
        remap = np.searchsorted(u_sel, unit[sel])
        sidx = rng.integers(0, len(u_sel), size=(n_boot, len(u_sel)))
        per_source[label] = dict(interval(diffs["D"][sel], remap, len(u_sel), sidx),
                                 positions=int(sel.sum()), units=int(len(u_sel)),
                                 nll_bf16=float(bf_avg[sel].mean()))
    passes = {"%s_%s" % k: {"nll": float(v.mean()), "ppl": float(np.exp(v.mean())), "top1_acc": float(acc[k].mean())}
              for k, v in n.items()}
    agree = {"nativeA-bf16A": float((top["native", "A"] == top["bf16", "A"]).mean()),
             "nativeB-bf16B": float((top["native", "B"] == top["bf16", "B"]).mean()),
             "bf16A-bf16B": float((top["bf16", "A"] == top["bf16", "B"]).mean()),
             "nativeA-nativeB": float((top["native", "A"] == top["native", "B"]).mean())}
    bitequal = {"bf16 A==B": bool(np.array_equal(n["bf16", "A"], n["bf16", "B"])),
                "native A==B": bool(np.array_equal(n["native", "A"], n["native", "B"]))}
    return {"verdict": verdict(stats["D"], stats["D_BB"], floor), "stats": stats, "per_source": per_source,
            "passes": passes, "top1_agreement": agree, "bit_equal_passes": bitequal,
            "positions": int(len(unit)), "units": int(n_units), "n_boot": n_boot, "seed": seed,
            "proof": {"native": nat["meta"]["proof"], "bf16": bf["meta"]["proof"]},
            "producer": nat["meta"]["producer"], "chunk_tokens": nat["meta"]["chunk_tokens"],
            "pass_seconds": {"native": {k: v["seconds"] for k, v in nat["meta"]["passes"].items()},
                             "bf16": {k: v["seconds"] for k, v in bf["meta"]["passes"].items()}}}


def markdown(r):
    v = r["verdict"]
    lines = ["Verdict: **%s** (margin m = %.3e nats per token = max(floor %.1e, noise %.3e))" % (
        v["verdict"], v["margin"], v["m_floor"], v["m_noise"]), "",
        "Positions %d, bootstrap units %d, %d resamples, seed %d." % (r["positions"], r["units"], r["n_boot"], r["seed"]), "",
        "| statistic | point | 95 % interval |", "|---|---|---|"]
    for k, s in r["stats"].items():
        lines.append("| %s | %+.3e | %+.3e .. %+.3e |" % (k, s["point"], s["lo"], s["hi"]))
    lines += ["", "| source | positions | units | NLL BF16 (avg of passes) | D | 95 % interval |", "|---|---|---|---|---|---|"]
    for k, s in r["per_source"].items():
        lines.append("| %s | %d | %d | %.4f | %+.3e | %+.3e .. %+.3e |" % (k, s["positions"], s["units"], s["nll_bf16"],
                                                                           s["point"], s["lo"], s["hi"]))
    lines += ["", "| pass | mean NLL | perplexity | top-1 accuracy |", "|---|---|---|---|"]
    for k, s in r["passes"].items():
        lines.append("| %s | %.5f | %.4f | %.5f |" % (k, s["nll"], s["ppl"], s["top1_acc"]))
    lines += ["", "Top-1 agreement: " + ", ".join("%s %.5f" % kv for kv in r["top1_agreement"].items()),
              "Bit-equal passes: " + ", ".join("%s %s" % kv for kv in r["bit_equal_passes"].items())]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("native")
    ap.add_argument("bf16")
    ap.add_argument("out_prefix")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--floor", type=float, default=1e-3)
    ap.add_argument("--second", nargs=2, metavar=("NATIVE2", "BF16_2"),
                    help="pass A of these dumps (another step size) replaces pass B")
    a = ap.parse_args(argv)
    nat, bf = load(a.native), load(a.bf16)
    if a.second:
        nat, bf = combine(nat, load(a.second[0])), combine(bf, load(a.second[1]))
    r = analyse(nat, bf, a.n_boot, a.seed, a.floor)
    with open(a.out_prefix + ".json", "w") as f:
        json.dump(r, f, indent=1)
    md = markdown(r)
    with open(a.out_prefix + ".md", "w") as f:
        f.write(md)
    print(md)
    return r


if __name__ == "__main__":  # pragma: no cover
    main()
