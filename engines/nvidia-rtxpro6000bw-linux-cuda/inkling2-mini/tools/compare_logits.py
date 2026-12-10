#!/usr/bin/env python3
"""Compare two logit dumps (format: docs/REF_FORMAT.md, "mx-logit-dump-1").

Usage: compare_logits.py REF.npz NEW.npz [--json OUT.json] [--rows N] [--prefix]

For each position the tool gives: top-1 agreement, top-5 agreement, the largest absolute difference of the
log-probabilities (and of the raw logits when both dumps hold raw logits) over the tokens that are in the top-k
lists of both dumps, and the KL divergence KL(ref || new). The KL value is that of the lumped distributions:
the common top-k tokens one by one, and all other tokens as one class. It is a lower bound of the full KL and is
equal to it when the common tokens are the full vocabulary. When both dumps have `last_logits`, the last position
also gets the full KL over the vocabulary. Totals: agreement rates, the mean and the maximum of the KL values, the
largest difference, and the first position where the greedy token (top-1) is different.

Dependencies: Python standard library and numpy.
"""
import argparse
import json
import sys

import numpy as np

FORMAT = "mx-logit-dump-1"
REQUIRED = ("tokens", "topk_idx", "topk_logit", "lse")


class DumpError(Exception):
    """A dump file does not have the documented format."""


def load_dump(path):
    """Read a dump into a dict of numpy arrays plus the decoded `meta` dict."""
    with np.load(path) as z:
        missing = [k for k in REQUIRED if k not in z.files]
        if missing:
            raise DumpError(f"{path}: missing members {missing}")
        d = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(bytes(z["meta"]).decode()) if "meta" in z.files else {}
    t = d["tokens"].shape[0]
    if d["topk_idx"].ndim != 2 or d["topk_idx"].shape != d["topk_logit"].shape:
        raise DumpError(f"{path}: topk_idx and topk_logit must have the same shape [T, K]")
    if d["topk_idx"].shape[0] != t or d["lse"].shape != (t,):
        raise DumpError(f"{path}: the number of rows is not the number of tokens")
    d["meta"] = meta
    return d


def is_raw(d):
    """True when topk_logit holds raw logits (not log-probabilities)."""
    return d["meta"].get("logits", "") != "log-probability"


def lumped_kl(logp_ref, logq_new):
    """KL(p || q) of two distributions given on the same listed classes plus one class for the rest."""
    p = np.exp(logp_ref.astype(np.float64))
    q = np.exp(logq_new.astype(np.float64))
    kl = float(np.sum(p * (logp_ref.astype(np.float64) - logq_new.astype(np.float64))))
    p_rest = 1.0 - float(p.sum())
    q_rest = 1.0 - float(q.sum())
    if p_rest > 1e-12 and q_rest > 1e-12:
        kl += p_rest * (np.log(p_rest) - np.log(q_rest))
    return max(kl, 0.0)


def full_kl(logits_ref, logits_new):
    """KL(softmax(ref) || softmax(new)) over the full vocabulary, in float64."""
    a = logits_ref.astype(np.float64)
    b = logits_new.astype(np.float64)
    la = a - (a.max() + np.log(np.exp(a - a.max()).sum()))
    lb = b - (b.max() + np.log(np.exp(b - b.max()).sum()))
    return max(float(np.sum(np.exp(la) * (la - lb))), 0.0)


def max_ignoring_nan(values):
    """Largest value that is not NaN; NaN when there is none."""
    finite = [v for v in values if v == v]
    return max(finite) if finite else float("nan")


def compare(ref, new, allow_prefix=False):
    """Return (per_position list of dicts, totals dict)."""
    t_ref, t_new = ref["tokens"].shape[0], new["tokens"].shape[0]
    t = min(t_ref, t_new)
    if t == 0:
        raise DumpError("a dump has no positions")
    if t_ref != t_new and not allow_prefix:
        raise DumpError(f"different number of tokens: {t_ref} and {t_new} (use --prefix to compare the common prefix)")
    if not np.array_equal(ref["tokens"][:t], new["tokens"][:t]):
        first = int(np.nonzero(ref["tokens"][:t] != new["tokens"][:t])[0][0])
        raise DumpError(f"the token ids are different at position {first}")
    raw = is_raw(ref) and is_raw(new)
    rows = []
    for p in range(t):
        ri, ni = ref["topk_idx"][p], new["topk_idx"][p]
        rl, nl = ref["topk_logit"][p].astype(np.float64), new["topk_logit"][p].astype(np.float64)
        rlogp, nlogp = rl - float(ref["lse"][p]), nl - float(new["lse"][p])
        _, ri_pos, ni_pos = np.intersect1d(ri, ni, return_indices=True)
        k5 = min(5, ri.shape[0], ni.shape[0])
        overlap5 = len(set(ri[:k5].tolist()) & set(ni[:k5].tolist())) / k5
        row = {
            "pos": p,
            "top1_ref": int(ri[0]),
            "top1_new": int(ni[0]),
            "top1_same": bool(ri[0] == ni[0]),
            "top5_overlap": overlap5,
            "common": int(ri_pos.shape[0]),
            "max_abs_logprob_diff": float(np.max(np.abs(rlogp[ri_pos] - nlogp[ni_pos]))) if ri_pos.size else float("nan"),
            "kl": lumped_kl(rlogp[ri_pos], nlogp[ni_pos]),
        }
        if raw:
            row["max_abs_logit_diff"] = float(np.max(np.abs(rl[ri_pos] - nl[ni_pos]))) if ri_pos.size else float("nan")
        rows.append(row)
    same = np.array([r["top1_same"] for r in rows])
    kls = np.array([r["kl"] for r in rows])
    totals = {
        "positions": t,
        "top1_agreement": float(same.mean()),
        "top1_different": int((~same).sum()),
        "top5_agreement": float(np.mean([r["top5_overlap"] for r in rows])),
        "top5_same_set": float(np.mean([r["top5_overlap"] == 1.0 for r in rows])),
        "kl_mean": float(kls.mean()),
        "kl_max": float(kls.max()),
        "kl_max_pos": int(kls.argmax()),
        "max_abs_logprob_diff": max_ignoring_nan([r["max_abs_logprob_diff"] for r in rows]),
        "first_different_greedy_pos": int(np.nonzero(~same)[0][0]) if (~same).any() else -1,
        "min_common": int(min(r["common"] for r in rows)),
        "raw_logits": raw,
    }
    if raw:
        totals["max_abs_logit_diff"] = max_ignoring_nan([r["max_abs_logit_diff"] for r in rows])
    if "last_logits" in ref and "last_logits" in new and t_ref == t_new and raw:
        a, b = ref["last_logits"], new["last_logits"]
        if a.shape != b.shape:
            raise DumpError("last_logits have different sizes")
        totals["last_full_kl"] = full_kl(a, b)
        totals["last_full_max_abs_logit_diff"] = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        totals["last_argmax_same"] = bool(int(a.argmax()) == int(b.argmax()))
    return rows, totals


def format_report(rows, totals, max_rows):
    """Text report: totals, then the positions with the largest KL."""
    out = []
    out.append(f"positions                  {totals['positions']}")
    out.append(f"top-1 agreement            {totals['top1_agreement']:.6f}  ({totals['top1_different']} different)")
    out.append(f"top-5 agreement (overlap)  {totals['top5_agreement']:.6f}  (same set: {totals['top5_same_set']:.6f})")
    out.append(f"KL(ref || new) mean        {totals['kl_mean']:.3e}")
    out.append(f"KL(ref || new) max         {totals['kl_max']:.3e}  at position {totals['kl_max_pos']}")
    out.append(f"max |log-prob difference|  {totals['max_abs_logprob_diff']:.3e}")
    if "max_abs_logit_diff" in totals:
        out.append(f"max |logit difference|     {totals['max_abs_logit_diff']:.3e}")
    out.append(f"first different greedy pos {totals['first_different_greedy_pos']}")
    out.append(f"smallest common top-k set  {totals['min_common']}")
    if "last_full_kl" in totals:
        out.append(
            f"last position, full vocab  KL {totals['last_full_kl']:.3e}  max |logit difference| "
            f"{totals['last_full_max_abs_logit_diff']:.3e}  argmax same {totals['last_argmax_same']}"
        )
    worst = sorted(rows, key=lambda r: -r["kl"])[:max_rows]
    if worst:
        out.append("positions with the largest KL:")
        out.append("   pos  top1_ref  top1_new  same  top5  common  max|dlogp|        KL")
        for r in worst:
            out.append(
                f"{r['pos']:6d} {r['top1_ref']:9d} {r['top1_new']:9d} {str(r['top1_same']):>5} {r['top5_overlap']:5.2f} "
                f"{r['common']:7d} {r['max_abs_logprob_diff']:11.3e} {r['kl']:9.3e}"
            )
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare two logit dumps (docs/REF_FORMAT.md).")
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--json", help="write totals and per-position values to this file")
    ap.add_argument("--rows", type=int, default=8, help="number of worst positions in the text report")
    ap.add_argument("--prefix", action="store_true", help="compare the common prefix when the lengths are different")
    args = ap.parse_args(argv)
    try:
        ref, new = load_dump(args.ref), load_dump(args.new)
        rows, totals = compare(ref, new, allow_prefix=args.prefix)
    except (DumpError, OSError) as e:
        print(f"compare_logits: error: {e}", file=sys.stderr)
        return 2
    print(f"ref: {args.ref}  {json.dumps(ref['meta'])}")
    print(f"new: {args.new}  {json.dumps(new['meta'])}")
    print(format_report(rows, totals, args.rows))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"ref": args.ref, "new": args.new, "ref_meta": ref["meta"], "new_meta": new["meta"], "totals": totals, "positions": rows}, f)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
