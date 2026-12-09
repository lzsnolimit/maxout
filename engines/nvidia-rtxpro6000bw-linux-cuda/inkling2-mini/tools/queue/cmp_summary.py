#!/usr/bin/env python3
"""Join the JSON outputs of tools/compare_logits.py (one per sequence) into one summary.

Usage: cmp_summary.py OUT_PREFIX CMP_JSON...
Writes OUT_PREFIX.json (totals per sequence, and pooled values: positions, top-1 agreement weighted by positions,
the number of different top-1 tokens, the mean of the KL means weighted by positions, the largest KL, the largest
log-probability difference) and OUT_PREFIX.md (one table row per sequence). Missing or unreadable files are
listed. Exit code 0 when at least one file was read and none was missing.
"""
import json
import os
import sys

KEYS = ("positions", "top1_agreement", "top1_different", "top5_agreement", "kl_mean", "kl_max",
        "max_abs_logprob_diff", "first_different_greedy_pos")


def summarize(paths):
    per, missing = {}, []
    for p in paths:
        try:
            with open(p) as f:
                t = json.load(f)["totals"]
        except (OSError, ValueError, KeyError) as e:
            missing.append("%s: %s" % (p, e))
            continue
        per[os.path.basename(p)] = {k: t.get(k) for k in KEYS}
    pos = sum(v["positions"] or 0 for v in per.values())
    pooled = {"sequences": len(per), "positions": pos, "missing": missing}
    if pos:
        pooled["top1_agreement"] = sum((v["top1_agreement"] or 0) * v["positions"] for v in per.values()) / pos
        pooled["top1_different"] = sum(v["top1_different"] or 0 for v in per.values())
        pooled["kl_mean"] = sum((v["kl_mean"] or 0) * v["positions"] for v in per.values()) / pos
        pooled["kl_max"] = max(v["kl_max"] or 0 for v in per.values())
        pooled["max_abs_logprob_diff"] = max(v["max_abs_logprob_diff"] or 0 for v in per.values())
    return {"pooled": pooled, "per_file": per}


def table(s):
    rows = ["| file | positions | top-1 agreement | top-1 different | KL mean | KL max | max abs log-prob diff |",
            "|---|---|---|---|---|---|---|"]
    for n, v in sorted(s["per_file"].items()):
        rows.append("| %s | %s | %s | %s | %s | %s | %s |" % (n, v["positions"], v["top1_agreement"], v["top1_different"],
                                                            v["kl_mean"], v["kl_max"], v["max_abs_logprob_diff"]))
    p = s["pooled"]
    rows.append("")
    rows.append("pooled [M]: %s" % json.dumps(p))
    return "\n".join(rows) + "\n"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print(__doc__)
        return 2
    s = summarize(argv[1:])
    with open(argv[0] + ".json", "w") as f:
        json.dump(s, f, indent=1)
    with open(argv[0] + ".md", "w") as f:
        f.write(table(s))
    print(json.dumps(s["pooled"]))
    return 0 if s["per_file"] and not s["pooled"]["missing"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
