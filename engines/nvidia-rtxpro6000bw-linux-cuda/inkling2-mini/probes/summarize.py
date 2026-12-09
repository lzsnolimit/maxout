#!/usr/bin/env python3
"""summarize.py <results dir> - one Markdown table from the JSON lines of all probes.

Rows: every line that has a "median" (file, result, median, min, max, unit, SM clock).
Then: the lines without a median that hold single values (peaks, memory, overlap, link),
the run status of each probe, and the lines that could not be read.
"""
import glob
import json
import os
import sys

SKIP_KEYS = {"probe", "result", "pre", "post", "during", "state", "unit", "min", "median", "max",
             "mhz_series", "start_ms_series", "instruction", "note"}


def fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "."
    rows, singles, status, bad = [], [], [], []
    for path in sorted(glob.glob(os.path.join(res, "*.jsonl"))):
        name = os.path.basename(path)[:-6]
        with open(path, encoding="utf-8", errors="replace") as f:
            for ln, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                except ValueError:
                    bad.append(f"{name}:{ln}: {line[:120]}")
                    continue
                if not isinstance(o, dict):
                    continue
                r = o.get("result", "")
                if o.get("probe") == "run_all":
                    status.append(o)
                elif o.get("probe") == "build":
                    continue
                elif r == "error":
                    bad.append(f"{name}:{ln}: probe error: {line[:200]}")
                elif "median" in o:
                    rows.append((name, o))
                elif r not in ("device", "sustain_sample"):
                    singles.append((name, o))
                elif r == "device":
                    singles.append((name, {k: v for k, v in o.items() if k != "state"}))

    print(f"# Probe summary: {os.path.basename(os.path.abspath(res))}")
    print()
    print("Every value is [M] on this run only. Conditions are in the JSON line of each result.")
    print()
    print("| file | result | median | min | max | unit | SM MHz |")
    print("|---|---|---|---|---|---|---|")
    for name, o in rows:
        clk = o.get("sm_clock_mhz", o.get("sm_clock_mhz_after", ""))
        print(f"| {name} | {o.get('result')} | {fmt(o.get('median'))} | {fmt(o.get('min'))} | "
              f"{fmt(o.get('max'))} | {o.get('unit', '')} | {fmt(clk) if clk != '' else ''} |")
    print()
    print("## Single values")
    print()
    seen_device = False
    for name, o in singles:
        if o.get("result") == "device":
            if seen_device:
                continue
            seen_device = True
        vals = ", ".join(f"{k}={fmt(v)}" for k, v in o.items()
                         if k not in SKIP_KEYS and not isinstance(v, (dict, list)))
        print(f"- {name} / {o.get('result')}: {vals}")
    print()
    print("## Run status (GPU load before and after each probe)")
    print()
    print("State format: util %, mem util %, used MiB, total MiB, temp C, power W | SM clock, graphics clock")
    print()
    for o in status:
        print(f"- {o.get('name')}: {o.get('status')} rc={o.get('rc', '')} {o.get('seconds', '')} s; "
              f"before [{o.get('gpu_before', '')}] after [{o.get('gpu_after', '')}] {o.get('why', '')}")
    if bad:
        print()
        print("## Lines not used")
        print()
        for b in bad:
            print(f"- {b}")


if __name__ == "__main__":
    main()
