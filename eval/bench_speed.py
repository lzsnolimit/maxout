#!/usr/bin/env python3
"""Pinpoint Standardized Speed Benchmark Harness.

Protocols:
  - Protocol A (--mode cli): llama-bench style pp512..pp65536 + tg128 plain (spec OFF)
  - Protocol B (--mode spec): lossless speculative decoding suites
  - Protocol C (--mode http): OpenAI HTTP SSE TTFT/TPOT/concurrency (C=1, 4, 6) + prefix cache
  - Protocol D (--ab CMD_A CMD_B): strict interleaved A B B A A B validation
"""

import argparse
import concurrent.futures
import json
import re
import shlex
import statistics
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional

from eval_common import REPO_ROOT, load_engine, load_scorecard, save_scorecard


def stream_chat(base_url: str, model_id: str, messages: List[Dict[str, str]], max_tokens: int = 128) -> Dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    tf = tl = None
    chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            if not data:
                continue
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if tf is None:
                        tf = now
                    tl = now
                    chunks += 1
    te = time.perf_counter()
    tf = tf or te
    tl = tl or te
    out = (usage or {}).get("completion_tokens", chunks) or chunks
    pt = (usage or {}).get("prompt_tokens", 0)
    ct = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    gen_s = max(tl - tf, 1e-6)
    n_after = max(out - 1, 1)
    return {
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "completion_tokens": out,
        "ttft_ms": (tf - t0) * 1000.0,
        "tpot_ms": (gen_s * 1000.0) / n_after,
        "decode_tps": n_after / gen_s,
    }


def run_http_protocol(base_url: str, model_id: str, ways_list: List[int]) -> Dict[str, Any]:
    # Warmup
    stream_chat(base_url, model_id, [{"role": "user", "content": "Reply OK."}], max_tokens=8)
    sys_msg = "You are a concise, expert systems and C++20 engineer. Answer directly."
    prompts = [
        "Write a C++20 LRU cache class with O(1) get and put.",
        "Write a Python asyncio token-bucket rate limiter.",
        "Explain Apple Silicon unified memory bandwidth and threadgroup SRAM.",
        "Write a JSON schema for distributed benchmark runs with p50/p95 latency.",
        "Explain copy-on-write paged KV caches in modern LLM inference servers.",
        "Write a C++20 lock-free SPSC ring buffer with acquire/release atomics.",
    ]
    summary: Dict[str, Any] = {}
    for c in ways_list:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [
                ex.submit(
                    stream_chat,
                    base_url,
                    model_id,
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompts[i % len(prompts)]}],
                    128,
                )
                for i in range(c)
            ]
            res = [f.result() for f in futs]
        wall = max(time.perf_counter() - t0, 1e-6)
        tot_out = sum(x["completion_tokens"] for x in res)
        entry = {
            "ways": c,
            "ttft_p50_ms": round(statistics.median(x["ttft_ms"] for x in res), 2),
            "tpot_p50_ms": round(statistics.median(x["tpot_ms"] for x in res), 2),
            "per_stream_tps": round(statistics.median(x["decode_tps"] for x in res), 2),
            "total_tps": round(tot_out / wall, 2),
        }
        summary[f"c{c}"] = entry
        print(
            f"[HTTP C={c}] AGG={entry['total_tps']:.2f} tok/s | "
            f"per_stream={entry['per_stream_tps']:.2f} tok/s | "
            f"TTFT_p50={entry['ttft_p50_ms']:.1f} ms | TPOT_p50={entry['tpot_p50_ms']:.2f} ms/tok"
        )
    return summary


def run_interleaved_ab(cmd_a: str, cmd_b: str, metric_regex: str) -> Dict[str, Any]:
    pat = re.compile(metric_regex)
    schedule = ["A", "B", "B", "A", "A", "B"]
    vals: Dict[str, List[float]] = {"A": [], "B": []}
    # 1 warmup discarded for each
    for label, cmd in (("warmup-A", cmd_a), ("warmup-B", cmd_b)):
        subprocess.run(cmd, shell=True, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        print(f"[AB] {label} done")
    for idx, side in enumerate(schedule, 1):
        cmd = cmd_a if side == "A" else cmd_b
        r = subprocess.run(cmd, shell=True, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        m = pat.search(r.stdout + "\n" + r.stderr)
        if not m:
            raise RuntimeError(f"Metric regex '{metric_regex}' not found in {side} run #{idx}")
        v = float(m.group(1))
        vals[side].append(v)
        print(f"[AB #{idx} {side}] {v:.4f}")
    med_a = statistics.median(vals["A"])
    med_b = statistics.median(vals["B"])
    delta_pct = ((med_b - med_a) / med_a) * 100.0 if med_a != 0 else 0.0
    non_overlap = (min(vals["B"]) > max(vals["A"])) or (max(vals["B"]) < min(vals["A"]))
    res = {
        "a_vals": vals["A"],
        "b_vals": vals["B"],
        "a_med": round(med_a, 4),
        "b_med": round(med_b, 4),
        "delta_pct": round(delta_pct, 2),
        "non_overlap": non_overlap,
    }
    print(f"[AB SUMMARY] A={med_a:.4f} vs B={med_b:.4f} | delta={delta_pct:+.2f}% | non_overlap={non_overlap}")
    return res


def run_cli_qwen4(cli_bin: str, model: str) -> Dict[str, Any]:
    pp_tps: Dict[str, float] = {}
    tg_tps: Dict[str, float] = {}
    for pp, tg in ((512, 128), (2048, 1), (4096, 128)):
        cmd = [
            str(REPO_ROOT / cli_bin),
            "--model", model,
            "--prefill-len", str(pp),
            "--max-tokens", str(tg),
            "--max-seq-len", "70000",
            "--kv-quant", "q8",
            "--mtp", "0",
        ]
        r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        out = r.stdout + "\n" + r.stderr
        m_pf = re.search(r"\[PREFILL\]\s+\d+\s+tokens in [0-9.]+ ms \(([0-9.]+) tok/s\)", out)
        m_dc = re.search(r"\[DECODE\]\s+\d+\s+tokens in [0-9.]+ ms \(([0-9.]+) tok/s\)", out)
        if m_pf:
            pp_tps[str(pp)] = round(float(m_pf.group(1)), 2)
        if tg > 1 and m_dc:
            tg_tps[f"1way_d{pp}"] = round(float(m_dc.group(1)), 2)
        print(f"[CLI pp={pp} tg={tg}] pp={pp_tps.get(str(pp))} tg={tg_tps.get(f'1way_d{pp}')}")
    return {"pp_tps": pp_tps, "tg_tps": tg_tps}


def main() -> int:
    ap = argparse.ArgumentParser(description="Pinpoint standardized speed benchmark harness")
    ap.add_argument("--engine", required=True, help="Engine ID under engines/")
    ap.add_argument("--mode", choices=["cli", "http", "ab"], default="http")
    ap.add_argument("--model", default="", help="Model path override (for CLI mode)")
    ap.add_argument("--server-url", default="", help="HTTP server base URL (default: http://127.0.0.1:<port>)")
    ap.add_argument("--ways", default="1,4,6", help="Comma-separated HTTP concurrency levels")
    ap.add_argument("--ab-a", default="", help="Command A for interleaved A B B A A B")
    ap.add_argument("--ab-b", default="", help="Command B for interleaved A B B A A B")
    ap.add_argument("--ab-regex", default=r"([0-9]+\.[0-9]+)\s+tok/s", help="Regex with 1 float capture group")
    ap.add_argument("--record", action="store_true", help="Write results to scorecards/<engine>/latest.json")
    args = ap.parse_args()

    eng = load_engine(args.engine)
    card = load_scorecard(args.engine)

    if args.mode == "http":
        url = args.server_url or f"http://127.0.0.1:{eng.get('default_port', 18090)}"
        ways = [int(x) for x in args.ways.split(",") if x.strip()]
        http_res = run_http_protocol(url, eng["default_model_id"], ways)
        card["speed"]["http"] = http_res
    elif args.mode == "cli":
        model = args.model or eng.get("model_path", "")
        if not model:
            print("ERROR: pass --model or set model_path in engine.local.json", file=sys.stderr)
            return 2
        if "qwen4" in args.engine:
            cli_res = run_cli_qwen4(eng["cli_bin"], model)
            card["speed"]["pp_tps"].update(cli_res["pp_tps"])
            card["speed"]["tg_tps"].update(cli_res["tg_tps"])
            bw = card["hardware"].get("peak_bw_gbs", 0.0)
            aw = card["hardware"].get("active_weight_gb", 0.0)
            t1 = cli_res["tg_tps"].get("1way_d512")
            if bw > 0 and aw > 0 and t1:
                card["speed"]["roofline_bw_pct"] = round((aw * t1 / bw) * 100.0, 1)
        else:
            print("Use engine CLI --ctx-only / --test-dspark directly or add parser hook for this engine.")
    elif args.mode == "ab":
        if not args.ab_a or not args.ab_b:
            print("ERROR: --mode ab requires --ab-a and --ab-b", file=sys.stderr)
            return 2
        ab = run_interleaved_ab(args.ab_a, args.ab_b, args.ab_regex)
        card["speed"]["ab_vs_prev_pct"] = ab["delta_pct"]

    if args.record:
        path = save_scorecard(args.engine, card)
        print(f"Recorded scorecard -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
