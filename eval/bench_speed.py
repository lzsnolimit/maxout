#!/usr/bin/env python3
"""Maxout Standardized Speed Benchmark Harness.

Protocols:
  - Protocol A (--mode cli): llama-bench style pp512..pp65536 + tg128 plain (spec OFF)
  - Protocol B (--mode spec): lossless speculative decoding suites
  - Protocol C (--mode http): OpenAI HTTP SSE TTFT/TPOT/concurrency (C=1, 4, 6) + prefix cache
  - Protocol D (--mode ab --ab-a CMD_A --ab-b CMD_B): strict interleaved A B B A A B validation

An engine manifest can name a "production_port". Such an engine has no default HTTP target: pass --server-url
or --port of a test server. The harness refuses the production instance unless --allow-production is given.
Engines with "cli_family": "ink4060" run their CLI modes through eval/ink4060_cli.py; --from-log FILE reads a
saved CLI output (for a build host that has no Python) and --print-cmd prints the command line.
"""

import argparse
import concurrent.futures
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
import urllib.request
import uuid
from typing import Any, Dict, List, Optional

import ink4060_cli
from eval_common import (
    CORPUS_LONG,
    NOT_SUPPORTED,
    REPO_ROOT,
    TargetError,
    engine_path,
    load_engine,
    load_scorecard,
    mark_unsupported,
    resolve_server_url,
    save_scorecard,
    utc_now,
)


def api_headers() -> Dict[str, str]:
    """Request headers; the key of a server that needs one comes from the environment (MAXOUT_API_KEY)."""
    h = {"Content-Type": "application/json"}
    key = os.environ.get("MAXOUT_API_KEY", "")
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def stream_chat(
    base_url: str,
    model_id: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 128,
    timeout: float = 300,
) -> Dict[str, Any]:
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
        headers=api_headers(),
    )
    t0 = time.perf_counter()
    tf = tl = None
    chunks = 0
    usage = None
    text: List[str] = []
    reasoning: List[str] = []
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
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
                finish = choices[0].get("finish_reason") or finish
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if tf is None:
                        tf = now
                    tl = now
                    chunks += 1
                    text.append(delta.get("content") or "")
                    reasoning.append(delta.get("reasoning_content") or "")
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
        "text": "".join(text),
        "reasoning": "".join(reasoning),
        "finish_reason": finish,
    }


def _max_active_requests(base_url: str) -> Optional[int]:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/status", timeout=5) as resp:
            v = json.loads(resp.read().decode("utf-8", errors="ignore")).get("max_active_requests")
        return int(v) if v else None
    except Exception:
        return None


def run_prefix_cache_cell(base_url: str, model_id: str, nonce: str, prefix_chars: int) -> Dict[str, Any]:
    """Cold against warm TTFT of one long prompt: the same request two times, 1 stream."""
    body = CORPUS_LONG.read_text(encoding="utf-8", errors="ignore")[:prefix_chars]
    msgs = [{"role": "user", "content": f"[run {nonce}]\n{body}\n\nGive the topic of the text above in one sentence."}]
    cold = stream_chat(base_url, model_id, msgs, 16, timeout=900)
    warm = stream_chat(base_url, model_id, msgs, 16, timeout=900)
    cell = {
        "prompt_tokens": cold["prompt_tokens"],
        "cold_ttft_ms": round(cold["ttft_ms"], 2),
        "cold_cached_tokens": cold["cached_tokens"],
        "warm_ttft_ms": round(warm["ttft_ms"], 2),
        "warm_cached_tokens": warm["cached_tokens"],
    }
    print(
        f"[HTTP prefix cache] prompt={cell['prompt_tokens']} tok | cold TTFT={cell['cold_ttft_ms']:.1f} ms "
        f"(cached {cell['cold_cached_tokens']}) | warm TTFT={cell['warm_ttft_ms']:.1f} ms "
        f"(cached {cell['warm_cached_tokens']})"
    )
    return cell


def run_http_protocol(
    base_url: str, model_id: str, ways_list: List[int], split: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Protocol C. split = None: one pass for each level (the prompts repeat, so later runs hit the prefix cache).

    split = {"prefix_chars": N} (manifest key "http"): each level runs cold (a new prefix at token 0 of each
    stream) and then again with the same requests (warm); the speed values are those of the cold pass. The
    server has no fixed-length option, so the real output length of each level is reported. Levels above the
    server's limit of active requests are marked: their TTFT holds queue time. N > 0 adds one long prompt.
    """
    # Warmup
    stream_chat(base_url, model_id, [{"role": "user", "content": "Reply OK."}], max_tokens=8)
    sys_msg = "You are a concise, expert systems and C++20 engineer. Answer directly."
    nonce = uuid.uuid4().hex[:12]
    max_active = _max_active_requests(base_url) if split is not None else None
    prompts = [
        "Write a C++20 LRU cache class with O(1) get and put.",
        "Write a Python asyncio token-bucket rate limiter.",
        "Explain Apple Silicon unified memory bandwidth and threadgroup SRAM.",
        "Write a JSON schema for distributed benchmark runs with p50/p95 latency.",
        "Explain copy-on-write paged KV caches in modern LLM inference servers.",
        "Write a C++20 lock-free SPSC ring buffer with acquire/release atomics.",
    ]
    summary: Dict[str, Any] = {}

    def one_pass(c: int, tag: str):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [
                ex.submit(
                    stream_chat,
                    base_url,
                    model_id,
                    [
                        {"role": "system", "content": (f"[run {nonce} {tag} s{i}] " if split is not None else "") + sys_msg},
                        {"role": "user", "content": prompts[i % len(prompts)]},
                    ],
                    128,
                )
                for i in range(c)
            ]
            res = [f.result() for f in futs]
        return res, max(time.perf_counter() - t0, 1e-6)

    for c in ways_list:
        res, wall = one_pass(c, f"c{c}")
        tot_out = sum(x["completion_tokens"] for x in res)
        entry = {
            "ways": c,
            "ttft_p50_ms": round(statistics.median(x["ttft_ms"] for x in res), 2),
            "tpot_p50_ms": round(statistics.median(x["tpot_ms"] for x in res), 2),
            "per_stream_tps": round(statistics.median(x["decode_tps"] for x in res), 2),
            "total_tps": round(tot_out / wall, 2),
        }
        if split is not None:
            warm, _ = one_pass(c, f"c{c}")
            outs = [x["completion_tokens"] for x in res]
            entry.update({
                "ttft_cold_p50_ms": entry["ttft_p50_ms"],
                "ttft_warm_p50_ms": round(statistics.median(x["ttft_ms"] for x in warm), 2),
                "cached_tokens_cold": sum(x["cached_tokens"] for x in res),
                "cached_tokens_warm": sum(x["cached_tokens"] for x in warm),
                "prompt_tokens": sum(x["prompt_tokens"] for x in res),
                "completion_tokens_min": min(outs),
                "completion_tokens_max": max(outs),
                "queued_streams": max(0, c - max_active) if max_active else None,
            })
        summary[f"c{c}"] = entry
        print(
            f"[HTTP C={c}] AGG={entry['total_tps']:.2f} tok/s | "
            f"per_stream={entry['per_stream_tps']:.2f} tok/s | "
            f"TTFT_p50={entry['ttft_p50_ms']:.1f} ms | TPOT_p50={entry['tpot_p50_ms']:.2f} ms/tok"
        )
        if split is not None:
            print(
                f"          cold/warm TTFT_p50={entry['ttft_cold_p50_ms']:.1f}/{entry['ttft_warm_p50_ms']:.1f} ms | "
                f"cached tokens cold/warm={entry['cached_tokens_cold']}/{entry['cached_tokens_warm']} | "
                f"output tokens {entry['completion_tokens_min']}..{entry['completion_tokens_max']} of 128 | "
                f"queued streams={entry['queued_streams']}"
            )
    if split is not None:
        summary["max_active_requests"] = max_active
        if int(split.get("prefix_chars") or 0) > 0:
            summary["prefix_cache"] = run_prefix_cache_cell(base_url, model_id, nonce, int(split["prefix_chars"]))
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


def cli_output(eng: Dict[str, Any], argv: List[str], from_log: str = "", env: Optional[Dict[str, str]] = None) -> str:
    """Output of one CLI run: from a saved log, or from the binary of the manifest."""
    if from_log:
        with open(from_log, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    full_env = None
    if env:
        full_env = os.environ.copy()
        full_env.update(env)
    r = subprocess.run([str(engine_path(eng["cli_bin"]))] + argv, cwd=REPO_ROOT, env=full_env, capture_output=True, text=True)
    out = r.stdout + "\n" + r.stderr
    if r.returncode != 0:
        raise RuntimeError(f"CLI exit code {r.returncode}:\n{out[-2000:]}")
    return out


def print_unsupported(eng: Dict[str, Any], prefix: str) -> None:
    for level, missing in sorted((eng.get("unsupported") or {}).items()):
        if level.startswith(prefix):
            print(f"[NOT SUPPORTED] {level}: {NOT_SUPPORTED}: {missing}")


def provenance(card: Dict[str, Any], key: str, basis: str, args: argparse.Namespace) -> None:
    """What a recorded value stands on: time, binary, and the form of the measurement."""
    card.setdefault("provenance", {})[key] = {
        "measured_utc": args.measured_utc or utc_now(),
        "binary_sha256": args.binary_sha256 or None,
        "binary_commit": args.binary_commit or None,
        "basis": basis + (f"; {args.run_note}" if args.run_note else ""),
    }


def run_cli_ink4060(eng: Dict[str, Any], card: Dict[str, Any], args: argparse.Namespace) -> int:
    """Protocol A through --ctx-only: prefill of L tokens from 0 and 128 plain decode steps at depth L."""
    ctxs = args.ctxs or ",".join(str(c) for c in ink4060_cli.PROTOCOL_A_CTXS)
    argv = ink4060_cli.build_args(eng, "ctx_plain", model=args.model or eng.get("model_path", "") or "<model>", ctxs=ctxs)
    if args.print_cmd:
        print(shlex.join([str(engine_path(eng["cli_bin"]))] + argv))
        return 0
    res = ink4060_cli.parse_ctx_only(cli_output(eng, argv, args.from_log))
    if not res["pp_tps"]:
        print("ERROR: no '[<L> tok] Prefill: ... | Decode: ...' line in the CLI output", file=sys.stderr)
        return 1
    if res["speculative"]:
        print("ERROR: the run used speculative decode; Protocol A is plain decode (no --dspark)", file=sys.stderr)
        return 1
    for ctx in sorted(res["pp_tps"], key=int):
        print(f"[CLI ctx={ctx}] pp={res['pp_tps'][ctx]} tok/s | tg128 @ d{ctx}={res['tg_tps'][f'1way_d{ctx}']} tok/s")
    for ctx, why in res["skipped"].items():
        print(f"[CLI ctx={ctx}] skipped: {why}")
    print_unsupported(eng, "speed.protocol_a")
    # Parts of Protocol A that this run did not do: lengths of the standard list, and the max-context length.
    not_run = [f"protocol_a.pp{c}" for c in ink4060_cli.PROTOCOL_A_CTXS if str(c) not in res["pp_tps"]]
    # max-context: a length of at least 90 % of the KV pool of the run
    if not res["pool_tokens"] or max(int(c) for c in res["pp_tps"]) < 0.9 * res["pool_tokens"]:
        not_run.append("protocol_a.max_context")
    for part in not_run:
        print(f"[NOT RUN] speed.{part}" + (" (give the length with --ctxs)" if part.endswith("max_context") else ""))
    card["speed"]["not_run"] = not_run
    card["speed"]["pp_tps"] = res["pp_tps"]
    card["speed"]["tg_tps"] = res["tg_tps"]
    bw = card["hardware"].get("peak_bw_gbs", 0.0)
    aw = card["hardware"].get("active_weight_gb", 0.0)
    t1 = res["tg_tps"].get("1way_d512")
    card["speed"]["roofline_bw_pct"] = round((aw * t1 / bw) * 100.0, 1) if (bw > 0 and aw > 0 and t1) else None
    if res["pool_tokens"]:
        card["artifact"]["kv_pool_tokens_cli"] = res["pool_tokens"]
    provenance(card, "protocol_a", "CLI --ctx-only, 1 stream, synthetic context, prefill from position 0 (no cache), "
               "128 plain greedy decode steps at each depth, 1 run", args)
    return 0


def run_spec_ink4060(eng: Dict[str, Any], card: Dict[str, Any], args: argparse.Namespace) -> int:
    """Protocol B through --test-dspark: the built-in prompts of the CLI, plain against speculative."""
    argv = ink4060_cli.build_args(eng, "test_dspark", model=args.model or eng.get("model_path", "") or "<model>")
    if args.print_cmd:
        print(shlex.join([str(engine_path(eng["cli_bin"]))] + argv))
        return 0
    res = ink4060_cli.parse_test_dspark(cli_output(eng, argv, args.from_log))
    if not res["cases"]:
        print("ERROR: no '[<case> | Adapt-K] Plain: ... | DSpark: ...' line in the CLI output", file=sys.stderr)
        return 1
    for name, c in res["cases"].items():
        print(
            f"[SPEC {name}] plain={c['plain_tps']:.2f} spec={c['spec_tps']:.2f} tok/s ({c['speedup']:.2f}x) | "
            f"TPOT={c['tpot_ms']} ms | accept={c['accept_pct']:.1f}% | {c['tokens_per_round']:.2f} tok/round | "
            f"exact={c['exact']}"
        )
    for m in res["multi"]:
        print(f"[SPEC {m['label']} W={m['ways']}] fused={m['fused_tps']:.2f} tok/s | {m['ms_per_round']:.2f} ms/round | "
              f"{m['tokens_per_round']:.2f} tok/round | E2E total={m['e2e_total_tps']:.2f} tok/s")
    print(f"[SPEC] exact parity of all 1-way cases: {res['parity_exact']} | wrap rewind exact: {res['wrap_rewind_exact']}")
    print_unsupported(eng, "speed.protocol_b")
    spec = {"mode": "dspark-block8", "cases": res["cases"], "multi": res["multi"],
            "parity_exact": res["parity_exact"], "wrap_rewind_exact": res["wrap_rewind_exact"]}
    spec["summary"] = ink4060_cli.spec_summary(spec)
    card["speed"]["spec"] = spec
    provenance(card, "protocol_b", "CLI --test-dspark, built-in prompts (code, math; 256 tokens), greedy, "
               "fused rounds of 2..4 streams with a fixed schedule, 1 run", args)
    return 0 if res["parity_exact"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Maxout standardized speed benchmark harness")
    ap.add_argument("--engine", required=True, help="Engine ID under engines/")
    ap.add_argument("--mode", choices=["cli", "spec", "http", "ab"], default="http")
    ap.add_argument("--model", default="", help="Model path override (for CLI mode)")
    ap.add_argument("--server-url", default="", help="HTTP server base URL (default: http://127.0.0.1:<port>)")
    ap.add_argument("--port", type=int, default=0, help="Port of a server on 127.0.0.1 (in place of --server-url)")
    ap.add_argument("--allow-production", action="store_true",
                    help="Permit a target that is the production instance of the engine (manifest production_port)")
    ap.add_argument("--from-log", default="", help="cli / spec: parse this saved CLI output; the binary is not run")
    ap.add_argument("--print-cmd", action="store_true", help="cli / spec: print the CLI command line and stop")
    ap.add_argument("--ctxs", default="", help="cli: comma-separated context lengths (default: the Protocol A list)")
    ap.add_argument("--binary-sha256", default="", help="SHA-256 of the measured binary (recorded with the result)")
    ap.add_argument("--binary-commit", default="", help="Commit that the measured binary was built from")
    ap.add_argument("--measured-utc", default="", help="Time of the measurement when a saved log is parsed later (default: now)")
    ap.add_argument("--run-note", default="", help="Text added to the recorded basis (for example the start options)")
    ap.add_argument("--ways", default="1,4,6", help="Comma-separated HTTP concurrency levels")
    ap.add_argument("--ab-a", default="", help="Command A for interleaved A B B A A B")
    ap.add_argument("--ab-b", default="", help="Command B for interleaved A B B A A B")
    ap.add_argument("--ab-regex", default=r"([0-9]+\.[0-9]+)\s+tok/s", help="Regex with 1 float capture group")
    ap.add_argument("--record", action="store_true", help="Write results to scorecards/<engine>/latest.json")
    args = ap.parse_args(argv)

    eng = load_engine(args.engine)
    card = load_scorecard(args.engine)

    ink = eng.get("cli_family") == "ink4060"
    rc_final = 0
    if args.mode == "http":
        try:
            url = resolve_server_url(eng, args.server_url, args.port, args.allow_production)
        except TargetError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        ways = [int(x) for x in args.ways.split(",") if x.strip()]
        http_res = run_http_protocol(url, eng["default_model_id"], ways, eng.get("http"))
        card["speed"]["http"] = http_res
        if eng.get("http") is not None:
            print_unsupported(eng, "speed.protocol_c")
            provenance(card, "protocol_c", f"HTTP SSE /v1/chat/completions, max_tokens 128, greedy, streams {args.ways}, "
                       "cold pass (new prefix for each stream) then the same requests again (warm), 1 run", args)
    elif args.mode == "cli" and ink:
        rc = run_cli_ink4060(eng, card, args)
        if rc != 0 or args.print_cmd:
            return rc
    elif args.mode == "spec":
        if not ink:
            print("Protocol B has no parser hook for this engine: use the engine CLI (cli_modes in engine.json) directly.")
            return 2
        rc_final = run_spec_ink4060(eng, card, args)
        if args.print_cmd or not (card["speed"].get("spec") or {}).get("cases"):
            return rc_final
        if rc_final != 0:
            print("SPEC PARITY: FAIL (speculative output differs from plain greedy output)", file=sys.stderr)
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
        card["speed"]["ab"] = ab
        if not ab["non_overlap"]:
            print("[AB] the ranges of A and B overlap: the difference is not shown (Protocol D needs non-overlapping ranges)")

    if eng.get("unsupported"):
        mark_unsupported(card, eng)
    if args.record:
        path = save_scorecard(args.engine, card)
        print(f"Recorded scorecard -> {path}")
    return rc_final


if __name__ == "__main__":
    raise SystemExit(main())
