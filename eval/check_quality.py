#!/usr/bin/env python3
"""Maxout Standardized Quality Gate (Rule A: Zero Quality Loss).

Checks:
  - L0: CTest suite (and optional REF=1 kill-switch run)
  - L1: Optional teacher-forced NLL/PPL parity on locked mixed corpus (HLO vs REF=1)
  - L3: Optional live HTTP server /health & deterministic response check

Engines with "cli_family": "ink4060" in the manifest use the level-by-level gate of this file (gate_ink4060):
L0 (CTest default + reference kernels), L1 (teacher-forced NLL, default against reference kernels), L2 (exact
greedy match of speculative decode + wrap test of the local window), L3 (health, OpenAI SSE, Anthropic SSE,
tool call, warm against cold exact match). Each level runs the binary or reads a saved log (--*-log, for a
build host that has no Python). The gate passes only when each of L0..L3 ran and passed. Parts that the engine
cannot do are in "unsupported" of the manifest and are reported as such; they are never counted as passed.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
import shlex
import uuid
from typing import Any, Dict, List, Optional, Tuple

import ink4060_cli
from eval_common import (
    CORPUS_MIXED,
    NOT_SUPPORTED,
    REPO_ROOT,
    TargetError,
    capability,
    engine_path,
    load_engine,
    load_scorecard,
    mark_unsupported,
    resolve_server_url,
    save_scorecard,
    utc_now,
)

NLL_TOLERANCE = 0.015


def run_ctest(build_dir: str, extra_env: Optional[dict] = None) -> bool:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    cmd = ["ctest", "--test-dir", str(REPO_ROOT / build_dir), "--output-on-failure"]
    r = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    label = f"CTest ({extra_env})" if extra_env else "CTest (HLO default)"
    if r.returncode == 0:
        print(f"[PASS] {label}")
        return True
    print(f"[FAIL] {label}\n{r.stdout}\n{r.stderr}", file=sys.stderr)
    return False


def check_ppl_qwen4(cli_bin: str, model: str, ref_env: dict) -> tuple[bool, Optional[float], Optional[float], Optional[float]]:
    pat = re.compile(r"mean_nll=([0-9.]+)\s+ppl=([0-9.]+)")
    cmd = [
        str(REPO_ROOT / cli_bin),
        "--model", model,
        "--prompt-file", str(CORPUS_MIXED),
        "--eval-ppl",
        "--kv-quant", "q8",
        "--mtp", "0",
    ]
    r_hlo = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    m_hlo = pat.search(r_hlo.stdout + "\n" + r_hlo.stderr)
    if r_hlo.returncode != 0 or not m_hlo:
        print("[FAIL] HLO --eval-ppl failed", file=sys.stderr)
        return False, None, None, None
    nll_hlo, ppl_hlo = float(m_hlo.group(1)), float(m_hlo.group(2))

    env = os.environ.copy()
    env.update(ref_env)
    r_ref = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    m_ref = pat.search(r_ref.stdout + "\n" + r_ref.stderr)
    if r_ref.returncode != 0 or not m_ref:
        print("[FAIL] REF=1 --eval-ppl failed", file=sys.stderr)
        return False, nll_hlo, ppl_hlo, None
    nll_ref = float(m_ref.group(1))
    delta = nll_hlo - nll_ref
    ok = abs(delta) <= 0.015
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] PPL parity: HLO nll={nll_hlo:.6f} ppl={ppl_hlo:.4f} vs REF nll={nll_ref:.6f} (delta={delta:+.6f})")
    return ok, nll_hlo, ppl_hlo, round(delta, 6)


def check_server_health(base_url: str) -> bool:
    for path in ("/health", "/v1/models"):
        try:
            with urllib.request.urlopen(f"{base_url.rstrip('/')}{path}", timeout=10) as resp:
                if resp.status == 200:
                    body = resp.read().decode("utf-8", errors="ignore")
                    print(f"[PASS] HTTP {path} -> 200 ({body[:120]})")
                    return True
        except Exception:
            continue
    print(f"[FAIL] Server unreachable at {base_url}", file=sys.stderr)
    return False


_RE_CTEST = re.compile(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)")
_RE_CTEST_FAILED = re.compile(r"^\s*\d+ - (\S+) \((?!Passed)[^)]*\)", re.M)


def parse_ctest_log(text: str) -> Optional[Dict[str, Any]]:
    """Summary of a CTest output, or None when it has no summary line."""
    m = _RE_CTEST.search(text)
    if not m:
        return None
    total, failed = int(m.group(3)), int(m.group(2))
    tail = text[m.end():]
    return {"total": total, "failed": failed, "failed_tests": sorted(set(_RE_CTEST_FAILED.findall(tail))),
            "pass": failed == 0 and total > 0}


def _read(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except OSError as e:
        return f"log not readable: {e}"


def _run(cmd: List[str], extra_env: Optional[dict] = None, need_zero: bool = False) -> str:
    """Output of a command. need_zero: a non-zero exit code gives only an error text (no result line survives)."""
    env = os.environ.copy()
    env.update(extra_env or {})
    try:
        r = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    except OSError as e:
        return f"could not start {cmd[0]}: {e}"
    if need_zero and r.returncode != 0:
        return f"exit code {r.returncode} of {cmd[0]}"
    return r.stdout + "\n" + r.stderr


def level_l0(eng: Dict[str, Any], log: str, ref_log: str) -> Tuple[Optional[bool], Dict[str, Any]]:
    """CTest with the default kernels and, if the engine can do it, with the reference kernels (ref_env)."""
    cmd = ["ctest", "--test-dir", str(engine_path(eng["build_dir"])), "--output-on-failure"]
    detail: Dict[str, Any] = {}
    ok = True
    runs = [("default", log, None)]
    if capability(eng, "quality.l0.ctest_reference")[0]:
        runs.append(("reference", ref_log, eng.get("ref_env") or {}))
    for name, path, env in runs:
        res = parse_ctest_log(_read(path) if path else _run(cmd, env))
        if res is None:
            print(f"[FAIL] L0 CTest ({name}): no CTest summary (build directory {eng['build_dir']})", file=sys.stderr)
            detail[name] = None
            ok = False
            continue
        detail[name] = res
        status = "PASS" if res["pass"] else "FAIL"
        print(f"[{status}] L0 CTest ({name}): {res['total'] - res['failed']} of {res['total']} passed"
              + (f"; failed: {', '.join(res['failed_tests'])}" if res["failed_tests"] else ""))
        ok = ok and res["pass"]
    return ok, detail


def level_l1(eng: Dict[str, Any], model: str, tokens: int, log: str, ref_log: str) -> Tuple[Optional[bool], Dict[str, Any]]:
    """Teacher-forced NLL on the mixed corpus: default kernels against the reference kernels."""
    argv = ink4060_cli.build_args(eng, "nll", model=model, corpus=str(CORPUS_MIXED), tokens=tokens)
    cli = [str(engine_path(eng["cli_bin"]))] + argv
    cur_text = _read(log) if log else _run(cli, need_zero=True)
    ref_text = _read(ref_log) if ref_log else _run(cli, eng.get("ref_env") or {}, need_zero=True)
    cur, ref = ink4060_cli.parse_nll(cur_text), ink4060_cli.parse_nll(ref_text)
    if cur is None or ref is None:
        print(f"[FAIL] L1 NLL: no '[KLD-EVAL] ... avg_NLL=' line ({'default' if cur is None else 'reference'} run)",
              file=sys.stderr)
        return False, {}
    if cur["tokens"] != ref["tokens"] or cur["kv"] != ref["kv"]:
        print(f"[FAIL] L1 NLL: the two runs differ in form ({cur['tokens']} tokens {cur['kv']} against "
              f"{ref['tokens']} tokens {ref['kv']})", file=sys.stderr)
        return False, {}
    # The launch counters prove which run is which: fast paths ran in the default run and not in the reference run.
    fast_cur, fast_ref = ink4060_cli.parse_fast_launches(cur_text), ink4060_cli.parse_fast_launches(ref_text)
    if not fast_cur or fast_ref != 0:
        print(f"[FAIL] L1 NLL: the launch counters do not show a default run and a reference run (fast-path "
              f"launches: default {fast_cur}, reference {fast_ref}; need > 0 and 0)", file=sys.stderr)
        return False, {}
    delta = round(cur["nll"] - ref["nll"], 6)
    ok = abs(delta) <= NLL_TOLERANCE
    print(f"[{'PASS' if ok else 'FAIL'}] L1 NLL parity ({cur['tokens']} tokens, KV {cur['kv']}): default "
          f"nll={cur['nll']:.5f} ppl={cur['ppl']:.4f} vs reference nll={ref['nll']:.5f} (delta={delta:+.6f}, "
          f"limit {NLL_TOLERANCE})")
    return ok, {"corpus_tokens": cur["tokens"], "nll": cur["nll"], "ppl": cur["ppl"], "delta_nll_vs_ref": delta}


def level_l2(eng: Dict[str, Any], model: str, log: str) -> Tuple[Optional[bool], Dict[str, Any]]:
    """Speculative decode gives the tokens of plain greedy decode; the wrap of the local window too."""
    argv = ink4060_cli.build_args(eng, "test_dspark", model=model)
    res = ink4060_cli.parse_test_dspark(_read(log) if log else _run([str(engine_path(eng["cli_bin"]))] + argv, need_zero=True))
    if not res["cases"]:
        print("[FAIL] L2 speculative parity: no result line in the --test-dspark output", file=sys.stderr)
        return False, {}
    ok = res["parity_exact"] is True and res["wrap_rewind_exact"] is True
    print(f"[{'PASS' if ok else 'FAIL'}] L2 speculative parity: exact greedy match in "
          f"{sum(1 for c in res['cases'].values() if c['exact'])} of {len(res['cases'])} cases"
          + ("" if res["cases_complete"] else f" (expected cases: {', '.join(ink4060_cli.SPEC_CASES)})")
          + f"; wrap rewind exact: {res['wrap_rewind_exact']}")
    return ok, {"spec_parity_exact": bool(res["parity_exact"]), "wrap_rewind_exact": res["wrap_rewind_exact"]}


def _post_json(url: str, payload: dict, headers: Dict[str, str], timeout: float = 300):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def check_server_e2e(base_url: str, model_id: str) -> Tuple[bool, Dict[str, Any]]:
    """L3 for the ink4060 server: health, OpenAI SSE, Anthropic SSE, a tool call, warm against cold output."""
    from bench_speed import api_headers, stream_chat

    base = base_url.rstrip("/")
    checks: Dict[str, Any] = {}

    def attempt(name, fn):
        try:
            checks[name] = bool(fn())
        except Exception as e:  # one failed check must not hide the others
            checks[name] = False
            print(f"L3 {name}: {e}", file=sys.stderr)

    def health():
        with urllib.request.urlopen(f"{base}/health", timeout=10) as resp:
            return resp.status == 200 and json.loads(resp.read().decode("utf-8", errors="ignore")).get("status") == "ok"

    def openai_sse():
        r = stream_chat(base, model_id, [{"role": "user", "content": "Count from 1 to 5."}], 32)
        return r["completion_tokens"] > 0 and r["prompt_tokens"] > 0 and bool(r["text"] or r["reasoning"])

    def anthropic_sse():
        payload = {"model": model_id, "max_tokens": 32, "stream": True, "temperature": 0.0,
                   "messages": [{"role": "user", "content": "Count from 1 to 5."}]}
        headers = dict(api_headers(), **{"anthropic-version": "2023-06-01"})
        seen = set()
        with _post_json(f"{base}/v1/messages", payload, headers) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if line.startswith("data:") and line[5:].strip().startswith("{"):
                    seen.add(json.loads(line[5:].strip()).get("type"))
        return {"message_start", "content_block_delta", "message_stop"} <= seen

    def tool_call():
        payload = {
            "model": model_id, "max_tokens": 128, "temperature": 0.0, "stream": False,
            "messages": [{"role": "user", "content": "What is the weather in Paris now? Call the tool."}],
            "tools": [{"type": "function", "function": {
                "name": "get_weather", "description": "Get the current weather of a city.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
        }
        with _post_json(f"{base}/v1/chat/completions", payload, api_headers()) as resp:
            choice = json.loads(resp.read().decode("utf-8", errors="ignore"))["choices"][0]
        calls = (choice.get("message") or {}).get("tool_calls") or []
        return choice.get("finish_reason") == "tool_calls" and bool(calls) and calls[0]["function"]["name"] == "get_weather"

    def warm_exact():
        nonce = uuid.uuid4().hex[:12]
        prompts = ["Write a C function that reverses a string in place.", "Explain what a mutex is in three sentences.",
                   "List the first eight prime numbers with one short note each.", "Write a Python function that merges two sorted lists."]
        same = 0
        detail = []
        for i, prompt in enumerate(prompts):
            msgs = [{"role": "system", "content": f"[e2e {nonce} {i}] You are a concise engineer."},
                    {"role": "user", "content": prompt}]
            cold = stream_chat(base, model_id, msgs, 96)
            warm = stream_chat(base, model_id, msgs, 96)
            a, b = cold["reasoning"] + cold["text"], warm["reasoning"] + warm["text"]
            diff = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), -1 if len(a) == len(b) else min(len(a), len(b)))
            hit = warm["cached_tokens"] > cold["cached_tokens"]
            detail.append({"cold_cached_tokens": cold["cached_tokens"], "warm_cached_tokens": warm["cached_tokens"],
                           "output_chars": len(a), "first_diff_char": diff})
            if hit and bool(a) and diff == -1:
                same += 1
        checks["warm_exact_count"] = f"{same}/{len(prompts)}"
        checks["warm_exact_detail"] = detail
        return same == len(prompts)

    for name, fn in (("health", health), ("openai_sse", openai_sse), ("anthropic_sse", anthropic_sse),
                     ("tool_call", tool_call), ("warm_exact", warm_exact)):
        attempt(name, fn)
        if name in checks:
            print(f"[{'PASS' if checks[name] else 'FAIL'}] L3 {name}"
                  + (f" ({checks['warm_exact_count']}, 1 stream at a time)" if "warm_exact_count" in checks and name == "warm_exact" else ""))
    ok = all(checks[n] is True for n in ("health", "openai_sse", "anthropic_sse", "tool_call", "warm_exact"))
    return ok, checks


def gate_ink4060(eng: Dict[str, Any], card: Dict[str, Any], args: argparse.Namespace) -> int:
    model = args.model or eng.get("model_path", "") or "<model>"
    if args.print_cmd:
        cli = str(engine_path(eng["cli_bin"]))
        print("L0:", shlex.join(["ctest", "--test-dir", str(engine_path(eng["build_dir"])), "--output-on-failure"]),
              ("| again with " + str(eng.get("ref_env"))) if capability(eng, "quality.l0.ctest_reference")[0] else "")
        print("L1:", shlex.join([cli] + ink4060_cli.build_args(eng, "nll", model=model, corpus=str(CORPUS_MIXED),
                                                              tokens=args.nll_tokens)), "| again with", eng.get("ref_env"))
        print("L2:", shlex.join([cli] + ink4060_cli.build_args(eng, "test_dspark", model=model)))
        return 0
    have_model = model != "<model>"
    q = card["quality"]
    # A record holds only what this run measured: no field of an earlier record stays.
    for key in ("ctest_pass", "sanitizers_pass", "nll", "ppl", "delta_nll_vs_ref", "spec_parity_exact",
                "server_e2e_pass", "gate_pass"):
        q[key] = None
    q["corpus_tokens"] = 0
    for key in ("ctest", "wrap_rewind_exact", "server_e2e", "levels", "gate_pass_partial"):
        q.pop(key, None)
    levels: Dict[str, str] = {}
    unsupported = sorted(k for k in (eng.get("unsupported") or {}) if k.startswith("quality."))

    def put(level: str, ok: Optional[bool]) -> None:
        # A level that passed but has a part that the engine cannot do is a partial pass, never a full one.
        partial = any(k.startswith(f"quality.{level.lower()}.") for k in unsupported)
        levels[level] = "not run" if ok is None else (("pass (partial)" if partial else "pass") if ok else "fail")

    if args.skip_ctest and not args.ctest_log:
        put("L0", None)
    else:
        ok, detail = level_l0(eng, args.ctest_log, args.ctest_ref_log)
        put("L0", ok)
        q["ctest_pass"] = ok
        q["ctest"] = detail
    if have_model or (args.nll_log and args.nll_ref_log):
        ok, detail = level_l1(eng, model, args.nll_tokens, args.nll_log, args.nll_ref_log)
        put("L1", ok)
        q.update(detail)
    else:
        put("L1", None)
    if have_model or args.spec_log:
        ok, detail = level_l2(eng, model, args.spec_log)
        put("L2", ok)
        q.update(detail)
    else:
        put("L2", None)
    if args.server_url or args.port:
        try:
            url = resolve_server_url(eng, args.server_url, args.port, args.allow_production)
        except TargetError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        ok, detail = check_server_e2e(url, eng["default_model_id"])
        put("L3", ok)
        q["server_e2e_pass"] = ok
        q["server_e2e"] = detail
    else:
        put("L3", None)

    for level in ("L0", "L1", "L2", "L3"):
        if levels[level] == "not run":
            print(f"[NOT RUN] {level}")
    for level, missing in sorted((eng.get("unsupported") or {}).items()):
        if level.startswith("quality."):
            print(f"[NOT SUPPORTED] {level}: {NOT_SUPPORTED}: {missing}")
    q["levels"] = levels
    failed = [k for k, v in levels.items() if v == "fail"]
    not_run = [k for k, v in levels.items() if v == "not run"]
    partial = bool(unsupported)
    # gate_pass is True only for a complete pass of the standard. A pass of all levels with parts that the engine
    # cannot do is recorded apart (gate_pass stays None, gate_pass_partial is True).
    q["gate_pass"] = False if failed else (None if (not_run or partial) else True)
    q["gate_pass_partial"] = bool(partial and not failed and not not_run)
    mark_unsupported(card, eng)
    card.setdefault("provenance", {})["quality"] = {
        "measured_utc": args.measured_utc or utc_now(),
        "binary_sha256": args.binary_sha256 or None,
        "binary_commit": args.binary_commit or None,
        "basis": "; ".join(
            [f"L0 {'saved CTest output' if args.ctest_log else 'ctest run'}" if levels["L0"] != "not run" else "L0 not run",
             (f"L1 teacher-forced NLL of {q['corpus_tokens']} corpus tokens (--nll-tokens {args.nll_tokens}; 0 = all), "
              f"{'saved CLI output' if args.nll_log else 'CLI run'}") if levels["L1"] != "not run" else "L1 not run",
             f"L2 {'saved CLI output' if args.spec_log else 'CLI run'} of --test-dspark" if levels["L2"] != "not run" else "L2 not run",
             "L3 live server" if levels["L3"] != "not run" else "L3 not run"]
            + ([args.run_note] if args.run_note else [])),
    }
    if args.record:
        path = save_scorecard(args.engine, card)
        print(f"Recorded scorecard -> {path}")
    if failed:
        print(f"QUALITY GATE: FAIL ({', '.join(failed)})")
        return 1
    if not_run:
        print(f"QUALITY GATE: INCOMPLETE (not run: {', '.join(not_run)})")
        return 3
    if partial:
        print(f"QUALITY GATE: PASS (partial: {len(unsupported)} parts not supported by this engine, see the lines above)")
    else:
        print("QUALITY GATE: PASS")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Maxout standardized Rule A quality gate")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", default="", help="Optional model path for --eval-ppl parity check")
    ap.add_argument("--server-url", default="", help="Optional running server URL to verify")
    ap.add_argument("--port", type=int, default=0, help="Port of a test server on 127.0.0.1 (in place of --server-url)")
    ap.add_argument("--allow-production", action="store_true",
                    help="Permit a target that is the production instance of the engine (manifest production_port)")
    ap.add_argument("--ctest-log", default="", help="ink4060 engines: saved CTest output (default kernels)")
    ap.add_argument("--ctest-ref-log", default="", help="ink4060 engines: saved CTest output with ref_env set")
    ap.add_argument("--skip-ctest", action="store_true", help="ink4060 engines: do not run L0 (the gate is then incomplete)")
    ap.add_argument("--nll-log", default="", help="ink4060 engines: saved output of the cli_modes.nll run")
    ap.add_argument("--nll-ref-log", default="", help="ink4060 engines: the same run with ref_env set")
    ap.add_argument("--nll-tokens", type=int, default=0, help="ink4060 engines: corpus tokens to score (0 = all)")
    ap.add_argument("--spec-log", default="", help="ink4060 engines: saved output of the cli_modes.test_dspark run")
    ap.add_argument("--print-cmd", action="store_true", help="ink4060 engines: print the command of each level and stop")
    ap.add_argument("--binary-sha256", default="", help="ink4060 engines: SHA-256 of the tested binary (recorded)")
    ap.add_argument("--binary-commit", default="", help="ink4060 engines: commit that the tested binary was built from")
    ap.add_argument("--measured-utc", default="", help="ink4060 engines: time of the runs when saved logs are parsed later")
    ap.add_argument("--run-note", default="", help="ink4060 engines: text added to the recorded basis")
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args(argv)

    eng = load_engine(args.engine)
    card = load_scorecard(args.engine)
    if eng.get("cli_family") == "ink4060":
        return gate_ink4060(eng, card, args)

    ok_ctest = run_ctest(eng["build_dir"])
    ref_env = eng.get("ref_env") or {}
    ok_ref = run_ctest(eng["build_dir"], ref_env) if (ok_ctest and ref_env) else ok_ctest
    all_ok = ok_ctest and ok_ref
    card["quality"]["ctest_pass"] = all_ok

    model = args.model or eng.get("model_path", "")
    if model and "qwen4" in args.engine:
        ok_ppl, nll, ppl, dnll = check_ppl_qwen4(eng["cli_bin"], model, ref_env)
        all_ok = all_ok and ok_ppl
        card["quality"]["nll"] = nll
        card["quality"]["ppl"] = ppl
        card["quality"]["delta_nll_vs_ref"] = dnll

    if args.server_url:
        ok_srv = check_server_health(args.server_url)
        all_ok = all_ok and ok_srv
        card["quality"]["server_e2e_pass"] = ok_srv

    card["quality"]["gate_pass"] = all_ok
    if args.record:
        path = save_scorecard(args.engine, card)
        print(f"Recorded scorecard -> {path}")

    print(f"QUALITY GATE: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
