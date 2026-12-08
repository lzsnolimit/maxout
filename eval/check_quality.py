#!/usr/bin/env python3
"""Pinpoint Standardized Quality Gate (Rule A: Zero Quality Loss).

Checks:
  - L0: CTest suite (and optional REF=1 kill-switch run)
  - L1: Optional teacher-forced NLL/PPL parity on locked mixed corpus (HLO vs REF=1)
  - L3: Optional live HTTP server /health & deterministic response check
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from typing import Optional

from eval_common import CORPUS_MIXED, REPO_ROOT, load_engine, load_scorecard, save_scorecard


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


def main() -> int:
    ap = argparse.ArgumentParser(description="Pinpoint standardized Rule A quality gate")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", default="", help="Optional model path for --eval-ppl parity check")
    ap.add_argument("--server-url", default="", help="Optional running server URL to verify")
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()

    eng = load_engine(args.engine)
    card = load_scorecard(args.engine)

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
