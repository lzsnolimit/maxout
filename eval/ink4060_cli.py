#!/usr/bin/env python3
"""Command lines and output parsers for engines whose manifest has "cli_family": "ink4060".

The CLI of these engines (tools/ink4060_cli.cpp) has no llama-bench flags. The harness uses the modes that exist:
  - cli_modes.ctx_plain    (--ctx-only L1,L2,... --ctx-gen 256, no --dspark): prefill of L tokens from position 0
                           and 128 plain greedy decode steps at depth L            -> Protocol A
  - cli_modes.test_dspark  (--test-dspark): plain against speculative decode of the built-in prompts with a token
                           comparison, the wrap test of the local window and fused 2..4-way rounds -> Protocol B, L2
  - cli_modes.nll          (--kld-corpus FILE --kld-tokens N): teacher-forced NLL / PPL  -> L1
Each function here is pure: text in, values out. The binary can run on a host that has no Python; its saved
output is then given to the harness with --from-log.
"""

import re
import shlex
from typing import Any, Dict, List, Optional

PROTOCOL_A_CTXS = [512, 2048, 4096, 8192, 16384, 32768, 65536]
# The 1-way cases that --test-dspark prints: each built-in prompt with the adaptive and the fixed draft count.
SPEC_CASES = ("code_adaptk", "code_fixed8", "math_adaptk", "math_fixed8")

_F = r"([0-9]+(?:\.[0-9]+)?)"

_RE_POOL = re.compile(r"\[INIT\] ModelRunner ready:.*?KV_pool=(\d+) tok")
_RE_CTX = re.compile(
    r"\[\s*(\d+) tok\] Prefill:\s*" + _F + r" tok/s \(" + _F + r"s\) \| (DSpark )?Decode:\s*" + _F
    + r" tok/s \(" + _F + r" ms/tok(?:, acc=" + _F + r"%, " + _F + r" tok/rnd)?\)"
)
_RE_CTX_SKIP = re.compile(r"\[\s*(\d+) tok\] skipped \(([^)]*)\)")
_RE_SPEC = re.compile(
    r"\[(\w+) \| (Adapt-K|Fixed-8)\] Plain:\s*" + _F + r" tok/s \| DSpark:\s*" + _F + r" tok/s \(" + _F
    + r"x\) \| Accept: " + _F + r"% \(" + _F + r" tok/rnd\) \| ExactParity: (100% EXACT|DIFF)"
)
_RE_MULTI = re.compile(
    r"\[(.+?) \((\d)-Way, (\d+) rows\) \| eff=(\S+?)\] Fused \d-Way:\s*" + _F + r" tok/s \(\s*" + _F
    + r"/stream, (\d+) tok, (\d+) rnds, " + _F + r" ms/rnd, " + _F + r" tok/rnd\) \| E2E Total:\s*" + _F + r" tok/s"
)
_RE_WRAP = re.compile(r"\[SWA-1024 Wrap Rewind pos=[0-9.]+\] Exact=(YES|NO)")
_RE_NLL = re.compile(
    r"\[KLD-EVAL\] Source=(.*?) \| Prefix=(\d+) \| Tokens=(\d+) \| KV=(\S+) \| avg_NLL=" + _F + r" \| PPL=" + _F
)


def build_args(eng: Dict[str, Any], mode: str, **values: Any) -> List[str]:
    """Argument list of one CLI mode from the "cli_modes" template of the manifest."""
    modes = eng.get("cli_modes") or {}
    if mode not in modes:
        raise KeyError(f"engine manifest has no cli_modes.{mode}")
    return [part.format(**values) for part in shlex.split(modes[mode])]


def parse_pool_tokens(text: str) -> Optional[int]:
    m = _RE_POOL.search(text)
    return int(m.group(1)) if m else None


def parse_ctx_only(text: str) -> Dict[str, Any]:
    """Protocol A values of a --ctx-only run: pp_tps[L], tg_tps["1way_d<L>"], skipped lengths."""
    pp: Dict[str, float] = {}
    tg: Dict[str, float] = {}
    speculative = False
    for m in _RE_CTX.finditer(text):
        ctx = m.group(1)
        pp[ctx] = round(float(m.group(2)), 2)
        tg[f"1way_d{ctx}"] = round(float(m.group(5)), 2)
        speculative = speculative or bool(m.group(4))
    skipped = {m.group(1): m.group(2) for m in _RE_CTX_SKIP.finditer(text)}
    return {"pp_tps": pp, "tg_tps": tg, "skipped": skipped, "speculative": speculative,
            "pool_tokens": parse_pool_tokens(text)}


def parse_test_dspark(text: str) -> Dict[str, Any]:
    """Protocol B values of a --test-dspark run."""
    cases: Dict[str, Any] = {}
    for m in _RE_SPEC.finditer(text):
        tps = float(m.group(4))
        cases[f"{m.group(1)}_{m.group(2).lower().replace('-', '')}"] = {
            "plain_tps": float(m.group(3)),
            "spec_tps": tps,
            "speedup": float(m.group(5)),
            "tpot_ms": round(1000.0 / tps, 2) if tps > 0 else None,
            "accept_pct": float(m.group(6)),
            "tokens_per_round": float(m.group(7)),
            "exact": m.group(8) == "100% EXACT",
        }
    multi: List[Dict[str, Any]] = []
    for m in _RE_MULTI.finditer(text):
        multi.append({
            "label": m.group(1).strip(),
            "ways": int(m.group(2)),
            "rows": int(m.group(3)),
            "effort": m.group(4),
            "fused_tps": float(m.group(5)),
            "per_stream_tps": float(m.group(6)),
            "ms_per_round": float(m.group(9)),
            "tokens_per_round": float(m.group(10)),
            "e2e_total_tps": float(m.group(11)),
        })
    wrap = _RE_WRAP.search(text)
    complete = all(name in cases for name in SPEC_CASES)
    return {
        "cases": cases,
        "multi": multi,
        "cases_complete": complete,
        # exact only when each expected case is there and exact, and no repeat of a fused run gave other tokens
        "parity_exact": (complete and all(c["exact"] for c in cases.values())
                         and "[MULTI-REPEAT]" not in "".join(l for l in text.splitlines() if "output=DIFF" in l)) if cases else None,
        "wrap_rewind_exact": (wrap.group(1) == "YES") if wrap else None,
        "pool_tokens": parse_pool_tokens(text),
    }


def parse_nll(text: str) -> Optional[Dict[str, Any]]:
    """Teacher-forced result line of a --kld-corpus run, or None when the run did not print one."""
    m = _RE_NLL.search(text)
    if not m:
        return None
    return {"source": m.group(1), "prefix": int(m.group(2)), "tokens": int(m.group(3)), "kv": m.group(4),
            "nll": float(m.group(5)), "ppl": float(m.group(6))}


def parse_fast_launches(text: str) -> Optional[int]:
    """Sum of the fast-path launch counters of the last "[LAUNCH-COUNT]" line, or None when there is no line.

    The master switch of the reference kernels gives 0: this is how a reference run is told from a default run.
    """
    lines = [l for l in text.splitlines() if "[LAUNCH-COUNT]" in l]
    if not lines:
        return None
    return sum(int(v) for k, v in re.findall(r"(\w+)=(\d+)", lines[-1]) if not k.startswith("ntile_"))


def spec_summary(spec: Dict[str, Any]) -> str:
    """Leaderboard text of the 1-way speculative cell; marked when the tokens are not those of plain decode."""
    vals = sorted(c["spec_tps"] for c in spec.get("cases", {}).values())
    if not vals:
        return ""
    text = f"`{vals[0]:.1f}`" if len(vals) == 1 else f"`{vals[0]:.1f}-{vals[-1]:.1f}`"
    return text if spec.get("parity_exact") is True else text + " (not exact)"
