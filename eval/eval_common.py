#!/usr/bin/env python3
"""Shared helpers for Maxout standardized evaluation scripts."""

import datetime
import json
import os
import pathlib
import subprocess
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ENGINES_DIR = REPO_ROOT / "engines"
SCORECARDS_DIR = REPO_ROOT / "scorecards"
HARDWARE_FILE = REPO_ROOT / "eval" / "hardware.json"

CORPUS_MIXED = (
    REPO_ROOT
    / "engines"
    / "nvidia-rtx4060ti-win-cuda"
    / "inkling2-mini"
    / "tests"
    / "data"
    / "realistic_mixed_corpus.txt"
)
CORPUS_LONG = (
    REPO_ROOT
    / "engines"
    / "nvidia-rtx4060ti-win-cuda"
    / "inkling2-mini"
    / "tests"
    / "data"
    / "long_context_source.txt"
)


def load_hardware() -> Dict[str, Any]:
    return json.loads(HARDWARE_FILE.read_text(encoding="utf-8"))


def load_engine(engine_id: str) -> Dict[str, Any]:
    eng_dir = ENGINES_DIR / engine_id
    manifest = eng_dir / "engine.json"
    if not manifest.exists():
        raise FileNotFoundError(f"Engine manifest not found: {manifest}")
    cfg = json.loads(manifest.read_text(encoding="utf-8"))
    local_cfg = eng_dir / "engine.local.json"
    if local_cfg.exists():
        cfg.update(json.loads(local_cfg.read_text(encoding="utf-8")))
    cfg["_dir"] = str(eng_dir)
    return cfg


NOT_SUPPORTED = "not supported by this engine"


class TargetError(Exception):
    """The HTTP target is missing or is a production instance."""


def engine_path(value: str) -> pathlib.Path:
    """Path from an engine manifest: relative to the repository root, or absolute (engine.local.json)."""
    return REPO_ROOT / value


def git_info() -> Dict[str, Any]:
    def run(cmd):
        try:
            r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        except OSError:
            return ""
        return r.stdout.strip() if r.returncode == 0 else ""

    sha = run(["git", "rev-parse", "--short", "HEAD"])
    if sha:
        # scorecards/ is the output of the harness: a record made after another record is not a dirty tree
        return {"git_sha": sha, "git_dirty": bool(run(["git", "status", "--porcelain", "--", ".", ":(exclude)scorecards"]))}
    # No git work tree (for example a tar extract on a build host): the caller names the commit.
    return {"git_sha": os.environ.get("MAXOUT_GIT_SHA", "") or "unknown", "git_dirty": False}


def capability(eng: Dict[str, Any], level: str) -> Tuple[bool, str]:
    """(supported, missing engine feature) of one contract level.

    An engine manifest can list levels that the engine cannot do in "unsupported":
    {"<level>": "<engine feature that is missing>"}. A level that is not listed is supported.
    """
    missing = (eng.get("unsupported") or {}).get(level)
    return (missing is None), (missing or "")


def mark_unsupported(card: Dict[str, Any], eng: Dict[str, Any]) -> Dict[str, str]:
    """Copy the unsupported levels of the manifest into the scorecard and return them."""
    levels = dict(eng.get("unsupported") or {})
    if levels:
        card["unsupported"] = {k: f"{NOT_SUPPORTED}: {v}" for k, v in sorted(levels.items())}
    else:
        card.pop("unsupported", None)
    return levels


def _http_get_json(url: str, timeout: float = 5.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def resolve_server_url(
    eng: Dict[str, Any],
    server_url: str = "",
    port: int = 0,
    allow_production: bool = False,
    fetch: Callable[[str], Any] = _http_get_json,
) -> str:
    """Base URL of the server under test.

    An engine that names a "production_port" in its manifest has no default target: the caller gives
    --server-url or --port. A target on that port, a target whose /api/status reports that port (a tunnel or
    a proxy to the production instance), and a target whose /api/status cannot be read (so that the harness
    cannot tell) are refused unless allow_production is set.
    Other engines keep their "default_port".
    """
    prod = eng.get("production_port")
    if server_url:
        url = server_url.rstrip("/")
    elif port:
        url = f"http://127.0.0.1:{int(port)}"
    elif prod is None:
        return f"http://127.0.0.1:{eng.get('default_port', 18090)}"
    else:
        raise TargetError(
            f"no server target: engine {eng.get('engine_id', '?')} has a production instance on port {prod}, "
            "so there is no default. Pass --server-url or --port of a test server."
        )
    if prod is None or allow_production:
        return url
    try:
        url_port = urllib.parse.urlsplit(url).port
    except ValueError as e:
        raise TargetError(f"bad server URL {url}: {e}")
    if url_port == int(prod):
        raise TargetError(
            f"refused: {url} is the production port {prod} of {eng.get('engine_id', '?')}. "
            "Use a test server on another port, or pass --allow-production."
        )
    try:
        reported = int(fetch(f"{url}/api/status")["port"])
    except Exception as e:
        raise TargetError(
            f"refused: {url}/api/status gives no port ({type(e).__name__}: {e}), so the harness cannot tell that "
            f"this is not the production instance of {eng.get('engine_id', '?')} (port {prod}). Run the harness "
            "where the status route answers (loopback of the server host or an ssh tunnel), or pass --allow-production."
        )
    if reported == int(prod):
        raise TargetError(
            f"refused: the server at {url} reports that it listens on the production port {prod}. "
            "Use a test server, or pass --allow-production."
        )
    return url


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_scorecard(engine_id: str) -> Dict[str, Any]:
    latest = SCORECARDS_DIR / engine_id / "latest.json"
    if latest.exists():
        return json.loads(latest.read_text(encoding="utf-8"))
    eng = load_engine(engine_id)
    hw_map = load_hardware()
    hw = hw_map.get(eng["hardware_id"], {})
    gi = git_info()
    return {
        "schema_version": 1,
        "engine_id": engine_id,
        "timestamp_utc": utc_now(),
        "git_sha": gi["git_sha"],
        "git_dirty": gi["git_dirty"],
        "hardware": {
            "device": eng["hardware_id"],
            "os": eng["os"],
            "backend": eng["backend"],
            "peak_bw_gbs": hw.get("measured_dram_peak_gbs", hw.get("nominal_bw_gbs", 0.0)),
            "peak_tflops_fp16": hw.get("measured_compute_peak_tflops_fp16", 0.0),
            "active_weight_gb": eng.get("active_weight_gb", 0.0),
        },
        "artifact": {
            "model_id": eng.get("default_model_id", ""),
            "quant_profile": "",
            "size_bytes": 0,
            "sha256": "",
        },
        "speed": {
            "pp_tps": {},
            "tg_tps": {},
            "roofline_bw_pct": None,
            "spec": {},
            "http": {},
            "ab_vs_prev_pct": None,
        },
        "quality": {
            "ctest_pass": None,
            "sanitizers_pass": None,
            "corpus_tokens": 0,
            "nll": None,
            "ppl": None,
            "delta_nll_vs_ref": None,
            "spec_parity_exact": None,
            "server_e2e_pass": None,
            "gate_pass": None,
        },
        "quant": {
            "ref_id": None,
            "kld": None,
            "delta_ppl": None,
            "top1_agree": None,
            "top5_agree": None,
            "min_tensor_sqnr_db": None,
            "min_tensor_cos": None,
            "needle_pass": None,
        },
    }


def save_scorecard(engine_id: str, card: Dict[str, Any], append_history: bool = True) -> pathlib.Path:
    gi = git_info()
    card["timestamp_utc"] = utc_now()
    card["git_sha"] = gi["git_sha"]
    card["git_dirty"] = gi["git_dirty"]
    out_dir = SCORECARDS_DIR / engine_id
    out_dir.mkdir(parents=True, exist_ok=True)
    latest = out_dir / "latest.json"
    latest.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    if append_history:
        with (out_dir / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(card, separators=(",", ":")) + "\n")
    return latest
