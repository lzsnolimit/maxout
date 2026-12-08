#!/usr/bin/env python3
"""Shared helpers for Maxout standardized evaluation scripts."""

import datetime
import json
import pathlib
import subprocess
from typing import Any, Dict, Optional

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


def git_info() -> Dict[str, Any]:
    def run(cmd):
        r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""

    sha = run(["git", "rev-parse", "--short", "HEAD"]) or "unknown"
    dirty = bool(run(["git", "status", "--porcelain"]))
    return {"git_sha": sha, "git_dirty": dirty}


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
