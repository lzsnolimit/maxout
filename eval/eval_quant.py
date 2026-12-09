#!/usr/bin/env python3
"""Maxout Standardized Quantization & Artifact Integrity Audit."""

import argparse
import hashlib
import pathlib
import subprocess
import sys

from typing import List, Optional

from eval_common import engine_path, load_engine, load_scorecard, save_scorecard


def compute_artifact_stats(path: pathlib.Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    if path.is_file():
        total = path.stat().st_size
        with path.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        return total, h.hexdigest()
    # Directory checkpoint: hash sorted config/index/safetensors metadata + sizes
    files = sorted(p for p in path.rglob("*") if p.is_file())
    for p in files:
        sz = p.stat().st_size
        total += sz
        h.update(f"{p.relative_to(path)}:{sz}\n".encode("utf-8"))
        if p.name.endswith(".json"):
            h.update(p.read_bytes())
    return total, h.hexdigest()


def find_inspect_bin(build_dir: pathlib.Path) -> Optional[pathlib.Path]:
    """The container verifier of a build directory (single-config or multi-config generator, with or without .exe)."""
    for sub in ("", "Release"):
        for name in ("ink4060_test_inspect", "ink4060_test_inspect.exe"):
            cand = build_dir / sub / name
            if cand.is_file():
                return cand
    return None


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Maxout standardized quantization & weight integrity audit")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True, help="Path to .ik4060 file or safetensors directory")
    ap.add_argument("--quant-profile", default="", help="Quantization profile tag (e.g. oQ4e-kvq8, 12g-tight-dq6)")
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args(argv)

    eng = load_engine(args.engine)
    card = load_scorecard(args.engine)
    model_path = pathlib.Path(args.model)
    if not model_path.exists():
        print(f"ERROR: model path does not exist: {model_path}", file=sys.stderr)
        return 2

    size_bytes, digest = compute_artifact_stats(model_path)
    print(f"[QUANT AUDIT] path={model_path}")
    print(f"  size   : {size_bytes / (1024**3):.3f} GiB ({size_bytes} bytes)")
    print(f"  sha256 : {digest}")

    # Run .ik4060 strict anti-trailing-payload container verifier when available
    if model_path.is_file() and model_path.suffix == ".ik4060":
        inspect_bin = find_inspect_bin(engine_path(eng["build_dir"]))
        if inspect_bin is None:
            print(f"[SKIP] ik4060 container audit: no ink4060_test_inspect in {engine_path(eng['build_dir'])} "
                  "(build the engine tests, or set build_dir in engine.local.json)")
            card["artifact"]["container_audit"] = "not run"
        else:
            r = subprocess.run([str(inspect_bin), str(model_path)], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"[FAIL] ik4060 container audit failed:\n{r.stdout}\n{r.stderr}", file=sys.stderr)
                return 1
            print("[PASS] ik4060 anti-trailing-payload & slab integrity audit")
            card["artifact"]["container_audit"] = "pass"

    card["artifact"]["size_bytes"] = size_bytes
    card["artifact"]["sha256"] = digest
    if args.quant_profile:
        card["artifact"]["quant_profile"] = args.quant_profile

    if args.record:
        out = save_scorecard(args.engine, card)
        print(f"Recorded scorecard -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
