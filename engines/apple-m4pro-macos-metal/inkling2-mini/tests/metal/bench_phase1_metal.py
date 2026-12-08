#!/usr/bin/env python3
"""Phase 1 Quality Gate & Single-Stream Roof-Line Benchmark for ink4060-metal (M4 Pro).

Runs:
  1. CTest suite in build-metal (all 4 host CTests + metal_kernels parity/microbench).
  2. Real-26.4B diagnostics (`ink4060_cli --profile-diag`):
       - Teacher-forced PPL on fixed 188-token passage
       - Prefill(24) vs 24x Decode(1) logit parity (`max_abs_diff`, `top1 == EXACT`)
       - Per-component timing profile (prefill chunk=512 & decode 1-row)
  3. 10K-token corpus quality gate (`tests/data/realistic_mixed_corpus.txt`):
       - Full 10K-token `k4v4-g3` avg_NLL / PPL check against Windows dq6-pi reference
         (Windows dq6-pi k4v4-g3: avg_NLL ~0.7374..0.7377, PPL ~2.091; sq15-lossless ref: 0.7155 / 2.045)
       - Optional exact `--eval-kld-ref` if `INK4060_KLD_REF` is provided
       - Self-KLD parity on 512-token slice: `k4v4-g3` vs `k8v4` AND `--kld-chunk-rows 4` multi-row vs 1-row
  4. 1-way pure decode tok/s + cold prefill tok/s (`--no-dspark`, `--ctx-only 2048,8192`)
     + effective memory bandwidth utilization vs M4 Pro 273 GB/s roof-line (~3.55 GB active weights/tok).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUILD_DIR = REPO_ROOT / "build-metal"
DEFAULT_WEIGHTS = REPO_ROOT / "weights" / "ink4060-12g-tight-dq6-pi.ik4060"
CORPUS_PATH = REPO_ROOT / "tests" / "data" / "realistic_mixed_corpus.txt"
EXPECTED_WEIGHTS_SIZE = 14_682_033_040
M4_PRO_BW_GBS = 273.0
# Active weight bytes read per 1-row decode step on 12g-tight-dq6-pi (~3.55 GB/tok across 48 visits)
ACTIVE_BYTES_PER_TOK_GB = 3.55


def run_cmd(cmd: list[str], cwd: Path, label: str, timeout_s: int = 900) -> str:
    print(f"\n=== [{label}] ===")
    print("CMD:", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    combined = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
    print(combined.strip())
    if proc.returncode != 0:
        raise RuntimeError(f"[{label}] FAILED with exit code {proc.returncode}")
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 Metal Quality & Speed Gate")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--kld-ref", type=str, default=os.environ.get("INK4060_KLD_REF", ""))
    parser.add_argument("--kv-mib", type=int, default=2048, help="Explicit KV pool MiB to avoid swap on 48 GiB unified RAM")
    parser.add_argument("--skip-10k", action="store_true", help="Score 1024 tokens instead of full 10K for fast iteration")
    args = parser.parse_args()

    build_dir = args.build_dir.resolve()
    cli_bin = build_dir / "ink4060_cli"
    model_path = args.model.resolve()

    if not cli_bin.exists():
        raise FileNotFoundError(f"ink4060_cli not found at {cli_bin}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found at {model_path}")
    actual_size = model_path.stat().st_size
    if actual_size != EXPECTED_WEIGHTS_SIZE:
        raise RuntimeError(
            f"Model size mismatch: got {actual_size} B, expected {EXPECTED_WEIGHTS_SIZE} B (transfer still in progress?)"
        )
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"KLD corpus not found at {CORPUS_PATH}")

    # 1. Run full CTest suite (host + metal_kernels)
    run_cmd(["ctest", "--output-on-failure"], cwd=build_dir, label="1. CTest Suite (Host + Metal Kernels)", timeout_s=180)

    kv_args = ["--kv-mib", str(args.kv_mib)]

    # 2. Real-26.4B --profile-diag (PPL + Prefill(24) vs 24x Decode(1) + component timings)
    diag_out = run_cmd(
        [
            str(cli_bin),
            "--model", str(model_path),
            "--kv-quant", "k4v4-g3",
            *kv_args,
            "--chunk", "512",
            "--no-dspark",
            "--ssd-cache-dir", "off",
            "--profile-diag",
        ],
        cwd=REPO_ROOT,
        label="2. Real-26.4B --profile-diag (PPL + Prefill vs Decode Parity)",
        timeout_s=300,
    )
    m_parity = re.search(
        r"Real-26\.4B Prefill\(24\) vs 24x Decode\(1\): max_abs_diff=([0-9.]+) \| top1 pre=(-?\d+) dec=(-?\d+) \((\w+)\)",
        diag_out,
    )
    if not m_parity:
        raise RuntimeError("Could not parse Prefill(24) vs Decode(1) parity line from --profile-diag")
    parity_diff = float(m_parity.group(1))
    parity_top1 = m_parity.group(4)
    print(f"[GATE] Prefill(24) vs 24x Decode(1): max_abs_diff={parity_diff:.6f}, top1={parity_top1}")
    if parity_top1 != "EXACT" or parity_diff > 2.5:
        raise RuntimeError(f"Prefill vs Decode parity failed: diff={parity_diff}, top1={parity_top1}")

    # 3. Quality Gate on realistic_mixed_corpus.txt
    kld_cmd = [
        str(cli_bin),
        "--model", str(model_path),
        "--kv-quant", "k4v4-g3",
        *kv_args,
        "--chunk", "512",
        "--no-dspark",
        "--ssd-cache-dir", "off",
        "--kld-corpus", str(CORPUS_PATH),
    ]
    if args.skip_10k:
        kld_cmd += ["--kld-tokens", "1024"]
    if args.kld_ref:
        kld_cmd += ["--eval-kld-ref", args.kld_ref]

    kld_out = run_cmd(
        kld_cmd,
        cwd=REPO_ROOT,
        label="3a. 10K-Token Corpus Quality Gate (k4v4-g3)",
        timeout_s=900,
    )
    m_nll = re.search(r"avg_NLL=([0-9.]+) \| PPL=([0-9.]+)", kld_out)
    if not m_nll:
        raise RuntimeError("Could not parse avg_NLL / PPL from KLD eval output")
    avg_nll = float(m_nll.group(1))
    ppl = float(m_nll.group(2))
    print(f"[GATE] Corpus k4v4-g3: avg_NLL={avg_nll:.5f}, PPL={ppl:.4f} (Win dq6-pi ref: ~0.7375 / ~2.091)")
    if not args.skip_10k and (avg_nll > 0.80 or avg_nll < 0.68):
        raise RuntimeError(f"10K corpus avg_NLL out of expected dq6-pi band [0.68, 0.80]: got {avg_nll:.5f}")

    # 3b. Self-KLD on 512 tokens: k8v4 dump vs k4v4-g3 AND multi-row R=4 vs 1-row
    with tempfile.TemporaryDirectory(prefix="ink4060_kld_") as tmpdir:
        ref_bin = Path(tmpdir) / "ref_k8v4_512.bin"
        run_cmd(
            [
                str(cli_bin),
                "--model", str(model_path),
                "--kv-quant", "k8v4",
                *kv_args,
                "--chunk", "512",
                "--no-dspark",
                "--ssd-cache-dir", "off",
                "--kld-corpus", str(CORPUS_PATH),
                "--kld-tokens", "512",
                "--eval-kld-dump", str(ref_bin),
            ],
            cwd=REPO_ROOT,
            label="3b. Dump 512-tok k8v4 Reference Logits",
            timeout_s=300,
        )
        cmp_k4 = run_cmd(
            [
                str(cli_bin),
                "--model", str(model_path),
                "--kv-quant", "k4v4-g3",
                *kv_args,
                "--chunk", "512",
                "--no-dspark",
                "--ssd-cache-dir", "off",
                "--kld-corpus", str(CORPUS_PATH),
                "--kld-tokens", "512",
                "--eval-kld-ref", str(ref_bin),
            ],
            cwd=REPO_ROOT,
            label="3c. Self-KLD: k4v4-g3 vs k8v4 (512 tok)",
            timeout_s=300,
        )
        cmp_r4 = run_cmd(
            [
                str(cli_bin),
                "--model", str(model_path),
                "--kv-quant", "k4v4-g3",
                *kv_args,
                "--chunk", "512",
                "--no-dspark",
                "--ssd-cache-dir", "off",
                "--kld-corpus", str(CORPUS_PATH),
                "--kld-tokens", "512",
                "--kld-chunk-rows", "4",
                "--eval-kld-ref", str(ref_bin),
            ],
            cwd=REPO_ROOT,
            label="3d. Multi-Row KLD: k4v4-g3 R=4 vs k8v4 (512 tok)",
            timeout_s=300,
        )
        for tag, text in [("k4v4-g3 vs k8v4", cmp_k4), ("k4v4-g3 R=4 vs k8v4", cmp_r4)]:
            m_k = re.search(r"KLD=([0-9.]+) \(p99=([0-9.]+)\) \| Top1=([0-9.]+)% \| Top5=([0-9.]+)%", text)
            if not m_k:
                raise RuntimeError(f"Failed to parse KLD metrics for {tag}")
            kld_v, p99_v, t1_v, t5_v = map(float, m_k.groups())
            print(f"[GATE] {tag}: KLD={kld_v:.6f} (p99={p99_v:.6f}), Top1={t1_v:.2f}%, Top5={t5_v:.2f}%")
            if kld_v > 0.05 or t1_v < 94.0 or t5_v < 99.5:
                raise RuntimeError(f"Self-KLD gate failed for {tag}: KLD={kld_v}, Top1={t1_v}%, Top5={t5_v}%")

    # 4. 1-way pure decode & cold prefill speed benchmark (--no-dspark)
    ctx_out = run_cmd(
        [
            str(cli_bin),
            "--model", str(model_path),
            "--kv-quant", "k4v4-g3",
            *kv_args,
            "--chunk", "512",
            "--no-dspark",
            "--ssd-cache-dir", "off",
            "--ctx-only", "2048,8192",
            "--ctx-gen", "128",
        ],
        cwd=REPO_ROOT,
        label="4. 1-Way Pure Decode & Cold Prefill Benchmark (2K & 8K ctx)",
        timeout_s=300,
    )

    gen_out = run_cmd(
        [
            str(cli_bin),
            "--model", str(model_path),
            "--kv-quant", "k4v4-g3",
            *kv_args,
            "--chunk", "512",
            "--no-dspark",
            "--ssd-cache-dir", "off",
            "--max-tokens", "256",
            "--temp", "0.0",
            "--prompt", "Write a complete, well-commented Python implementation of an LRU cache using a doubly linked list and hash map, and explain each method.",
        ],
        cwd=REPO_ROOT,
        label="5. 1-Way Short-Context Pure Decode (256 tok greedy)",
        timeout_s=180,
    )
    m_dec = re.search(r"Done:\s+(\d+)\s+tokens in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)", gen_out)
    if m_dec:
        dec_tps = float(m_dec.group(3))
        eff_bw = dec_tps * ACTIVE_BYTES_PER_TOK_GB
        print(
            f"\n=== PHASE 1 SUMMARY ===\n"
            f"  1-way pure decode (no DSpark) : {dec_tps:.2f} tok/s "
            f"(~{eff_bw:.1f} GB/s = {eff_bw / M4_PRO_BW_GBS * 100.0:.1f}% of 273 GB/s M4 Pro roof-line)\n"
            f"  Prefill(24) vs 24x Decode(1)  : max_abs_diff={parity_diff:.6f}, top1={parity_top1}\n"
            f"  Corpus k4v4-g3 quality        : avg_NLL={avg_nll:.5f}, PPL={ppl:.4f}\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
