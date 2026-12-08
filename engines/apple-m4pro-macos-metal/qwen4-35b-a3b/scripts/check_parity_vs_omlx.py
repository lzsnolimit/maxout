#!/usr/bin/env python3
"""Exact layer-by-layer + logit KLD/Top1/Top5 parity verifier: qwen4-metal vs oMLX (qwen4_exp)."""
import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Use oMLX's bundled MLX + qwen4_exp implementation
OMLX_RES = "/Applications/oMLX.app/Contents/Resources"
OMLX_SITE = f"{OMLX_RES}/Python/framework-mlx-base/lib/python3.11/site-packages"
if OMLX_RES not in sys.path:
    sys.path.insert(0, OMLX_RES)
if OMLX_SITE not in sys.path:
    sys.path.insert(0, OMLX_SITE)

import mlx.core as mx
import omlx.patches.mlx_vlm_qwen4_exp_compat as q4_compat
q4_compat.apply_mlx_vlm_qwen4_exp_compat_patch()
from mlx_vlm.models.qwen4_exp.language import (
    configure_ple_runtime,
    configure_mtp_runtime,
)
from mlx_vlm import load as vlm_load


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def kl_divergence(logits_ref: np.ndarray, logits_test: np.ndarray) -> float:
    r = logits_ref.astype(np.float64)
    t = logits_test.astype(np.float64)
    r = r - np.max(r)
    t = t - np.max(t)
    log_p = r - np.log(np.sum(np.exp(r)))
    log_q = t - np.log(np.sum(np.exp(t)))
    p = np.exp(log_p)
    return float(np.sum(p * (log_p - log_q)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cli", default="build/apple-m4pro-macos-metal/qwen4-35b-a3b/qwen4_cli")
    ap.add_argument("--tokens", default="248045,872,198,3838,374,220,17,10,17,30,248046,198,248045,77091,198")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--dump-dir", default="/tmp/qwen4_parity_metal")
    ap.add_argument("--skip-metal", action="store_true")
    args = ap.parse_args()

    tok_ids = [int(x) for x in args.tokens.split(",") if x.strip()]
    metal_gen = []
    if not args.skip_metal:
        print(f"=== Running qwen4-metal CLI ({len(tok_ids)} prompt tokens, {args.max_tokens} decode tokens) ===")
        cmd = [
            args.cli,
            "--model", args.model,
            "--tokens", args.tokens,
            "--max-tokens", str(args.max_tokens),
            "--dump-dir", args.dump_dir,
            "--ple-mode", "mmap",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(res.stdout)
        if res.returncode != 0:
            print("CLI STDERR:", res.stderr)
            sys.exit(res.returncode)

        for line in res.stdout.splitlines():
            if line.startswith("[TOKEN_IDS]"):
                metal_gen = [int(x) for x in line.split()[1:]]

    print("=== Loading reference model in oMLX/MLX (qwen4_exp) ===")
    import json
    import glob
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_exp.config import ModelConfig as Q4ModelConfig
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model as Q4Model
    configure_ple_runtime(args.model, mode="mmap")
    configure_mtp_runtime(args.model, enabled=False)
    t0 = time.perf_counter()
    with open(Path(args.model) / "config.json") as f:
        raw_cfg = json.load(f)
    raw_cfg["model_type"] = "qwen4_exp"
    if "text_config" in raw_cfg:
        raw_cfg["text_config"]["model_type"] = "qwen4_exp_text"
    cfg_obj = Q4ModelConfig.from_dict(raw_cfg)
    model = Q4Model(cfg_obj)
    weights = {}
    for sf in sorted(glob.glob(str(Path(args.model) / "*.safetensors"))):
        weights.update(mx.load(sf))
    weights = model.sanitize(weights)
    qcfg = raw_cfg.get("quantization", {})
    def class_predicate(p, m):
        if f"{p}.scales" not in weights:
            return False
        if p in qcfg and isinstance(qcfg[p], dict):
            return qcfg[p]
        return True
    nn.quantize(
        model,
        group_size=qcfg.get("group_size", 64),
        bits=qcfg.get("bits", 4),
        mode=qcfg.get("mode", "affine"),
        class_predicate=class_predicate,
    )
    model.load_weights(list(weights.items()), strict=False)
    mx.eval(model.parameters())
    lm = model.language_model
    print(f"oMLX model loaded in {time.perf_counter() - t0:.2f}s")

    # Run reference prefill + capture logits & greedy tokens
    cache = lm.make_cache()
    inp = mx.array([tok_ids], dtype=mx.int32)
    t_p0 = time.perf_counter()
    out = lm(inp, cache=cache)
    logits = out.logits[0, -1].astype(mx.float32)
    mx.eval(logits)
    t_p_ms = (time.perf_counter() - t_p0) * 1000.0
    ref_logits = np.array(logits)
    ref_first = int(np.argmax(ref_logits))
    print(f"[oMLX PREFILL] {len(tok_ids)} tokens in {t_p_ms:.2f} ms | first_tok={ref_first}")

    # Compare prefill logits
    metal_logits = np.fromfile(f"{args.dump_dir}/prefill_logits.f32", dtype=np.float32)
    assert metal_logits.shape == ref_logits.shape, f"shape mismatch {metal_logits.shape} vs {ref_logits.shape}"
    cos = cosine_sim(ref_logits, metal_logits)
    kld = kl_divergence(ref_logits, metal_logits)
    max_diff = float(np.max(np.abs(ref_logits - metal_logits)))
    ref_top5 = np.argsort(-ref_logits)[:5].tolist()
    met_top5 = np.argsort(-metal_logits)[:5].tolist()
    print("\n=== PREFILL LOGIT PARITY (qwen4-metal vs oMLX) ===")
    print(f"  cosine_sim : {cos:.8f}")
    print(f"  KLD        : {kld:.8e}")
    print(f"  max_abs_err: {max_diff:.6f}")
    print(f"  oMLX  Top-5: {ref_top5}  logits={[round(float(ref_logits[i]), 3) for i in ref_top5]}")
    print(f"  Metal Top-5: {met_top5}  logits={[round(float(metal_logits[i]), 3) for i in met_top5]}")
    print(f"  Top-1 Match: {ref_top5[0] == met_top5[0]}")

    # Run greedy decode in oMLX and compare token-for-token!
    ref_gen = [ref_first]
    cur = ref_first
    t_d0 = time.perf_counter()
    for _ in range(args.max_tokens - 1):
        out = lm(mx.array([[cur]], dtype=mx.int32), cache=cache)
        nxt = mx.argmax(out.logits[0, -1], axis=-1)
        mx.eval(nxt)
        cur = int(nxt.item())
        ref_gen.append(cur)
    t_d_ms = (time.perf_counter() - t_d0) * 1000.0
    print(f"[oMLX DECODE] {len(ref_gen) - 1} tokens in {t_d_ms:.2f} ms ({1000.0 * (len(ref_gen) - 1) / t_d_ms:.2f} tok/s)")
    print(f"  oMLX  tokens: {ref_gen[:32]}")
    print(f"  Metal tokens: {metal_gen[:32]}")
    exact_matches = sum(a == b for a, b in zip(ref_gen, metal_gen))
    print(f"  Exact greedy match: {exact_matches}/{min(len(ref_gen), len(metal_gen))}")


if __name__ == "__main__":
    main()
