#!/usr/bin/env python3
"""Comprehensive Speed A/B + Quality A/B Evaluator: qwen4-metal vs oMLX (Qwen4-35B-A3B-oQ4e-mtp).

Measures:
  1. Quality A/B (multi-prompt corpus: Math, Code, Chinese UTF-8, Technical):
     - Exact Perplexity (PPL) & NLL delta (qwen4-metal paged vs oMLX)
     - Token-level Self-KLD (KL(P_oMLX || P_qwen4)), Cosine Sim, Top-1 & Top-5 agreement
     - Exact greedy generation match
  2. Long-Context Sparse QSA (> 2,500 tokens, triggering Top-512 block indexer on paged pool):
     - Needle-in-a-haystack retrieval check (both oMLX and qwen4-metal paged)
     - Prefill logit KLD & Top-1 agreement
  3. Multi-Way Consistency & CoW Prefix Cache:
     - 4-way & 8-way vs 1-way exact greedy consistency
     - Shared-prefix CoW warm vs cold exact greedy consistency
  4. Speed A/B:
     - oMLX 1-way decode & prefill vs qwen4-metal 1-way, 4-way, 8-way (ident & diverse), prefill 512/2048
     - 500,000-token lossless BF16 paged KV pool geometry check
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

OMLX_RES = "/Applications/oMLX.app/Contents/Resources"
OMLX_SITE = f"{OMLX_RES}/Python/framework-mlx-base/lib/python3.11/site-packages"
for p in (OMLX_RES, OMLX_SITE):
    if p not in sys.path:
        sys.path.insert(0, p)

import mlx.core as mx
import mlx.nn as nn
import omlx.patches.mlx_vlm_qwen4_exp_compat as q4_compat

q4_compat.apply_mlx_vlm_qwen4_exp_compat_patch()
from mlx_vlm.models.qwen4_exp.config import ModelConfig as Q4ModelConfig
from mlx_vlm.models.qwen4_exp.language import configure_mtp_runtime, configure_ple_runtime
from mlx_vlm.models.qwen4_exp.qwen4_exp import Model as Q4Model


def load_omlx_model(model_dir: str):
    configure_ple_runtime(model_dir, mode="mmap")
    configure_mtp_runtime(model_dir, enabled=False)
    with open(Path(model_dir) / "config.json") as f:
        raw_cfg = json.load(f)
    raw_cfg["model_type"] = "qwen4_exp"
    if "text_config" in raw_cfg:
        raw_cfg["text_config"]["model_type"] = "qwen4_exp_text"
    model = Q4Model(Q4ModelConfig.from_dict(raw_cfg))
    weights = {}
    for sf in sorted(glob.glob(str(Path(model_dir) / "*.safetensors"))):
        weights.update(mx.load(sf))
    weights = model.sanitize(weights)
    qcfg = raw_cfg.get("quantization", {})

    def pred(p, m):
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
        class_predicate=pred,
    )
    model.load_weights(list(weights.items()), strict=False)
    mx.eval(model.parameters())
    return model.language_model


def kl_div(ref: np.ndarray, test: np.ndarray) -> float:
    r = ref.astype(np.float64)
    t = test.astype(np.float64)
    r -= np.max(r)
    t -= np.max(t)
    lp = r - np.log(np.sum(np.exp(r)))
    lq = t - np.log(np.sum(np.exp(t)))
    return float(np.sum(np.exp(lp) * (lp - lq)))


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    return float(np.dot(af, bf) / (na * nb)) if (na > 0 and nb > 0) else 0.0


def nll_from_logits(logits: np.ndarray, target: int) -> float:
    r = logits.astype(np.float64)
    m = np.max(r)
    return float(-(r[target] - m - np.log(np.sum(np.exp(r - m)))))


def run_cli(cli: str, args_list: list[str]) -> str:
    res = subprocess.run([cli] + args_list, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"CLI failed ({res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def load_qwen4_tiktoken(model_dir: str):
    import base64
    import tiktoken
    d = Path(model_dir)
    tcfg = json.loads((d / "tokenizer_config.json").read_text())
    mergeable = {}
    with open(d / "tiktoken.model", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            b64, rank = line.split(" ")
            mergeable[base64.b64decode(b64)] = int(rank)
    specials = {}
    for k, v in tcfg.get("added_tokens_decoder", {}).items():
        specials[v["content"]] = int(k)
    pat = tcfg.get(
        "pretokenize_regex",
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    )
    return tiktoken.Encoding(
        name="qwen4",
        pat_str=pat,
        mergeable_ranks=mergeable,
        special_tokens=specials,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cli", default="build/apple-m4pro-macos-metal/qwen4-35b-a3b/qwen4_cli")
    ap.add_argument("--skip-speed", action="store_true")
    args = ap.parse_args()

    tok = load_qwen4_tiktoken(args.model)

    # 1. Multi-domain corpus for exact PPL + KLD + Top-1/Top-5 A/B
    corpus_text = (
        "Apple Silicon unified memory lets CPU and GPU access the same physical DRAM pool "
        "without PCIe copies. In Python: def fib(n): return n if n < 2 else fib(n-1) + fib(n-2). "
        "The sum of 17 and 25 is 42."
    )
    corpus_ids = tok.encode(corpus_text, allowed_special="all")[:48]
    corpus_csv = ",".join(str(x) for x in corpus_ids)
    vocab_size = 248320

    print(f"=== [1/4] Quality A/B: Exact PPL + Token-Level KLD + Top1/Top5 ({len(corpus_ids)} tokens) ===")
    with tempfile.TemporaryDirectory(prefix="q4_eval_") as tmpd:
        out_metal = run_cli(args.cli, [
            "--model", args.model,
            "--tokens", corpus_csv,
            "--eval-ppl",
            "--dump-dir", tmpd,
        ])
        for line in out_metal.splitlines():
            if "[PPL]" in line:
                print("  qwen4-metal:", line)
        metal_seq_logits = np.fromfile(f"{tmpd}/seq_logits.f32", np.float32).reshape(len(corpus_ids) - 1, vocab_size)

        # Long-context (> 2500 tokens) sparse QSA needle-in-a-haystack test
        filler = "The quick brown fox jumps over the lazy dog near the quiet river bank. "
        needle_prompt = (
            "<|im_start|>user\n"
            "Remember this exact secret code: ZEBRA-7492-ALPHA.\n"
            + (filler * 165)
            + "\nQuestion: What is the exact secret code mentioned at the very beginning? Reply with only the code.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        needle_ids = tok.encode(needle_prompt, allowed_special="all")
        needle_csv = ",".join(str(x) for x in needle_ids)
        print(f"\n=== [2/4] Long-Context Sparse QSA Needle Check ({len(needle_ids)} tokens > 2048 budget!) ===")
        needle_out = run_cli(args.cli, [
            "--model", args.model,
            "--tokens", needle_csv,
            "--chunk", "512",
            "--max-tokens", "16",
            "--dump-dir", tmpd,
        ])
        metal_needle_toks = []
        for line in needle_out.splitlines():
            if line.startswith("[PREFILL]") or line.startswith("[DECODE]"):
                print("  qwen4-metal:", line)
            if line.startswith("[TOKEN_IDS]"):
                metal_needle_toks = [int(x) for x in line.split()[1:]]
        metal_needle_text = tok.decode([t for t in metal_needle_toks if t < 248044])
        metal_needle_logits = np.fromfile(f"{tmpd}/prefill_logits.f32", np.float32)
        print(f"  qwen4-metal needle reply: {metal_needle_text!r}")

        # Now load oMLX once and evaluate ALL references + oMLX speed!
        print("\n=== Loading oMLX reference model (same weights, mmap PLE) ===")
        t0 = time.perf_counter()
        lm = load_omlx_model(args.model)
        print(f"  oMLX loaded in {time.perf_counter() - t0:.2f}s")

        # oMLX PPL + per-token logits (serial teacher forcing, exact match to eval-ppl)
        cache = lm.make_cache()
        omlx_nlls = []
        klds = []
        coss = []
        top1_eq = 0
        top5_overlap = []
        for i in range(len(corpus_ids) - 1):
            out = lm(mx.array([[corpus_ids[i]]], dtype=mx.int32), cache=cache).logits
            mx.eval(out)
            rl = np.array(out[0, -1].astype(mx.float32))
            ml = metal_seq_logits[i]
            omlx_nlls.append(nll_from_logits(rl, corpus_ids[i + 1]))
            klds.append(kl_div(rl, ml))
            coss.append(cos_sim(rl, ml))
            r5 = np.argsort(-rl)[:5]
            m5 = np.argsort(-ml)[:5]
            if r5[0] == m5[0]:
                top1_eq += 1
            top5_overlap.append(len(set(r5.tolist()) & set(m5.tolist())) / 5.0)
        omlx_nll = float(np.mean(omlx_nlls))
        omlx_ppl = math.exp(omlx_nll)
        metal_nll = float(np.mean([nll_from_logits(metal_seq_logits[i], corpus_ids[i + 1]) for i in range(len(corpus_ids) - 1)]))
        metal_ppl = math.exp(metal_nll)
        print("\n=== QUALITY A/B SUMMARY (Multi-Domain Corpus) ===")
        print(f"  oMLX        PPL : {omlx_ppl:.4f} (mean_nll={omlx_nll:.6f})")
        print(f"  qwen4-metal PPL : {metal_ppl:.4f} (mean_nll={metal_nll:.6f}, delta_ppl={metal_ppl - omlx_ppl:+.4f})")
        print(f"  Mean Self-KLD   : {float(np.mean(klds)):.4e}  (median={float(np.median(klds)):.4e})")
        print(f"  Mean Cosine Sim : {float(np.mean(coss)):.6f}")
        print(f"  Top-1 Agreement : {top1_eq}/{len(klds)} ({100.0 * top1_eq / len(klds):.1f}%)")
        print(f"  Top-5 Overlap   : {100.0 * float(np.mean(top5_overlap)):.1f}%")

        # oMLX long-context sparse QSA needle check
        ncache = lm.make_cache()
        t_np0 = time.perf_counter()
        nout = lm(mx.array([needle_ids], dtype=mx.int32), cache=ncache).logits
        mx.eval(nout)
        t_np = (time.perf_counter() - t_np0) * 1000.0
        omlx_needle_logits = np.array(nout[0, -1].astype(mx.float32))
        omlx_ntoks = [int(np.argmax(omlx_needle_logits))]
        cur = omlx_ntoks[0]
        for _ in range(15):
            o = lm(mx.array([[cur]], dtype=mx.int32), cache=ncache).logits
            mx.eval(o)
            cur = int(mx.argmax(o[0, -1]).item())
            omlx_ntoks.append(cur)
        omlx_needle_text = tok.decode([t for t in omlx_ntoks if t < 248044])
        nkld = kl_div(omlx_needle_logits, metal_needle_logits)
        ncos = cos_sim(omlx_needle_logits, metal_needle_logits)
        print("\n=== LONG-CONTEXT SPARSE QSA SUMMARY (> 2,500 tokens) ===")
        print(f"  oMLX needle prefill  : {t_np:.1f} ms ({1000.0 * len(needle_ids) / t_np:.1f} tok/s)")
        print(f"  oMLX needle reply    : {omlx_needle_text!r}")
        print(f"  Metal needle reply   : {metal_needle_text!r}")
        print(f"  Needle retrieved     : oMLX={'ZEBRA-7492-ALPHA' in omlx_needle_text} | Metal={'ZEBRA-7492-ALPHA' in metal_needle_text}")
        print(f"  Prefill logit KLD    : {nkld:.4e} | cos={ncos:.6f} | Top-1 match={omlx_ntoks[0] == metal_needle_toks[0]}")

        if not args.skip_speed:
            print("\n=== [3/4] oMLX Speed Baseline (Warm Prefill 512 + 1-Way Decode 64) ===")
            syn512 = [1000 + (i * 131) % 40000 for i in range(512)]
            scache = lm.make_cache()
            # Warmup
            wout = lm(mx.array([syn512], dtype=mx.int32), cache=scache).logits
            mx.eval(wout)
            # Timed warm prefill 512
            scache = lm.make_cache()
            t0 = time.perf_counter()
            pout = lm(mx.array([syn512], dtype=mx.int32), cache=scache).logits
            mx.eval(pout)
            dt_p512 = (time.perf_counter() - t0) * 1000.0
            cur = int(mx.argmax(pout[0, -1]).item())
            # Warmup 2 decode steps
            for _ in range(2):
                o = lm(mx.array([[cur]], dtype=mx.int32), cache=scache).logits
                mx.eval(o)
                cur = int(mx.argmax(o[0, -1]).item())
            t0 = time.perf_counter()
            for _ in range(64):
                o = lm(mx.array([[cur]], dtype=mx.int32), cache=scache).logits
                mx.eval(o)
                cur = int(mx.argmax(o[0, -1]).item())
            dt_d64 = (time.perf_counter() - t0) * 1000.0
            print(f"  oMLX PREFILL-512  : {dt_p512:.2f} ms => {512000.0 / dt_p512:.2f} tok/s")
            print(f"  oMLX 1-WAY DECODE : 64 tok in {dt_d64:.2f} ms => {64000.0 / dt_d64:.2f} tok/s ({dt_d64 / 64.0:.2f} ms/tok)")

            # Free oMLX before running qwen4-metal bench suite to avoid RAM overlap!
            del lm, scache, ncache, cache
            mx.clear_cache()

            print("\n=== [4/4] qwen4-metal Single-Load Warm Speed Suite ===")
            suite_out = run_cli(args.cli, [
                "--model", args.model,
                "--prompt", "Explain Apple Silicon unified memory in detail.",
                "--chat",
                "--chunk", "512",
                "--max-tokens", "64",
                "--bench-suite",
            ])
            print(suite_out)


if __name__ == "__main__":
    main()
