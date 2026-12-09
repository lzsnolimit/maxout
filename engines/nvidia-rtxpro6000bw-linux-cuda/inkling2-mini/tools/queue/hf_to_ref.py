#!/usr/bin/env python3
"""Turn the transformers (Hugging Face) run of tools/meas/c_hf_ref.py into logit dumps of format mx-logit-dump-1
(docs/REF_FORMAT.md), one file per fixed sequence.

c_hf_ref.py stores, per sequence, the final hidden state of every position as BF16 bits (<name>.hidden.npz) and
the logits of the last position that transformers computed (last_logits). This tool computes the logits of every
position with one function, the same as tools/meas/c_compare.py:
    logits = softcap * tanh((h @ W_unembed^T) / softcap)   over the first unpadded_vocab_size entries, FP32,
with the BF16 unembedding of the checkpoint (exact in FP32). It stores the top-K raw logits, lse (log-sum-exp over
the unpadded vocabulary), all logits of the last position, and in meta the largest difference between its own
last-position logits and those of transformers (check of the function).

Usage: hf_to_ref.py SEQS_JSON HF_DIR WEIGHTS_SAFETENSORS CONFIG_JSON OUT_DIR [--topk 64] [--chunk 256]
Output: OUT_DIR/<name>.npz and OUT_DIR/hf_to_ref.json (per-sequence check values).
Torch is used when it is there (GPU when there is one); else numpy (slow; for tests with small arrays).
"""
import argparse
import json
import os
import sys

import numpy as np

FORMAT = "mx-logit-dump-1"


def bf16_bits_to_f32(bits):
    """BF16 bit patterns (int16 or uint16) -> float32 values."""
    return (np.asarray(bits).astype(np.uint16).astype(np.uint32) << 16).view(np.float32)


class Unembed:
    """Soft-capped FP32 logits from BF16 hidden states; numpy or torch backend."""

    def __init__(self, w_bf16_bits, cap, vocab, torch_mod=None, device="cpu"):
        self.cap, self.vocab, self.t, self.dev = float(cap), int(vocab), torch_mod, device
        w = bf16_bits_to_f32(w_bf16_bits[:vocab])                     # V x H
        self.w = torch_mod.from_numpy(np.ascontiguousarray(w.T)).to(device) if torch_mod else np.ascontiguousarray(w.T)

    def rows(self, h_bits, k):
        """(topk_idx int32 [n,k], topk_logit float32 [n,k], lse float32 [n], logits of the last row float32 [V])."""
        h = bf16_bits_to_f32(h_bits)
        if self.t:
            t = self.t
            x = t.from_numpy(np.ascontiguousarray(h)).to(self.dev)
            lg = t.tanh((x @ self.w) / self.cap) * self.cap
            lse = t.logsumexp(lg.double(), 1).float().cpu().numpy()
            # stable order: descending value, then ascending id (sort of the top 2k by value then id)
            v, i = lg.topk(min(2 * k, lg.shape[1]), 1)
            v, i = v.cpu().numpy(), i.cpu().numpy()
            last = lg[-1].cpu().numpy()
        else:
            lg = np.tanh((h @ self.w) / self.cap) * self.cap
            m = lg.max(1, keepdims=True)
            lse = (m[:, 0].astype(np.float64) + np.log(np.exp((lg - m).astype(np.float64)).sum(1))).astype(np.float32)
            i = np.argsort(-lg, 1, kind="stable")[:, :2 * k]
            v = np.take_along_axis(lg, i, 1)
            last = lg[-1]
        order = np.lexsort((i, -v), axis=1)[:, :k]
        return (np.take_along_axis(i, order, 1).astype(np.int32), np.take_along_axis(v, order, 1).astype(np.float32),
                lse.astype(np.float32), np.asarray(last, dtype=np.float32))


def convert(seq, hidden_npz, un, k, chunk):
    """Dump members for one sequence and the check value against the transformers last-position logits."""
    z = np.load(hidden_npz)
    ids = np.asarray(seq["ids"], dtype=np.int32)
    if not np.array_equal(z["ids"].astype(np.int32), ids):
        raise ValueError("%s: token ids differ from the sequence file" % hidden_npz)
    hb = z["hidden_bf16_bits"]
    ti, tv, ls, last = [], [], [], None
    for a in range(0, len(ids), chunk):
        i, v, s, last = un.rows(hb[a:a + chunk], k)
        ti.append(i)
        tv.append(v)
        ls.append(s)
    hf_last = np.asarray(z["last_logits"], dtype=np.float32)
    n = min(len(hf_last), len(last))
    check = float(np.abs(hf_last[:n] - last[:n]).max())
    return {"tokens": ids, "topk_idx": np.concatenate(ti), "topk_logit": np.concatenate(tv), "lse": np.concatenate(ls),
            "last_logits": last}, check


def meta_bytes(extra):
    m = {"format": FORMAT, "producer": "tools/queue/hf_to_ref.py from tools/meas/c_hf_ref.py",
         "path": "Hugging Face transformers (BF16 model as transformers loads it; expert activations as transformers "
                 "computes them, see hf_run.json); final hidden state BF16, unembedding in FP32 by this tool",
         "logits": "soft-capped FP32"}
    m.update(extra)
    return np.frombuffer(json.dumps(m).encode(), dtype=np.uint8)


def load_unembed(weights, config, torch_mod, device):  # pragma: no cover - needs torch and the checkpoint
    """The BF16 unembedding of the checkpoint (read with torch: numpy has no BF16 type)."""
    from safetensors import safe_open

    with open(config) as f:
        tc = json.load(f)["text_config"]
    with safe_open(weights, framework="pt") as f:
        w = f.get_tensor("model.llm.unembed.weight")
    bits = w.view(torch_mod.int16).numpy()
    return Unembed(bits, tc["final_logit_softcapping"], tc["unpadded_vocab_size"], torch_mod, device)


def main(argv=None, torch_mod=None, unembed=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("seqs")
    ap.add_argument("hf_dir")
    ap.add_argument("weights")
    ap.add_argument("config")
    ap.add_argument("out_dir")
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=256)
    a = ap.parse_args(argv)
    if unembed is None:  # pragma: no cover - needs torch and the checkpoint (card run)
        import torch
        torch_mod = torch
        unembed = load_unembed(a.weights, a.config, torch, "cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.seqs) as f:
        seqs = json.load(f)["seqs"]
    run = {}
    p = os.path.join(a.hf_dir, "hf_run.json")
    if os.path.exists(p):
        with open(p) as f:
            run = json.load(f)
    report = {"topk": a.topk, "seqs": {}, "missing": []}
    for s in seqs:
        h = os.path.join(a.hf_dir, s["name"] + ".hidden.npz")
        if not os.path.exists(h):
            report["missing"].append(s["name"])
            continue
        d, check = convert(s, h, unembed, a.topk, a.chunk)
        extra = {"vocab": unembed.vocab, "topk": a.topk, "sequence": s["name"],
                 "check_max_abs_diff_vs_transformers_last_logits": check,
                 "transformers": run.get("transformers"), "torch": run.get("torch"),
                 "experts": run.get("experts")}
        np.savez_compressed(os.path.join(a.out_dir, s["name"] + ".npz"), meta=meta_bytes(extra), **d)
        report["seqs"][s["name"]] = {"n": len(s["ids"]), "check_max_abs_diff": check}
        print("hf_to_ref:", s["name"], len(s["ids"]), "check %.3e" % check, flush=True)
    with open(os.path.join(a.out_dir, "hf_to_ref.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("hf_to_ref: %d written, %d missing" % (len(report["seqs"]), len(report["missing"])))
    return 0 if report["seqs"] and not report["missing"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
