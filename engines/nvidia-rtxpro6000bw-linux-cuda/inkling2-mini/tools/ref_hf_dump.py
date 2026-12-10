#!/usr/bin/env python3
"""Reference logit dump from the Hugging Face transformers implementation of the model (format: docs/REF_FORMAT.md).

Usage:
  ref_hf_dump.py --ids IDS.json [IDS2.json ...] --out-prefix PREFIX [--chunk N [N ...]] [--topk 64]
                 [--mem-fraction 0.62] [--model NAME_OR_DIR] [--revision REV] [--info-json FILE] [--use-kernels]

One model load serves all token id files and all chunk sizes. The dump of IDS.json with chunk size N is
PREFIX_cN_IDS.npz. The forward is teacher forced: the tokens go through the model in calls of N tokens with the
cache of the model between the calls (N = 0: the whole sequence in one call). Two chunk sizes are two valid
evaluations of the same sequence, so their difference is the order noise of this implementation.

Values: `topk_logit` holds the logits as transformers returns them (FP32 after the final soft cap) and `lse` the
log-sum-exp over the 200,058 logits (computed in FP64). `last_logits` holds all logits of the last position.

Numeric path of this implementation (transformers 5.27.0, read in its source):
  - expert weights: the loader computes inner value x block scale x (amax / denominator) in FP32 and rounds the
    result to BF16 (core_model_loading.py, class Inkling2LoopDequantizeExperts);
  - expert activations: BF16 (modeling_inkling2_loop.py, class Inkling2LoopExperts: F.linear on the BF16 input).
The tool proves the path of each run with hooks on the expert modules: class, weight dtype, input dtype and call
count are in `meta.experts` and in the --info-json file.

Kernels from the Hub: when the package `kernels` is installed, transformers replaces the short convolution with a
compiled kernel that it downloads (`use_kernels`, default on). This tool loads the model with `use_kernels=False`
(the PyTorch code of the model file). --use-kernels keeps the default of transformers; it needs network access.

This file is a measurement tool. It needs the card, torch and transformers; its unit test uses test doubles.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

VOCAB = 200058
MARGIN = 8
LSE_ROWS = 256


def order_topk(vals, idx, k):
    """First k (value, id) pairs of each row of the candidates [T, C]: descending value, equal values in ascending id."""
    order = np.lexsort((idx, -vals.astype(np.float64)), axis=-1)[:, :k]
    return np.take_along_axis(vals, order, axis=-1), np.take_along_axis(idx, order, axis=-1)


def full_row_topk(row, k):
    """The same order for one full row of logits [V]."""
    order = np.lexsort((np.arange(row.shape[0]), -row.astype(np.float64)))[:k]
    return row[order], order.astype(np.int32)


def chunk_topk(torch, logits, k):
    """Top k of each row of the device tensor logits [T, V] in the order of the format. Returns (values, ids, lse)."""
    k = min(k, logits.shape[-1])
    cand = min(k + MARGIN, logits.shape[-1])
    top = torch.topk(logits, cand, dim=-1)
    vals = top.values.cpu().numpy().astype(np.float32)
    idx = top.indices.cpu().numpy().astype(np.int32)
    out_v, out_i = order_topk(vals, idx, k)
    # A row whose last candidate has the value of entry k - 1 can have more equal values outside the candidates.
    for r in np.nonzero(vals.min(axis=-1) == out_v[:, k - 1])[0].tolist():
        if cand < logits.shape[-1]:
            out_v[r], out_i[r] = full_row_topk(logits[r].cpu().numpy().astype(np.float32), k)
    # FP64 in slices of rows: one FP64 copy of 2,048 x 200,058 logits needs 3 GiB of device memory.
    lse = [torch.logsumexp(logits[r:r + LSE_ROWS].double(), dim=-1).cpu().numpy() for r in range(0, logits.shape[0], LSE_ROWS)]
    return out_v, out_i, np.concatenate(lse).astype(np.float32)


def dump_sequence(torch, model, ids, chunk, k, device):
    """Teacher-forced forward of one sequence in calls of `chunk` tokens (0: one call). Returns the dump arrays."""
    t = len(ids)
    step = chunk if chunk > 0 else t
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    cache, vals, idx, lse, last = None, [], [], [], None
    with torch.no_grad():
        for start in range(0, t, step):
            out = model(input_ids=inp[:, start:start + step], cache=cache, use_cache=True)
            cache = out.cache
            logits = out.logits[0].float()
            v, i, s = chunk_topk(torch, logits, k)
            vals.append(v)
            idx.append(i)
            lse.append(s)
            last = logits[-1].cpu().numpy().astype(np.float32)
    return {
        "tokens": np.asarray(ids, dtype=np.int32),
        "topk_idx": np.concatenate(idx),
        "topk_logit": np.concatenate(vals),
        "lse": np.concatenate(lse),
        "last_logits": last,
    }


def hook_experts(model):
    """Count the calls of the expert modules and record their class, weight dtype and input dtype."""
    info = {"modules": 0, "classes": [], "weight_dtypes": [], "input_dtypes": [], "forward_calls": 0}

    def pre(module, args, kwargs):
        info["forward_calls"] += 1
        x = args[0] if args else kwargs.get("hidden_states")
        d = str(x.dtype)
        if d not in info["input_dtypes"]:
            info["input_dtypes"].append(d)

    for _, m in model.named_modules():
        if not type(m).__name__.endswith("Experts"):
            continue
        info["modules"] += 1
        if type(m).__name__ not in info["classes"]:
            info["classes"].append(type(m).__name__)
        for attr in ("gate_up_proj", "down_proj"):
            w = getattr(m, attr, None)
            if w is not None and str(w.dtype) not in info["weight_dtypes"]:
                info["weight_dtypes"].append(str(w.dtype))
        m.register_forward_pre_hook(pre, with_kwargs=True)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True, nargs="+")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--chunk", type=int, nargs="+", default=[2048], help="tokens per forward call (0: the whole sequence)")
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--mem-fraction", type=float, default=0.62)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--revision", default="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
    ap.add_argument("--info-json")
    ap.add_argument("--use-kernels", action="store_true", help="keep the default of transformers (kernels from the Hub)")
    args = ap.parse_args(argv)

    import torch
    import transformers

    device = "cuda:0"
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    t0 = time.time()
    model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, device_map=device, use_kernels=args.use_kernels)
    model.eval()
    experts = hook_experts(model)
    info = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "model_class": type(model).__name__,
        "use_kernels": bool(args.use_kernels),
        "load_s": round(time.time() - t0, 1),
        "experts": experts,
        "runs": [],
    }
    print(f"ref_hf_dump: loaded in {info['load_s']} s; experts {json.dumps(experts)}", flush=True)
    for chunk in args.chunk:
        for ids_path in args.ids:
            ids = [int(x) for x in json.load(open(ids_path))]
            t1 = time.time()
            d = dump_sequence(torch, model, ids, chunk, args.topk, device)
            meta = {
                "format": "mx-logit-dump-1",
                "producer": f"transformers {transformers.__version__}",
                "path": "Hugging Face transformers; expert weights rounded to BF16 with the outer scale at load; "
                        f"BF16 activations in the experts; {'kernels from the Hub' if args.use_kernels else 'PyTorch code only'}; "
                        f"{'one call' if chunk <= 0 else f'calls of {chunk} tokens with the cache'}",
                "logits": "soft-capped FP32",
                "vocab": int(d["last_logits"].shape[0]),
                "topk": int(d["topk_idx"].shape[1]),
                "chunk": int(chunk),
                "experts": {key: experts[key] for key in ("classes", "weight_dtypes", "input_dtypes")},
            }
            name = os.path.splitext(os.path.basename(ids_path))[0]
            out_path = f"{args.out_prefix}_c{chunk}_{name}.npz"
            np.savez(out_path, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **d)
            run = {"name": name, "chunk": int(chunk), "tokens": len(ids), "seconds": round(time.time() - t1, 2), "out": out_path}
            info["runs"].append(run)
            print(f"ref_hf_dump: tokens={run['tokens']} chunk={chunk} seconds={run['seconds']} out={out_path}", flush=True)
            torch.cuda.empty_cache()
    info["gpu_mem_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if args.info_json:
        with open(args.info_json, "w") as f:
            json.dump(info, f, indent=1)
    print(f"ref_hf_dump: done; expert calls {experts['forward_calls']}; peak device memory {info['gpu_mem_peak_gib']} GiB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
