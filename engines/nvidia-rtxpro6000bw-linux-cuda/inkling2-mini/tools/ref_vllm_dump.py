#!/usr/bin/env python3
"""Reference logit dump from the installed vLLM engine (format: docs/REF_FORMAT.md).

Usage:
  ref_vllm_dump.py --ids IDS.json [IDS2.json ...] --out-prefix PREFIX [--topk 64] [--bf16-experts]
                   [--chunk-tokens N] [--gpu-mem 0.28] [--max-model-len 8192] [--max-num-seqs N] [--together]

Conditions that worked on the card (vLLM 0.35.0rc1.dev599, memory fraction 0.28, prompts up to 16,384 tokens):
  --max-num-seqs 2 --max-model-len 16400 --chunk-tokens 64, 128, 256 or 512
Without --max-num-seqs 2 the engine start failed in its warm-up at this memory fraction (illegal memory access in
the decode warm-up step). With --bf16-experts and no --chunk-tokens the run failed too.

One engine start serves all token id files, one request at a time. The dump of IDS.json is PREFIX_IDS.npz.

The prompt is given as token ids. vLLM returns the top-k log-probabilities of each prompt position
(prompt_logprobs) and of the first generated token. Row p of the dump is the prediction of the token after
tokens[0..p]. The values are log-probabilities (topk_logit) and lse is 0.

Paths of the engine:
  default         the path that vLLM selects on this card: native FP4 and FP8 expert kernels, which quantise the
                  activations of the experts (NVFP4 in layers 0-19, MXFP8 in layers 20-23).
  --bf16-experts  the path that vLLM uses on cards without these instructions: BF16 activations with the same
                  weights (Humming expert kernels). It is selected here with a patch of the platform check that
                  the expert module reads. The engine then runs in this process.
  --chunk-tokens  limit of tokens per engine step (chunked prefill). A second valid evaluation of the same
                  path with another split of the prompt.

This file is a measurement tool. It is not part of the engine and has no unit test (it needs the card and vLLM).
"""
import argparse
import json
import os
import sys


def top_items(entry, k):
    """Sorted (token id, log-probability) pairs of one vLLM logprob entry: descending value, then ascending id."""
    items = []
    for tok, lp in entry.items():
        items.append((int(tok), float(getattr(lp, "logprob", lp))))
    items.sort(key=lambda x: (-x[1], x[0]))
    return items[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True, nargs="+")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--bf16-experts", action="store_true")
    ap.add_argument("--chunk-tokens", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.28)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=0, help="limit of parallel requests of the engine (0: engine default)")
    ap.add_argument("--together", action="store_true", help="send all token id files in one batch (another split of the steps)")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--revision", default="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
    args = ap.parse_args()

    path = "native FP4 and FP8 expert kernels with quantised activations (vLLM default on sm_120)"
    if args.bf16_experts:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        import vllm.models.inkling2.nvidia.moe as moe

        class NoSm120:
            """Platform object for the expert module only: capability family 120 reads as absent."""

            def __init__(self, real):
                self._real = real

            def is_device_capability_family(self, capability, *a, **k):
                if capability == 120:
                    return False
                return self._real.is_device_capability_family(capability, *a, **k)

            def __getattr__(self, name):
                return getattr(self._real, name)

        moe.current_platform = NoSm120(moe.current_platform)
        path = "BF16 activations in the experts (vLLM Humming expert kernels; platform check of the expert module patched)"

    import numpy as np
    import vllm
    from vllm import LLM, SamplingParams

    kw = dict(
        model=args.model,
        revision=args.revision,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        max_logprobs=args.topk,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0},
    )
    if args.chunk_tokens:
        kw.update(enable_chunked_prefill=True, max_num_batched_tokens=args.chunk_tokens)
        path += f"; chunked prefill, {args.chunk_tokens} tokens per step"
    if args.max_num_seqs:
        kw.update(max_num_seqs=args.max_num_seqs)
    llm = LLM(**kw)
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=args.topk, prompt_logprobs=args.topk, detokenize=False)
    all_ids = [[int(x) for x in json.load(open(p))] for p in args.ids]
    batch_out = llm.generate([{"prompt_token_ids": ids} for ids in all_ids], sp) if args.together else None
    if args.together:
        path += "; all requests of this run in one batch"
    for n, ids_path in enumerate(args.ids):
        ids = all_ids[n]
        out = batch_out[n] if batch_out is not None else llm.generate([{"prompt_token_ids": ids}], sp)[0]
        rows = [out.prompt_logprobs[i] for i in range(1, len(ids))] + [out.outputs[0].logprobs[0]]
        k = min([args.topk] + [len(r) for r in rows])
        t = len(ids)
        idx = np.zeros((t, k), dtype=np.int32)
        val = np.zeros((t, k), dtype=np.float32)
        for p, entry in enumerate(rows):
            for j, (tok, lp) in enumerate(top_items(entry, k)):
                idx[p, j] = tok
                val[p, j] = lp
        meta = {
            "format": "mx-logit-dump-1",
            "producer": f"vllm {vllm.__version__}",
            "path": path,
            "vocab": 200058,
            "topk": int(k),
            "logits": "log-probability",
            "generated_token": int(out.outputs[0].token_ids[0]),
        }
        name = os.path.splitext(os.path.basename(ids_path))[0]
        out_path = f"{args.out_prefix}_{name}.npz"
        np.savez(
            out_path,
            tokens=np.asarray(ids, dtype=np.int32),
            topk_idx=idx,
            topk_logit=val,
            lse=np.zeros(t, dtype=np.float32),
            meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8),
        )
        print(f"ref_vllm_dump: tokens={t} topk={k} out={out_path} path={path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
