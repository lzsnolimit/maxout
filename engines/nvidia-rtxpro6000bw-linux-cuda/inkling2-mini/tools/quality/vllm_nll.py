#!/usr/bin/env python3
"""Teacher-forced log-probability of the actual next token, from the installed vLLM, for one expert path.

One engine start, two passes over the same token sequences:
  pass A: one sequence per generate call (batch 1), in the given order;
  pass B: all sequences in one generate call, in reverse order (mixed batches; the noise pass).
The output file has, per pass, the log-probability of the actual token at each predicted position and the
rank-1 token (argmax) with its log-probability. Positions 1..t-1 of each sequence (position p = prediction of
token p from tokens 0..p-1).

Usage: vllm_nll.py --ids A.json [B.json ...] --out OUT.npz --path native|bf16 [--chunk-tokens 128]
                   [--gpu-mem 0.30] [--max-num-seqs 8] [--max-model-len 16800]
The BF16 path is forced as in res-s12 item 5: the capability check of the expert module returns False for
family 120, so Inkling2Experts.sm120 = False (BF16 activations, Humming expert kernels). The proof of the
path (sm120 flag of each expert class and the count of expert forward calls) is in the meta data.
"""
import argparse
import importlib
import json
import os
import time

MOE_MODULE = "vllm.models.inkling2.nvidia.moe"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--path", required=True, choices=["native", "bf16"])
    ap.add_argument("--chunk-tokens", type=int, default=128)
    ap.add_argument("--gpu-mem", type=float, default=0.30)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-model-len", type=int, default=16800)
    return ap.parse_args(argv)


class NoSm120:
    """Platform proxy: reports no device capability family 120 (forces the BF16 expert path)."""

    def __init__(self, real):
        self._real = real

    def is_device_capability_family(self, capability, *a, **k):
        if capability == 120:
            return False
        return self._real.is_device_capability_family(capability, *a, **k)

    def __getattr__(self, name):
        return getattr(self._real, name)


def install_proof(moe, proof):
    """Count the forward calls of the expert classes and record their sm120 flag."""
    for name in dir(moe):
        cls = getattr(moe, name)
        if isinstance(cls, type) and hasattr(cls, "forward") and name.endswith(("MoE", "Experts")):
            cls.forward = _wrap(cls.forward, name, proof)


def _wrap(orig, cname, proof):
    def forward(self, *a, **k):
        proof["moe_forward"] += 1
        flag = [cname, getattr(self, "sm120", None)]
        if flag not in proof["sm120_flags"]:
            proof["sm120_flags"].append(flag)
        return orig(self, *a, **k)

    return forward


def _lp(x):
    return float(getattr(x, "logprob", x))


def rows_of(prompt_logprobs, ids):
    """(target log-prob, top-1 token, top-1 log-prob) lists for positions 1..len(ids)-1."""
    tgt, top, toplp = [], [], []
    for p in range(1, len(ids)):
        entry = prompt_logprobs[p]
        tgt.append(_lp(entry[ids[p]]))
        best = min(entry.items(), key=lambda kv: (-_lp(kv[1]), int(kv[0])))
        top.append(int(best[0]))
        toplp.append(_lp(best[1]))
    return tgt, top, toplp


def run_pass(llm, sp, seqs, batched):
    """Return the prompt_logprobs of each sequence, in the order of seqs."""
    if not batched:
        return [llm.generate([{"prompt_token_ids": ids}], sp)[0].prompt_logprobs for ids in seqs]
    order = list(range(len(seqs)))[::-1]
    outs = llm.generate([{"prompt_token_ids": seqs[i]} for i in order], sp)
    res = [None] * len(seqs)
    for i, out in zip(order, outs):
        res[i] = out.prompt_logprobs
    return res


def main(argv=None):
    args = parse_args(argv)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    moe = importlib.import_module(MOE_MODULE)
    desc = "native FP4 and FP8 expert kernels with quantised activations (vLLM default on sm_120)"
    if args.path == "bf16":
        moe.current_platform = NoSm120(moe.current_platform)
        desc = "BF16 activations in the experts (Humming expert kernels; capability check of the expert module patched)"
    proof = {"moe_forward": 0, "sm120_flags": []}
    install_proof(moe, proof)
    import numpy as np
    import vllm
    from vllm import LLM, SamplingParams

    names = [os.path.splitext(os.path.basename(p))[0] for p in args.ids]
    seqs = []
    for p in args.ids:
        with open(p) as f:
            seqs.append([int(x) for x in json.load(f)])
    llm = LLM(model="thinkingmachines/Inkling-2-Mini", revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem, max_logprobs=1,
              enable_prefix_caching=False, limit_mm_per_prompt={"image": 0, "video": 0},
              enable_chunked_prefill=True, max_num_batched_tokens=args.chunk_tokens, max_num_seqs=args.max_num_seqs)
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1, detokenize=False)
    data = {"tokens": np.asarray([t for s in seqs for t in s], dtype=np.int32),
            "lengths": np.asarray([len(s) for s in seqs], dtype=np.int64)}
    passes = {}
    for tag, batched in (("A", False), ("B", True)):
        t0 = time.time()
        plps = run_pass(llm, sp, seqs, batched)
        cols = [[], [], []]
        for ids, plp in zip(seqs, plps):
            for c, v in zip(cols, rows_of(plp, ids)):
                c.extend(v)
        data["tgt_" + tag] = np.asarray(cols[0], dtype=np.float32)
        data["top_" + tag] = np.asarray(cols[1], dtype=np.int32)
        data["toplp_" + tag] = np.asarray(cols[2], dtype=np.float32)
        passes[tag] = {"batched": batched, "seconds": round(time.time() - t0, 2), "forward_after": proof["moe_forward"]}
        print("vllm_nll: pass %s done in %.1f s, positions %d" % (tag, passes[tag]["seconds"], len(cols[0])), flush=True)
    meta = {"format": "mx-nll-dump-1", "producer": "vllm " + vllm.__version__, "path": args.path, "desc": desc,
            "chunk_tokens": args.chunk_tokens, "max_num_seqs": args.max_num_seqs, "gpu_mem": args.gpu_mem,
            "names": names, "passes": passes, "proof": proof}
    data["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez(args.out, **data)
    print("vllm_nll: out=%s proof=%s" % (args.out, json.dumps(proof)), flush=True)
    print("VLLM_NLL_DONE", flush=True)
    return meta


if __name__ == "__main__":  # pragma: no cover
    main()
