#!/usr/bin/env python3
"""Measurement C, third path: the Hugging Face transformers implementation of the model.

Teacher-forced forward of the fixed sequences (c_make_seqs.py). For each sequence it writes
  <out>/<name>.npz         ids, top_val/top_idx (top 64 logits of every position, as transformers computes them),
                           last_logits (all logits of the last position), greedy_tokens (may be empty)
  <out>/<name>.hidden.npz  ids, hidden_bf16_bits (input of lm_head for every position), last_logits
and <out>/hf_run.json with versions, the proof of the expert path (class, dtypes, call count) and timings.

Usage: c_hf_ref.py SEQS_JSON OUT_DIR [GREEDY_SEQS [GREEDY_TOKENS [MEM_FRACTION]]]
"""
import json
import os
import sys
import time

import numpy as np
import torch

CHUNK = 2048


def main():
    seqs_path, out_dir = sys.argv[1:3]
    greedy_seqs = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    greedy_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    frac = float(sys.argv[5]) if len(sys.argv) > 5 else 0.62
    os.makedirs(out_dir, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(frac)
    import transformers
    from transformers import Inkling2LoopForConditionalGeneration

    with open(seqs_path) as f:
        seqs = json.load(f)["seqs"]
    t0 = time.time()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        "thinkingmachines/Inkling-2-Mini", revision="fcd43a42", dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    info = {"transformers": transformers.__version__, "torch": torch.__version__, "load_s": time.time() - t0,
            "model_class": type(model).__name__, "quantization_config": str(getattr(model.config, "quantization_config", None)),
            "experts": {"modules": 0, "classes": [], "weight_dtypes": [], "weight_shapes": [], "forward_calls": 0,
                        "input_dtypes": []}, "seqs": {}}
    ex = info["experts"]
    cap = {}

    def pre(module, args, kwargs):
        ex["forward_calls"] += 1
        x = args[0] if args else kwargs.get("hidden_states")
        d = str(x.dtype)
        if d not in ex["input_dtypes"]:
            ex["input_dtypes"].append(d)

    for name, m in model.named_modules():
        if type(m).__name__.endswith("Experts"):
            ex["modules"] += 1
            for attr in ("gate_up_proj", "down_proj"):
                w = getattr(m, attr, None)
                if w is not None and ex["modules"] == 1:
                    ex["weight_dtypes"].append(str(w.dtype))
                    ex["weight_shapes"].append(list(w.shape))
            if type(m).__name__ not in ex["classes"]:
                ex["classes"].append(type(m).__name__)
            m.register_forward_pre_hook(pre, with_kwargs=True)
    model.lm_head.register_forward_pre_hook(lambda m, a: cap.__setitem__("h", a[0].detach()))
    info["lm_head_weight_dtype"] = str(model.lm_head.weight.dtype)
    info["gpu_mem_after_load_gib"] = torch.cuda.memory_allocated() / 2**30
    print("loaded in %.1f s, %.1f GiB, experts %s" % (info["load_s"], info["gpu_mem_after_load_gib"], json.dumps(ex)),
          flush=True)
    with torch.no_grad():
        for si, s in enumerate(seqs):
            ids = torch.tensor(s["ids"], device="cuda:0", dtype=torch.long)[None]
            L = ids.shape[1]
            t1 = time.time()
            cache, hs, tv, ti, logits = None, [], [], [], None
            for i in range(0, L, CHUNK):
                out = model(input_ids=ids[:, i:i + CHUNK], cache=cache, use_cache=True)
                cache = out.cache
                h = cap["h"][0]
                info["lm_head_input_dtype"] = str(h.dtype)
                if h.dtype != torch.bfloat16:
                    info["hidden_cast_max_abs"] = max(info.get("hidden_cast_max_abs", 0.0),
                                                      float((h.float() - h.to(torch.bfloat16).float()).abs().max()))
                    h = h.to(torch.bfloat16)
                hs.append(h.contiguous().view(torch.int16).cpu().numpy())
                logits = out.logits[0].float()
                top = logits.topk(64, -1)
                tv.append(top.values.cpu().numpy())
                ti.append(top.indices.to(torch.int32).cpu().numpy())
            last = logits[-1].cpu().numpy().astype(np.float32)
            fwd_s = time.time() - t1
            greedy = []
            if si < greedy_seqs:
                nxt = logits[-1].argmax().view(1, 1)
                for _ in range(greedy_tokens):
                    greedy.append(int(nxt))
                    out = model(input_ids=nxt, cache=cache, use_cache=True)
                    cache = out.cache
                    nxt = out.logits[0, -1].argmax().view(1, 1)
            np.savez(os.path.join(out_dir, s["name"] + ".npz"), ids=np.asarray(s["ids"], dtype=np.int32),
                     top_val=np.concatenate(tv).astype(np.float32), top_idx=np.concatenate(ti),
                     last_logits=last, greedy_tokens=np.asarray(greedy, dtype=np.int32))
            np.savez(os.path.join(out_dir, s["name"] + ".hidden.npz"), ids=np.asarray(s["ids"], dtype=np.int32),
                     hidden_bf16_bits=np.concatenate(hs), last_logits=last)
            info["seqs"][s["name"]] = {"n": L, "forward_s": fwd_s, "greedy_tokens": len(greedy),
                                       "total_s": time.time() - t1}
            info["gpu_mem_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
            print(s["name"], L, "forward %.1f s, total %.1f s" % (fwd_s, time.time() - t1), flush=True)
            del cache, out
            torch.cuda.empty_cache()
            with open(os.path.join(out_dir, "hf_run.json"), "w") as f:
                json.dump(info, f, indent=1)
    print("HF_DONE", flush=True)


if __name__ == "__main__":
    main()
