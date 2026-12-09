#!/usr/bin/env python3
"""Measurement C: logit distance between evaluation paths of the same model on fixed token sequences.

A "run" is PATH:PASS, for example native:single. Each vLLM path has a hook directory (hidden states of every
model forward, hook/s4_hook.py mode "hidden") and the JSON of c_client.py. The HF path has one npz per sequence
(c_hf_ref.py). The final hidden state of every position is turned into logits with one function for all paths:
logits = softcap * tanh((h @ W_unembed^T) / softcap) over the first `unpadded_vocab_size` entries, FP32, with the
BF16 unembedding of the checkpoint. The function is checked against the logits that each engine computed itself.

Usage:
  c_compare.py --seqs seqs.json --weights model.safetensors --config config.json \
      --vllm native=DIR_WITH_hook_AND_client.json --vllm bf16act=DIR --hf hf=DIR \
      --pair native:single,bf16act:single --pair native:single,native:batch ... \
      --ref-out /content/mx/ref --out result.json
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def split_segments(pos):
    cut = np.nonzero(np.diff(pos) != 1)[0] + 1
    return np.split(np.arange(len(pos)), cut)


class VllmPath:
    def __init__(self, name, d, seqs):
        self.name, self.dir = name, d
        with open(os.path.join(d, "client.json")) as f:
            self.client = json.load(f)
        self.seqs = seqs
        recs = []
        for f in sorted(glob.glob(os.path.join(d, "hook", "h_*.npz"))):
            z = np.load(f)
            recs.append({"t0": float(z["t0"]), "ids": z["ids"], "pos": z["pos"], "file": f})
        for f in sorted(glob.glob(os.path.join(d, "hook", "exp_*.pkl"))):
            with open(f, "rb") as fh:
                for r in pickle.load(fh):
                    if "hidden_bf16_bits" in r:
                        recs.append({"t0": r["t0"], "ids": r["hid_ids"], "pos": r["hid_pos"],
                                     "hidden": r["hidden_bf16_bits"]})
        recs.sort(key=lambda r: r["t0"])
        self.recs = recs
        self.cache = {}
        with open(os.path.join(d, "hook_counters.json")) as f:
            self.counters = json.load(f)

    def passes(self):
        return list(self.client["passes"].keys())

    def hidden(self, pas, seq):
        """BF16 bits [L, H] of the final hidden state, coverage count, engine logits of the last row (or None)."""
        key = (pas, seq["name"])
        if key in self.cache:
            return self.cache[key]
        pr = self.client["passes"][pas]
        req = pr["requests"][seq["name"]]
        win = [(req["t0"], req["t1"])]
        if "prefix_request" in req:
            win.insert(0, (req["prefix_request"]["t0"], req["prefix_request"]["t1"]))
        ids = np.asarray(seq["ids"], dtype=np.int64)
        L = len(ids)
        H = np.zeros((L, 2304), dtype=np.int16)
        filled = np.zeros(L, dtype=np.int32)
        last_logits = None
        for a, b in win:
            for r in self.recs:
                if not (a - 0.05 <= r["t0"] <= b + 0.05):
                    continue
                for seg in split_segments(r["pos"]):
                    p0, p1 = int(r["pos"][seg[0]]), int(r["pos"][seg[-1]])
                    if p1 >= L:
                        continue
                    if len(r["ids"]) and not np.array_equal(r["ids"][seg].astype(np.int64), ids[p0:p1 + 1]):
                        continue
                    if "hidden" in r:
                        h = r["hidden"]
                    else:
                        z = np.load(r["file"])
                        h = z["hidden_bf16_bits"]
                        if seg[-1] == len(r["pos"]) - 1 and p1 == L - 1:
                            last_logits = z["last_logits"]
                    H[p0:p1 + 1] = h[seg]
                    filled[p0:p1 + 1] += 1
        out = (H, int((filled > 0).sum()), last_logits, int((filled > 1).sum()))
        self.cache = {key: out}
        return out

    def tokens(self, pas, seq):
        return self.client["passes"][pas]["requests"][seq["name"]].get("tokens")


class HfPath:
    def __init__(self, name, d):
        self.name, self.dir = name, d
        self.counters = {}
        p = os.path.join(d, "hf_run.json")
        if os.path.exists(p):
            with open(p) as f:
                self.counters = json.load(f)

    def passes(self):
        return ["single"]

    def hidden(self, pas, seq):
        z = np.load(os.path.join(self.dir, seq["name"] + ".hidden.npz"))
        assert np.array_equal(z["ids"], np.asarray(seq["ids"]))
        return z["hidden_bf16_bits"], len(seq["ids"]), z["last_logits"], 0

    def tokens(self, pas, seq):
        p = os.path.join(self.dir, seq["name"] + ".npz")
        z = np.load(p)
        return [int(x) for x in z["greedy_tokens"]] if "greedy_tokens" in z.files else None


class Unembed:
    def __init__(self, weights, config):
        from safetensors import safe_open

        with open(config) as f:
            tc = json.load(f)["text_config"]
        self.cap = float(tc["final_logit_softcapping"])
        self.vocab = int(tc["unpadded_vocab_size"])
        with safe_open(weights, framework="pt") as f:
            w = f.get_tensor("model.llm.unembed.weight")
        assert w.dtype == torch.bfloat16
        self.w = w[: self.vocab].to(DEV).float().t().contiguous()        # H x V, FP32 (exact copy of BF16)

    def logits(self, bits):
        h = torch.from_numpy(np.ascontiguousarray(bits)).to(DEV).view(torch.bfloat16).float()
        return torch.tanh((h @ self.w) / self.cap) * self.cap


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def compare(un, A, B, chunk=256):
    L = A.shape[0]
    out = {k: [] for k in ("maxabs", "kl_ab", "kl_ba", "top1", "top5_set", "top5_overlap", "top1_a_in_top5_b")}
    for i in range(0, L, chunk):
        la, lb = un.logits(A[i:i + chunk]), un.logits(B[i:i + chunk])
        out["maxabs"].append((la - lb).abs().amax(1).cpu().numpy())
        pa, pb = torch.log_softmax(la.double(), 1), torch.log_softmax(lb.double(), 1)
        out["kl_ab"].append((pa.exp() * (pa - pb)).sum(1).cpu().numpy())
        out["kl_ba"].append((pb.exp() * (pb - pa)).sum(1).cpu().numpy())
        ta, tb = la.topk(5, 1).indices, lb.topk(5, 1).indices
        out["top1"].append((ta[:, 0] == tb[:, 0]).cpu().numpy())
        ov = (ta[:, :, None] == tb[:, None, :]).any(2).sum(1)
        out["top5_overlap"].append((ov.float() / 5).cpu().numpy())
        out["top5_set"].append((ov == 5).cpu().numpy())
        out["top1_a_in_top5_b"].append((ta[:, :1] == tb).any(1).cpu().numpy())
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["hidden_bit_identical"] = (A == B).all(1)
    return out


def token_diff(a, b):
    if not a or not b:
        return None
    n = min(len(a), len(b))
    diff = [i for i in range(n) if a[i] != b[i]]
    return {"n": n, "changed": len(diff), "first_changed": diff[0] if diff else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--vllm", action="append", default=[])
    ap.add_argument("--hf", action="append", default=[])
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--ref-out", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.seqs) as f:
        seqs = json.load(f)["seqs"]
    un = Unembed(args.weights, args.config)
    paths = {}
    for s in args.vllm:
        n, d = s.split("=", 1)
        paths[n] = VllmPath(n, d, seqs)
    for s in args.hf:
        n, d = s.split("=", 1)
        paths[n] = HfPath(n, d)
    res = {"device": DEV, "softcap": un.cap, "vocab": un.vocab, "paths": {}, "pairs": []}

    # 1. coverage, check of the logits function, reference files
    for n, p in paths.items():
        info = {"dir": p.dir, "counters": p.counters, "passes": {}}
        for pas in p.passes():
            cov, chk, multi = [], [], 0
            for s in seqs:
                H, filled, last, twice = p.hidden(pas, s)
                cov.append(filled == len(s["ids"]))
                multi += twice
                if last is not None:
                    mine = un.logits(H[-1:])[0].cpu().numpy()
                    k = min(len(mine), len(last))
                    chk.append(float(np.abs(mine[:k] - last[:k]).max()))
                if args.ref_out and pas == "single" and filled == len(s["ids"]):
                    d = os.path.join(args.ref_out, n)
                    os.makedirs(d, exist_ok=True)
                    tv, ti = [], []
                    for i in range(0, len(s["ids"]), 256):
                        t = un.logits(H[i:i + 256]).topk(64, 1)
                        tv.append(t.values.cpu().numpy())
                        ti.append(t.indices.to(torch.int32).cpu().numpy())
                    toks = p.tokens(pas, s)
                    np.savez(os.path.join(d, s["name"] + ".npz"), ids=np.asarray(s["ids"], dtype=np.int32),
                             top_val=np.concatenate(tv).astype(np.float32), top_idx=np.concatenate(ti),
                             last_logits=un.logits(H[-1:])[0].cpu().numpy().astype(np.float32),
                             greedy_tokens=np.asarray(toks if toks else [], dtype=np.int32))
                    if not isinstance(p, HfPath):
                        np.savez(os.path.join(d, s["name"] + ".hidden.npz"),
                                 ids=np.asarray(s["ids"], dtype=np.int32), hidden_bf16_bits=H,
                                 last_logits=un.logits(H[-1:])[0].cpu().numpy().astype(np.float32))
            info["passes"][pas] = {"sequences_complete": int(sum(cov)), "sequences": len(seqs),
                                   "positions_seen_twice": multi,
                                   "logits_function_check_max_abs_diff_vs_engine": stats(chk)}
        res["paths"][n] = info
        print(n, json.dumps(info["passes"]), flush=True)

    # 2. pairs
    for pr in args.pair:
        a, b = pr.split(",")
        (na, pa), (nb, pb) = a.split(":"), b.split(":")
        groups = {"short_512_2048": [s for s in seqs if len(s["ids"]) <= 2048],
                  "long_16384": [s for s in seqs if len(s["ids"]) > 2048]}
        entry = {"a": a, "b": b, "groups": {}, "per_sequence": []}
        for gname, gs in groups.items():
            acc, tok = {}, []
            for s in gs:
                HA, fa, _, _ = paths[na].hidden(pa, s)
                HB, fb, _, _ = paths[nb].hidden(pb, s)
                if fa != len(s["ids"]) or fb != len(s["ids"]):
                    entry["per_sequence"].append({"name": s["name"], "skipped": "incomplete", "a": fa, "b": fb})
                    continue
                m = compare(un, HA, HB)
                for k, v in m.items():
                    acc.setdefault(k, []).append(v)
                td = token_diff(paths[na].tokens(pa, s), paths[nb].tokens(pb, s))
                if td:
                    tok.append(td)
                entry["per_sequence"].append({
                    "name": s["name"], "n": len(s["ids"]), "maxabs_max": float(m["maxabs"].max()),
                    "maxabs_mean": float(m["maxabs"].mean()), "kl_mean": float(m["kl_ab"].mean()),
                    "kl_max": float(m["kl_ab"].max()), "top1_agree": float(m["top1"].mean()),
                    "hidden_bit_identical": float(m["hidden_bit_identical"].mean()), "greedy": td})
            if not acc:
                continue
            cat = {k: np.concatenate(v) for k, v in acc.items()}
            entry["groups"][gname] = {
                "sequences": len(acc["maxabs"]), "positions": int(cat["maxabs"].size),
                "max_abs_logit_diff": stats(cat["maxabs"]),
                "kl_a_b_nats": stats(cat["kl_ab"]), "kl_b_a_nats": stats(cat["kl_ba"]),
                "top1_agreement": float(cat["top1"].mean()),
                "top1_disagree_positions": int((~cat["top1"]).sum()),
                "top5_same_set": float(cat["top5_set"].mean()),
                "top5_mean_overlap": float(cat["top5_overlap"].mean()),
                "top1_of_a_in_top5_of_b": float(cat["top1_a_in_top5_b"].mean()),
                "positions_hidden_bit_identical": float(cat["hidden_bit_identical"].mean()),
                "greedy_256": {"sequences": len(tok),
                               "sequences_with_change": sum(1 for t in tok if t["changed"]),
                               "changed_tokens_total": sum(t["changed"] for t in tok),
                               "tokens_total": sum(t["n"] for t in tok),
                               "first_changed_index": [t["first_changed"] for t in tok]} if tok else None}
        res["pairs"].append(entry)
        print(a, "vs", b, json.dumps({g: {k: v for k, v in e.items() if k != "greedy_256"}
                                      for g, e in entry["groups"].items()})[:1500], flush=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
