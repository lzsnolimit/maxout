#!/usr/bin/env python3
"""Measurement C client: send the fixed token sequences to a vLLM server that runs the hidden-state hook.

Passes (each with its own cache_salt, so that no pass reads the prefix cache of another pass):
  single  each sequence alone, one after the other; greedy continuation of --max-tokens tokens
  repeat  the same again (run-to-run check of the same path and shape), 1 token
  batch   groups of --group sequences in parallel (noise baseline: same path, other rows in the same forward)
  split   each sequence alone in two requests: a prefix of about half the length, then the full sequence
          (noise baseline: the second half is computed after a prefix-cache hit, in another chunk split); 1 token
Output: OUT_JSON with the time window of each pass and the returned token ids of each request.

Usage: c_client.py SEQS_JSON OUT_JSON [--url http://127.0.0.1:8000] [--passes single,repeat,batch,split]
"""
import argparse
import http.client
import json
import threading
import time
import urllib.parse


def post(url, body, timeout=1800):
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    try:
        conn.request("POST", "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        if r.status != 200:
            return {"error": "HTTP %d: %s" % (r.status, data[:300].decode("utf-8", "replace"))}
        return json.loads(data)
    finally:
        conn.close()


def request(url, model, ids, max_tokens, salt):
    body = {"model": model, "prompt": ids, "max_tokens": max_tokens, "temperature": 0.0, "seed": 1234,
            "ignore_eos": True, "logprobs": 1, "return_tokens_as_token_ids": True, "cache_salt": salt,
            "add_special_tokens": False, "skip_special_tokens": False}
    t0 = time.time()
    r = post(url, body)
    out = {"t0": t0, "t1": time.time(), "error": r.get("error")}
    if not out["error"]:
        ch = r["choices"][0]
        toks = (ch.get("logprobs") or {}).get("tokens") or []
        out["tokens"] = [int(t.split(":", 1)[1]) if isinstance(t, str) and t.startswith("token_id:") else t
                         for t in toks]
        out["token_logprobs"] = (ch.get("logprobs") or {}).get("token_logprobs")
        out["usage"] = r.get("usage")
        out["finish_reason"] = ch.get("finish_reason")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seqs")
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--passes", default="single,repeat,batch,split")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--tag", default="x")
    args = ap.parse_args()
    with open(args.seqs) as f:
        seqs = json.load(f)["seqs"]
    u = urllib.parse.urlparse(args.url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
    conn.request("GET", "/v1/models")
    model = json.loads(conn.getresponse().read())["data"][0]["id"]
    conn.close()
    res = {"url": args.url, "model": model, "max_tokens": args.max_tokens, "passes": {}}
    run = "%s-%d" % (args.tag, int(time.time()))
    for p in args.passes.split(","):
        salt = "s4c-%s-%s" % (run, p)
        pr = {"salt": salt, "t0": time.time(), "requests": {}}
        if p in ("single", "repeat"):
            for s in seqs:
                pr["requests"][s["name"]] = request(args.url, model, s["ids"],
                                                    args.max_tokens if p == "single" else 1, salt)
        elif p == "batch":
            for g in range(0, len(seqs), args.group):
                grp = seqs[g:g + args.group]
                th = []
                for s in grp:
                    def work(s=s):
                        pr["requests"][s["name"]] = request(args.url, model, s["ids"], args.max_tokens, salt)
                    th.append(threading.Thread(target=work))
                for t in th:
                    t.start()
                for t in th:
                    t.join()
        elif p == "split":
            for s in seqs:
                k = (len(s["ids"]) // 2 // 64) * 64 + 40
                pre = request(args.url, model, s["ids"][:k], 1, salt)
                full = request(args.url, model, s["ids"], 1, salt)
                full["prefix_len"] = k
                full["prefix_request"] = pre
                pr["requests"][s["name"]] = full
        pr["t1"] = time.time()
        errs = [n for n, r in pr["requests"].items() if r.get("error")]
        print("pass %s: %d requests, %d errors, %.1f s %s" % (p, len(pr["requests"]), len(errs),
                                                               pr["t1"] - pr["t0"], errs[:3]), flush=True)
        if errs:
            print(pr["requests"][errs[0]]["error"], flush=True)
        res["passes"][p] = pr
        time.sleep(4)
        with open(args.out, "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
