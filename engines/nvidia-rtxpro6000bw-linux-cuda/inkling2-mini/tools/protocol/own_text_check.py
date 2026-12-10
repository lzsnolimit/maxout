#!/usr/bin/env python3
"""Text check of this engine behind its HTTP server at a long context (docs/PROTOCOL.md, cell Q, own gate).

Run mode: one request of a bench_http workload (temperature 0, fixed seed, ignore_eos) alone, then the same
request together with N other requests of the workload. The full text (content and reasoning) and the token
counts go to a JSON file; "same" is true when the two texts are equal and not empty.

  python3 own_text_check.py run --url http://127.0.0.1:PORT --out fast.json [--workload agent16k] [--others 3]
      [--max-tokens 64] [--data-dir baselines/data] [--tag T]

Compare mode: the "alone" text of two result files (for example the default server and a server started with
MX_REF=1, the reference kernels) must be equal. Exit code 0: equal and both files have same = true (a file made
with --others 0 has no "together" text and counts as same).

  python3 own_text_check.py compare fast.json ref.json

Standard library only. The prompts come from baselines/bench_http.py (build_prompt, with_header).
"""
import argparse
import json
import os
import sys
import threading
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "baselines"))
import bench_http  # noqa: E402


def ask(url, model, messages, max_tokens, timeout):
    body = {"model": model, "messages": messages, "stream": False, "max_tokens": max_tokens, "temperature": 0.0,
            "seed": 1234, "ignore_eos": True}
    try:
        req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8"))
        m = d["choices"][0]["message"]
        return {"text": (m.get("reasoning_content") or "") + "|" + (m.get("content") or ""), "usage": d.get("usage"),
                "error": None}
    except Exception as e:  # the check reports every failure as a result
        return {"text": "", "usage": None, "error": "%s: %s" % (type(e).__name__, e)}


def run(args):
    data = bench_http.Data(args.data_dir)
    msgs = [bench_http.with_header(bench_http.build_prompt(data, args.workload, n, args.chars_per_token),
                                   "[text check %s s%d]" % (args.tag, n)) for n in range(args.others + 1)]
    model = bench_http.detect_model(args.url, "")
    alone = ask(args.url, model, msgs[0], args.max_tokens, args.timeout)
    res = {"tool": "own_text_check 1", "url": args.url, "workload": args.workload, "others": args.others,
           "max_tokens": args.max_tokens, "tag": args.tag, "alone": alone, "together": None, "other_errors": []}
    if args.others > 0:
        out = [None] * len(msgs)

        def worker(i):
            out[i] = ask(args.url, model, msgs[i], args.max_tokens, args.timeout)

        th = [threading.Thread(target=worker, args=(i,)) for i in range(len(msgs))]
        for t in th:
            t.start()
        for t in th:
            t.join()
        res["together"] = out[0]
        res["other_errors"] = [o["error"] for o in out[1:] if o["error"]]
        res["same"] = bool(alone["text"]) and alone["text"] == out[0]["text"] and not res["other_errors"]
    else:
        res["same"] = bool(alone["text"]) and alone["error"] is None
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("text check %s: same alone and with %d others: %s | usage %s | errors %s | text %r" % (
        args.workload, args.others, res["same"], alone["usage"], [alone["error"]] + res["other_errors"],
        alone["text"][:80]))
    return 0 if res["same"] else 1


def compare(args):
    a, b = (json.load(open(p, encoding="utf-8")) for p in (args.a, args.b))
    equal = bool(a["alone"]["text"]) and a["alone"]["text"] == b["alone"]["text"]
    ok = equal and bool(a.get("same")) and bool(b.get("same"))
    n = min(len(a["alone"]["text"]), len(b["alone"]["text"]))
    first = next((i for i in range(n) if a["alone"]["text"][i] != b["alone"]["text"][i]), n)
    print("text compare: equal %s (lengths %d and %d, first difference at character %d), same flags %s and %s: %s" % (
        equal, len(a["alone"]["text"]), len(b["alone"]["text"]), first, a.get("same"), b.get("same"),
        "PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workload", default="agent16k")
    r.add_argument("--others", type=int, default=3)
    r.add_argument("--max-tokens", type=int, default=64)
    r.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.dirname(HERE)), "baselines", "data"))
    r.add_argument("--chars-per-token", type=float, default=3.6)
    r.add_argument("--timeout", type=float, default=1800.0)
    r.add_argument("--tag", default="t")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args(argv)
    return run(args) if args.mode == "run" else compare(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
