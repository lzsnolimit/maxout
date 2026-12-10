#!/usr/bin/env python3
"""Fill test of protocol cell K (docs/PROTOCOL.md): the total context that an OpenAI-compatible server holds on
the card at the same time. Standard library only.

Method:
  - STREAMS (16) concurrent streaming requests, each with a unique prompt of about SIZE tokens (a unique header
    first, so that no prefix cache is shared), max_tokens GEN with ignore_eos.
  - Step k uses SIZE_k = START x GROWTH^k. A step passes when every request succeeds, no request waits longer
    than the stated limit for its first token (--wait-limit), and all requests are held at the same time: the
    last first token comes before the first end (max t_first < min t_end), so the KV of all streams was resident
    together.
  - The first step that fails ends the growth. Then --refine bisection steps between the last pass and the first
    failure.
  - Result: the largest total of prompt tokens (from usage when the server reports it, else estimated from the
    prompt length) of a passing step, and the reason of the first failure ("error", "wait", "no_overlap",
    "max_total", "budget").

  python3 kv_fill_test.py --url http://127.0.0.1:8000 --out kv_fill.json [--streams 16] [--start-tokens 8192]
      [--growth 1.5] [--gen-tokens 64] [--wait-limit 300] [--refine 3] [--max-total 20000000] [--budget-s 5400]

A "no_overlap" failure can also mean slow serial prefill rather than a full pool: the JSON keeps per-request times
(t_send, t_first, t_end) so that the reader can tell; raise --gen-tokens to make the overlap window longer.
"""

import argparse
import http.client
import json
import math
import sys
import threading
import time
import urllib.parse

TOOL_VERSION = "kv_fill_test 1"
WORDS = ("table river module window signal market garden copper engine planet carbon vector letter shadow "
         "harbor rocket candle silver forest bridge castle pencil marble ladder violet orange thunder meadow "
         "button falcon tunnel lemon").split()


def make_prompt(tag, stream, size_tokens, chars_per_token):
    """A unique text of about size_tokens tokens: header first, then pseudo-random words (deterministic)."""
    head = "[kv fill %s stream %d size %d] Read the list and reply with the count of words.\n" % (tag, stream, size_tokens)
    want = int(size_tokens * chars_per_token)
    parts, n, x = [head], len(head), (stream * 7919 + size_tokens * 104729 + 12345) & 0x7FFFFFFF
    while n < want:
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        w = WORDS[(x >> 8) % len(WORDS)]
        parts.append(w)
        parts.append(" ")
        n += len(w) + 1
    return "".join(parts)


def stream_request(url, model, prompt, gen_tokens, timeout, extra, t0):
    """One streaming request. Times in seconds since t0 (time.monotonic)."""
    u = urllib.parse.urlparse(url)
    row = {"error": None, "t_first": None, "prompt_tokens": None, "completion_tokens": None,
           "prompt_chars": len(prompt)}
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
            "max_tokens": gen_tokens, "temperature": 0, "ignore_eos": True,
            "stream_options": {"include_usage": True}}
    body.update(extra)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    row["t_send"] = time.monotonic() - t0
    try:
        conn.request("POST", u.path.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode("utf-8"),
                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
        resp = conn.getresponse()
        if resp.status != 200:
            row["error"] = "HTTP %d: %s" % (resp.status, resp.read(300).decode("utf-8", "replace"))
            return row
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                ev = json.loads(payload.decode("utf-8"))
            except ValueError:
                continue
            if ev.get("error"):
                row["error"] = "SSE error: %s" % json.dumps(ev["error"])[:300]
                break
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if row["t_first"] is None and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")):
                    row["t_first"] = time.monotonic() - t0
            if ev.get("usage"):
                row["prompt_tokens"] = ev["usage"].get("prompt_tokens")
                row["completion_tokens"] = ev["usage"].get("completion_tokens")
    except (OSError, http.client.HTTPException) as e:
        row["error"] = "%s: %s" % (type(e).__name__, e)
    finally:
        row["t_end"] = time.monotonic() - t0
        conn.close()
    if row["error"] is None and row["t_first"] is None:
        row["error"] = "no token received"
    return row


def run_step(args, model, size, tag):
    t0 = time.monotonic()
    rows = [None] * args.streams
    barrier = threading.Barrier(args.streams)

    def worker(i):
        prompt = make_prompt(tag, i, size, args.chars_per_token)
        barrier.wait()
        rows[i] = stream_request(args.url, model, prompt, args.gen_tokens, args.timeout, args.extra_body, t0)

    th = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(args.streams)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return judge(args, size, rows)


def judge(args, size, rows):
    est = [int(r["prompt_chars"] / args.chars_per_token) for r in rows]
    ptoks = [r["prompt_tokens"] if r["prompt_tokens"] is not None else e for r, e in zip(rows, est)]
    step = {"size_tokens": size, "rows": rows, "held_prompt_tokens": sum(ptoks),
            "token_source": "usage" if all(r["prompt_tokens"] is not None for r in rows) else "estimate",
            "held_total_tokens": sum(ptoks) + sum(r["completion_tokens"] or 0 for r in rows)}
    errs = [r["error"] for r in rows if r["error"]]
    if errs:
        step.update(ok=False, reason="error", detail=errs[0])
        return step
    waits = [r["t_first"] - r["t_send"] for r in rows]
    step["max_wait_s"] = max(waits)
    if max(waits) > args.wait_limit:
        step.update(ok=False, reason="wait", detail="first token after %.1f s > limit %.1f s" % (max(waits),
                                                                                                 args.wait_limit))
        return step
    last_first, first_end = max(r["t_first"] for r in rows), min(r["t_end"] for r in rows)
    step["overlap_s"] = first_end - last_first
    if last_first >= first_end:
        step.update(ok=False, reason="no_overlap",
                    detail="last first token at %.2f s, first end at %.2f s" % (last_first, first_end))
        return step
    step.update(ok=True, reason=None, detail="")
    return step


def detect_model(url, timeout=10.0):
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        conn.request("GET", u.path.rstrip("/") + "/v1/models")
        return json.loads(conn.getresponse().read().decode("utf-8"))["data"][0]["id"]
    finally:
        conn.close()


def fill(args, model, tag, log=print):
    """The growth and refine loop. Returns the result dict."""
    steps, last_ok, first_bad, stop_reason = [], None, None, None
    t_start = time.monotonic()

    def do(size):
        if size * args.streams > args.max_total:
            return {"size_tokens": size, "ok": False, "reason": "max_total",
                    "detail": "streams x size %d > --max-total %d" % (size * args.streams, args.max_total)}
        if time.monotonic() - t_start > args.budget_s:
            return {"size_tokens": size, "ok": False, "reason": "budget",
                    "detail": "time budget %d s spent" % args.budget_s}
        s = run_step(args, model, size, tag)
        log("size %d: %s held_prompt_tokens %d %s" % (size, "PASS" if s["ok"] else "FAIL(%s)" % s["reason"],
                                                      s["held_prompt_tokens"], s["detail"]))
        return s

    size = args.start_tokens
    while True:
        s = do(size)
        steps.append(s)
        if not s["ok"]:
            first_bad = s
            break
        last_ok = s
        size = max(size + 1, int(math.ceil(size * args.growth)))
    stop_reason = first_bad["reason"]
    for _ in range(args.refine):
        if last_ok is None or first_bad.get("rows") is None:
            break
        mid = (last_ok["size_tokens"] + first_bad["size_tokens"]) // 2
        if mid <= last_ok["size_tokens"]:
            break
        s = do(mid)
        steps.append(s)
        if s["ok"]:
            last_ok = s
        elif s.get("rows") is None:
            break
        else:
            first_bad = s
    return {"tool": TOOL_VERSION, "url": args.url, "model": model, "streams": args.streams,
            "gen_tokens": args.gen_tokens, "wait_limit_s": args.wait_limit, "chars_per_token": args.chars_per_token,
            "held_prompt_tokens": last_ok["held_prompt_tokens"] if last_ok else 0,
            "held_total_tokens": last_ok["held_total_tokens"] if last_ok else 0,
            "token_source": last_ok["token_source"] if last_ok else None,
            "largest_passing_size": last_ok["size_tokens"] if last_ok else None,
            "first_failing_size": first_bad["size_tokens"], "stop_reason": stop_reason,
            "first_failure": {k: first_bad.get(k) for k in ("size_tokens", "reason", "detail")},
            "steps": steps}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fill test of protocol cell K (KV pool) for an OpenAI-compatible server")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="", help="model id (default: first id of GET /v1/models)")
    ap.add_argument("--streams", type=int, default=16)
    ap.add_argument("--start-tokens", type=int, default=8192, help="prompt tokens per stream of the first step")
    ap.add_argument("--growth", type=float, default=1.5, help="factor of the prompt size from step to step (> 1)")
    ap.add_argument("--gen-tokens", type=int, default=64, help="max_tokens of each request (ignore_eos)")
    ap.add_argument("--wait-limit", type=float, default=300.0, help="stated limit in seconds for the first token")
    ap.add_argument("--refine", type=int, default=3, help="bisection steps after the first failure")
    ap.add_argument("--max-total", type=int, default=20000000, help="stop when streams x size is above this")
    ap.add_argument("--budget-s", type=float, default=5400.0, help="no new step after this many seconds")
    ap.add_argument("--timeout", type=float, default=1800.0, help="socket timeout of one request, seconds")
    ap.add_argument("--chars-per-token", type=float, default=4.0, help="sizes the prompts (no tokenizer here)")
    ap.add_argument("--extra-body", default="{}", help="JSON object merged into every request body")
    ap.add_argument("--tag", default="", help="text in the unique header (default: start time)")
    ap.add_argument("--out", default="", help="JSON result file")
    args = ap.parse_args(argv)
    if args.growth <= 1.0 or args.streams < 1 or args.start_tokens < 1:
        ap.error("need --growth > 1, --streams >= 1, --start-tokens >= 1")
    args.extra_body = json.loads(args.extra_body)
    model = args.model or detect_model(args.url)
    tag = args.tag or time.strftime("%Y%m%dT%H%M%S")
    res = fill(args, model, tag)
    res["tag"] = tag
    text = json.dumps(res, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    print("held_prompt_tokens %d (%s), largest passing size %s, stop %s at size %s" % (
        res["held_prompt_tokens"], res["token_source"], res["largest_passing_size"], res["stop_reason"],
        res["first_failing_size"]))
    return 0 if res["largest_passing_size"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
