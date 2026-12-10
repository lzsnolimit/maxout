#!/usr/bin/env python3
"""Hold test of protocol cell K (docs/PROTOCOL.md): the largest number of prompt tokens that an OpenAI-compatible
server holds for N streams at the same time, with every stream decoding. Standard library only.

Step at size S: N (16) concurrent streaming requests, each with a unique prompt of about S tokens (unique header
first: no shared prefix), temperature 0, ignore_eos, max_tokens G. A step PASSES only when all of these hold:

  1. every request ends with a finish_reason and without an error;
  2. common window: W = [latest first chunk, earliest finish] of the N streams is not empty, and every stream
     sends at least --min-window-chunks chunks inside W (all N streams decode at the same time in W);
  3. no stall in W: no stream has a gap between two chunks (or its last chunk and its finish) that starts in
     W (a gap that starts before W counts from the start of W; one that ends after W counts in full) above
     L = max(3 x m, min(--stall-factor x m, S_i / --prefill-bound-tps)), where m is the median gap between two
     chunks of all streams inside W and S_i the prompt tokens of the stream; S_i / bound is the shortest time
     in which the server could prefill the stream again after it dropped its KV;
  4. when --metrics-url is given: no counter whose name matches --counter-regex (preemption, retraction,
     eviction, swap, offload) grows during the step.

When a step fails on 2 only because the first streams finish before the last stream gets its first token
(slow serial prefill, not a full pool), G is raised to the estimated need (up to --max-gen-tokens) and the step
runs once more; the raise holds for that step only (the next step starts with --gen-tokens again; the step
records its gen_tokens). The growth (x --growth) stops at the first failing step; then --refine bisection steps.
Rule 4 counts counters and the _sum series of a histogram: the _bucket, _count and _created series of a histogram
grow with every finished request (vllm:request_num_preemptions) and are not read. With --out the result file is
written again after each step ("complete": false until the end), so a time limit from outside keeps the steps.

What a pass proves: during W the server produced tokens for all N streams, each without a pause long enough to
prefill that stream again (when the step says reprefill_excluded true) and, with --metrics-url, without a
preemption or swap counted by the server. A decode step needs the KV of all earlier tokens of the stream, so
the KV of all N prompts (plus the tokens made before W) existed at the same time during W.

What a pass cannot prove from outside the server: (a) that the KV is in card memory and not in host memory
that the server reads in place or moves back in less than L (host offload): run cell K with host offload
switched off (the flags in PROTOCOL.md) and compare the round time in W (window_gap_p50_s) with the decode
round at the same context; (b) that the server keeps the full KV and does not drop or compress parts of it
(the output check of cell Q covers that); (c) the prompt token count when the server does not report usage
(token_source "estimate"); (d) a re-prefill faster than S_i / bound (a prefix cache hit after a preemption:
then the KV was still on the card); (e) pools for unequal stream sizes or other stream counts.

  python3 kv_hold_test.py --url http://127.0.0.1:8000 --out kv_hold.json [--streams 16] [--start-tokens 16384]
      [--growth 1.25] [--refine 3] [--gen-tokens 1024] [--max-gen-tokens 16384] [--min-window-chunks 16]
      [--stall-factor 10] [--prefill-bound-tps 100000] [--metrics-url http://127.0.0.1:8000/metrics]
"""

import argparse
import http.client
import json
import math
import os
import re
import statistics
import sys
import threading
import time
import urllib.parse
import urllib.request

TOOL_VERSION = "kv_hold_test 2"
WORDS = ("table river module window signal market garden copper engine planet carbon vector letter shadow "
         "harbor rocket candle silver forest bridge castle pencil marble ladder violet orange thunder meadow "
         "button falcon tunnel lemon").split()
COUNTER_RE = "preempt|retract|evict|swap|offload"


def make_prompt(tag, stream, size_tokens, chars_per_token):
    """A unique text of about size_tokens tokens: header first, then pseudo-random words (deterministic)."""
    head = "[kv hold %s stream %d size %d] Read the list and reply with the count of words.\n" % (tag, stream,
                                                                                                 size_tokens)
    want = int(size_tokens * chars_per_token)
    parts, n, x = [head], len(head), (stream * 7919 + size_tokens * 104729 + 12345) & 0x7FFFFFFF
    while n < want:
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        w = WORDS[(x >> 8) % len(WORDS)]
        parts.append(w + " ")
        n += len(w) + 1
    return "".join(parts)


def stream_request(url, model, prompt, gen_tokens, timeout, extra, t0):
    """One streaming request. Times in seconds since t0 (time.monotonic)."""
    u = urllib.parse.urlparse(url)
    row = {"error": None, "chunk_t": [], "t_finish": None, "finish_reason": None, "prompt_tokens": None,
           "completion_tokens": None, "prompt_chars": len(prompt)}
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
            "max_tokens": gen_tokens, "temperature": 0, "ignore_eos": True, "stream_options": {"include_usage": True}}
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
            now = time.monotonic() - t0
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
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning") or d.get("tool_calls"):
                    row["chunk_t"].append(now)
                if ch.get("finish_reason") and row["t_finish"] is None:
                    row["finish_reason"], row["t_finish"] = ch["finish_reason"], now
            if ev.get("usage"):
                row["prompt_tokens"] = ev["usage"].get("prompt_tokens")
                row["completion_tokens"] = ev["usage"].get("completion_tokens")
    except (OSError, http.client.HTTPException) as e:
        row["error"] = "%s: %s" % (type(e).__name__, e)
    finally:
        row["t_end"] = time.monotonic() - t0
        conn.close()
    if row["error"] is None and not row["chunk_t"]:
        row["error"] = "no token received"
    elif row["error"] is None and row["finish_reason"] is None:
        row["error"] = "stream ended without finish_reason"
    return row


def read_counters(metrics_url, regex, timeout=10.0):
    """{series: value} of the Prometheus text lines whose metric name matches regex; or {"_error": text}."""
    try:
        with urllib.request.urlopen(metrics_url, timeout=timeout) as r:
            text = r.read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001 - any failure: the counters are not read
        return {"_error": "%s: %s" % (type(e).__name__, e)}
    pat = re.compile(regex)
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(None, 1)
        name = parts[0].split("{", 1)[0]
        # A histogram has _bucket and _count series that grow with every observation (for
        # vllm:request_num_preemptions: every finished request, also with 0 preemptions) and a _created time
        # stamp; only its _sum series counts events.
        if len(parts) == 2 and pat.search(name) and not name.endswith(("_bucket", "_count", "_created")):
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                continue
    return out


def judge(args, size, rows, gen, before=None, after=None):
    """Pass or fail of one step (the rules of the module text)."""
    est = [int(r["prompt_chars"] / args.chars_per_token) for r in rows]
    ptoks = [r["prompt_tokens"] if r["prompt_tokens"] is not None else e for r, e in zip(rows, est)]
    step = {"size_tokens": size, "gen_tokens": gen, "held_prompt_tokens": sum(ptoks),
            "token_source": "usage" if all(r["prompt_tokens"] is not None for r in rows) else "estimate",
            "rows": [{k: r[k] for k in ("error", "finish_reason", "prompt_tokens", "completion_tokens", "t_send",
                                        "t_finish", "t_end")} for r in rows],
            "counters": None, "gen_needed": None, "reprefill_excluded": None}
    errs = [r["error"] for r in rows if r["error"]]
    if errs:
        step.update(ok=False, reason="error", detail=errs[0])
        return step
    stop = [r["t_finish"] for r in rows]
    w0, w1 = max(r["chunk_t"][0] for r in rows), min(stop)
    gaps = [b - a for r in rows for a, b in zip(r["chunk_t"], r["chunk_t"][1:])]
    g_all = statistics.median(gaps) if gaps else 0.0
    tpc = statistics.mean(((r["completion_tokens"] or len(r["chunk_t"])) / float(len(r["chunk_t"]))) for r in rows)
    stagger = w0 - min(r["chunk_t"][0] for r in rows)
    if g_all > 0:
        step["gen_needed"] = int(math.ceil((stagger / g_all + 2 * args.min_window_chunks) * tpc * 1.25))
    in_w = [[t for t in r["chunk_t"] if w0 < t <= w1] for r in rows]
    step.update(window_t0=w0, window_t1=w1, window_s=w1 - w0, window_chunks_min=min(len(x) for x in in_w))
    if w1 <= w0:
        step.update(ok=False, reason="no_common_window",
                    detail="last first chunk at %.2f s, first finish at %.2f s" % (w0, w1))
        return step
    if step["window_chunks_min"] < args.min_window_chunks:
        step.update(ok=False, reason="thin_window", detail="a stream has %d chunks in the window (< %d)" % (
            step["window_chunks_min"], args.min_window_chunks))
        return step
    wgaps = [b - a for x in in_w for a, b in zip(x, x[1:])]
    m = statistics.median(wgaps)
    worst, excluded = None, True
    for r, pt in zip(rows, ptoks):
        floor = pt / args.prefill_bound_tps
        limit = max(3 * m, min(args.stall_factor * m, floor))
        excluded = excluded and limit <= floor
        # Gaps that start inside the window count in full (also past its end: a pause that starts in the
        # window has no prefill to explain it). A gap that starts before the window counts from the window
        # start only (before it, the prefill of the other streams can pause the decode legitimately).
        seq = r["chunk_t"] + [r["t_finish"]]
        g = max(b - max(a, w0) for a, b in zip(seq, seq[1:]) if a < w1 and b > w0)
        if g > limit and (worst is None or g - limit > worst[0] - worst[1]):
            worst = (g, limit)
    step.update(window_gap_p50_s=m, reprefill_excluded=excluded)
    held_w0 = 0.0
    for r, pt in zip(rows, ptoks):
        ratio = (r["completion_tokens"] or len(r["chunk_t"])) / float(len(r["chunk_t"]))
        held_w0 += pt + ratio * sum(1 for t in r["chunk_t"] if t <= w0)
    step["held_tokens_at_window_start"] = int(held_w0)
    if worst:
        step.update(ok=False, reason="stall", detail="gap %.3f s in the window > limit %.3f s" % worst)
        return step
    if before is not None:
        if "_error" in before or "_error" in after:
            step["counters"] = {"error": before.get("_error") or after.get("_error")}
        else:
            grew = {k: after.get(k, 0.0) - v for k, v in before.items() if after.get(k, 0.0) > v}
            grew.update({k: v for k, v in after.items() if k not in before and v > 0})
            step["counters"] = {"grew": grew}
            if grew:
                step.update(ok=False, reason="preempt_counter", detail="counters grew: %s" % sorted(grew))
                return step
    step.update(ok=True, reason=None, detail="")
    return step


def run_step(args, model, size, tag, gen):
    t0 = time.monotonic()
    rows = [None] * args.streams
    barrier = threading.Barrier(args.streams)

    def worker(i):
        prompt = make_prompt(tag, i, size, args.chars_per_token)
        barrier.wait()
        rows[i] = stream_request(args.url, model, prompt, gen, args.timeout, args.extra_body, t0)

    before = read_counters(args.metrics_url, args.counter_regex) if args.metrics_url else None
    th = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(args.streams)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    after = read_counters(args.metrics_url, args.counter_regex) if args.metrics_url else None
    return judge(args, size, rows, gen, before, after)


def detect_model(url, timeout=10.0):
    with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))["data"][0]["id"]


def summary(args, model, steps, last_ok, first_bad, complete):
    """The result dict of the steps so far."""
    return {"tool": TOOL_VERSION, "url": args.url, "model": model, "streams": args.streams, "complete": complete,
            "settings": {k: getattr(args, k) for k in ("start_tokens", "growth", "refine", "gen_tokens",
                                                       "max_gen_tokens", "min_window_chunks", "stall_factor",
                                                       "prefill_bound_tps", "metrics_url", "counter_regex",
                                                       "chars_per_token", "max_total")},
            "held_prompt_tokens": last_ok["held_prompt_tokens"] if last_ok else 0,
            "held_tokens_at_window_start": last_ok["held_tokens_at_window_start"] if last_ok else 0,
            "token_source": last_ok["token_source"] if last_ok else None,
            "reprefill_excluded": last_ok["reprefill_excluded"] if last_ok else None,
            "counters_checked": bool(last_ok and last_ok["counters"] and "grew" in last_ok["counters"]),
            "largest_passing_size": last_ok["size_tokens"] if last_ok else None,
            "first_failing_size": first_bad["size_tokens"] if first_bad else None,
            "stop_reason": first_bad["reason"] if first_bad else None,
            "first_failure": {k: first_bad.get(k) for k in ("size_tokens", "reason", "detail")} if first_bad else None,
            "steps": steps}


def hold(args, model, tag, log=print, on_step=None):
    """Growth, gen raise and refine loop. Returns the result dict. on_step(partial result) after each step."""
    steps, last_ok, first_bad = [], None, None
    t_start = time.monotonic()

    def do(size):
        if size * args.streams > args.max_total:
            return {"size_tokens": size, "ok": False, "reason": "max_total", "measured": False,
                    "detail": "streams x size %d > --max-total %d" % (size * args.streams, args.max_total)}
        if time.monotonic() - t_start > args.budget_s:
            return {"size_tokens": size, "ok": False, "reason": "budget", "measured": False,
                    "detail": "time budget %d s spent" % args.budget_s}
        s = run_step(args, model, size, tag, args.gen_tokens)
        if (not s["ok"] and s["reason"] in ("no_common_window", "thin_window") and s["gen_needed"]
                and args.gen_tokens < s["gen_needed"] <= args.max_gen_tokens):
            log("size %d: %s with %d gen tokens; again with %d" % (size, s["reason"], args.gen_tokens,
                                                                     s["gen_needed"]))
            steps.append(dict(s, superseded=True))
            s = run_step(args, model, size, tag, s["gen_needed"])   # the raise holds for this step only
        s["measured"] = True
        log("size %d: %s held_prompt_tokens %d %s" % (size, "PASS" if s["ok"] else "FAIL(%s)" % s["reason"],
                                                      s["held_prompt_tokens"], s["detail"]))
        return s

    def note(s):
        steps.append(s)
        if on_step:
            on_step(summary(args, model, steps, last_ok if not s["ok"] else s, first_bad if s["ok"] else s, False))

    size = args.start_tokens
    while True:
        s = do(size)
        note(s)
        if not s["ok"]:
            first_bad = s
            break
        last_ok = s
        size = max(size + 1, int(math.ceil(size * args.growth)))
    stop_reason = first_bad["reason"]
    for _ in range(args.refine):
        if last_ok is None or not first_bad["measured"]:
            break
        mid = (last_ok["size_tokens"] + first_bad["size_tokens"]) // 2
        if mid <= last_ok["size_tokens"]:
            break
        s = do(mid)
        note(s)
        if s["ok"]:
            last_ok = s
        else:
            first_bad = s
    res = summary(args, model, steps, last_ok, first_bad, True)
    res["stop_reason"] = stop_reason   # the reason of the first failure of the growth (not of a refine step)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Hold test of protocol cell K (KV pool) for an OpenAI-compatible server")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="", help="model id (default: first id of GET /v1/models)")
    ap.add_argument("--streams", type=int, default=16)
    ap.add_argument("--start-tokens", type=int, default=16384, help="prompt tokens per stream of the first step")
    ap.add_argument("--growth", type=float, default=1.25, help="factor of the prompt size from step to step (> 1)")
    ap.add_argument("--refine", type=int, default=3, help="bisection steps after the first failure")
    ap.add_argument("--gen-tokens", type=int, default=1024, help="max_tokens of each request (ignore_eos)")
    ap.add_argument("--max-gen-tokens", type=int, default=16384, help="upper bound of the automatic raise")
    ap.add_argument("--min-window-chunks", type=int, default=16, help="chunks of each stream in the window")
    ap.add_argument("--stall-factor", type=float, default=10.0, help="stall limit in median gaps (see text)")
    ap.add_argument("--prefill-bound-tps", type=float, default=100000.0,
                    help="an upper bound of the prefill rate of the server, tokens/s (see text)")
    ap.add_argument("--metrics-url", default="", help="Prometheus text endpoint, for example URL/metrics")
    ap.add_argument("--counter-regex", default=COUNTER_RE, help="metric names that must not grow in a step")
    ap.add_argument("--max-total", type=int, default=20000000, help="stop when streams x size is above this")
    ap.add_argument("--budget-s", type=float, default=7200.0, help="no new step after this many seconds")
    ap.add_argument("--timeout", type=float, default=3600.0, help="socket timeout of one request, seconds")
    ap.add_argument("--chars-per-token", type=float, default=4.0, help="sizes the prompts (no tokenizer here)")
    ap.add_argument("--extra-body", default="{}", help="JSON object merged into every request body")
    ap.add_argument("--tag", default="", help="text in the unique header (default: start time)")
    ap.add_argument("--out", default="", help="JSON result file")
    args = ap.parse_args(argv)
    if (args.growth <= 1.0 or args.streams < 1 or args.start_tokens < 1 or args.gen_tokens < 1
            or args.min_window_chunks < 1 or args.prefill_bound_tps <= 0):
        ap.error("need --growth > 1 and positive --streams, --start-tokens, --gen-tokens, --min-window-chunks, "
                 "--prefill-bound-tps")
    try:
        args.extra_body = json.loads(args.extra_body)
        assert isinstance(args.extra_body, dict)
    except (ValueError, AssertionError):
        ap.error("--extra-body must be a JSON object")
    model = args.model or detect_model(args.url)
    tag = args.tag or time.strftime("%Y%m%dT%H%M%S")
    def write(r):
        if args.out:
            r["tag"] = tag
            with open(args.out + ".tmp", "w", encoding="utf-8") as f:
                json.dump(r, f, indent=1)
            os.replace(args.out + ".tmp", args.out)

    res = hold(args, model, tag, on_step=write)
    write(res)
    print("held_prompt_tokens %d (%s), at window start %d, largest passing size %s, reprefill_excluded %s, "
          "counters_checked %s, stop %s at size %s" % (
              res["held_prompt_tokens"], res["token_source"], res["held_tokens_at_window_start"],
              res["largest_passing_size"], res["reprefill_excluded"], res["counters_checked"], res["stop_reason"],
              res["first_failing_size"]))
    return 0 if res["largest_passing_size"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
