#!/usr/bin/env python3
"""Performance gate for the ink4060 HTTP server (standard library only).

It runs fixed scenarios against a server and checks them against a baseline file. The purpose is to find a
silent fallback (fused rounds -> single-stream steps, fast kernels -> reference kernels, host-mapped KV) or a
speed regression before or right after a deploy. Run it against a server that has the live flags (prefix cache
ON); the order of the scenarios is part of the test:

  short4          4 streams, short prompts
  short1          1 stream, short prompt
  rewrite24       4 x ~24K tokens, "print this file again with one change": the file to copy is about 13K tokens
                  before the end of the prompt (a drafter that sees only the last 8,192 tokens cannot see it);
                  tokens_per_fused_round (baseline limit min_tokens_per_fused_round) shows that drafts from
                  that far source are accepted
  long72          4 x ~72K tokens (after the short runs)
  long74_full     (not in the default list: needs the pool of --dspark-kv-window 8192)
                  4 x ~74.1K tokens, other prompts: the prefix cache holds the pool (the case that failed);
                  the baseline limit max_cached_tokens proves that it was a cache miss
  long74_hit      the same 4 prompts again: prefix-cache hit path (min_cached_tokens)
  pisub           (not in the default list: about 6 minutes) replay of a recorded coding-agent session with
                  subagents that run at the same time (tests/data/pi_session/pisub.json, made by
                  scripts/pi_session_pack.py): 67 requests in 10 conversations; each request starts delay_ms
                  after the end of the request that it waits for. Values: wall_s, sum_first_token_s,
                  sum_decode_s, decode_tps, max_first_token_s, max_turn_s (limits max_wall_s,
                  max_sum_first_token_s, max_max_turn_s, min_decode_tps)

  python3 scripts/perf_gate.py --url http://127.0.0.1:18081 --out gate.json
  python3 scripts/perf_gate.py --url ... --scenarios short4,short1        (quick check)

Each gate run puts a new random line at the start of every prompt, so its prompts are never in the prefix cache
before the run. The counters are deltas of the whole server: run the gate on a server without other traffic.

Exit code 0 = PASS, 1 = FAIL, 2 = could not run. One line per check: PASS / FAIL / SKIP. SKIP = the server
does not report the value; with "require_counters": true in the baseline this is a FAIL. The limits belong to
one server configuration ("expect_status" in the baseline, for example the prefill chunk). "counters_gt0": each
launch counter must be > 0 after the run. "counters_any_gt0": groups of counters of alternative kernel paths (a start
switch selects the path); the sum of each group must be > 0, and the check line names the path that served.
"counters_eq0": each counter must be 0 after the run (fallback counters); a counter that the server does not have passes.
"""
import argparse, hashlib, json, os, random, secrets, sys, threading, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_realistic import _code_function, build_long_code  # noqa: E402

CPT = 2.8437  # characters per token of build_long_code text with this tokenizer (measured with count_tokens)
SCENARIOS = {
    # name: (streams, total prompt tokens, first seed, max_tokens)
    "short4": (4, 4000, 9100, 256),
    "short1": (1, 1000, 9200, 256),
    "rewrite24": (4, 96000, 6060, 1536),
    "long72": (4, 287500, 4060, 1024),
    "long74_full": (4, 296000, 5060, 1024),
    "long74_hit": (4, 296000, 5060, 1024),
}
# Scenarios that replay a packed session file (scripts/pi_session_pack.py): name -> file.
SESSION_SCENARIOS = {"pisub": os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data",
                                           "pi_session", "pisub.json")}
SESSION_MIN_DECODE_TOKENS = 64   # decode_tps of a session uses only the requests with this many output tokens or more
ORDER = ["short4", "short1", "rewrite24", "long72", "long74_full", "long74_hit", "pisub"]
# Default: the scenarios that fit the production pool. With --dspark-kv-window 16384 the pool is about 295,000 tokens and
# 4 x 74.1K + 4 x 1,024 new tokens (300,600) does not fit: ask for long74_full,long74_hit only with the window 8192.
# The long scenarios stay last because of their cache state.
DEFAULT_ORDER = ["short4", "short1", "rewrite24", "long72"]
# Scenarios of the "rewrite" class: build_rewrite_prompt makes their prompts.
REWRITE_SCENARIOS = ("rewrite24",)
# Layout of a rewrite prompt as parts of its token count. For 24,000 tokens: about 7,000 tokens of other files,
# the file to rewrite (4,000 tokens), then about 13,000 tokens of other files and the instruction.
REWRITE_FILE_PART = 4000 / 24000
REWRITE_TAIL_PART = 13000 / 24000
REWRITE_CONTEXT_FILE_TOKENS = 4400   # largest size of one file of the other code text
REWRITE_PATH = "billing/settlement_rules.py"
REWRITE_CONSTANT = "SETTLEMENT_WINDOW_SECONDS"


def rewrite_markers(path):
    """The begin line and the end line of a file in a rewrite prompt."""
    return "=== BEGIN FILE %s ===" % path, "=== END FILE %s ===" % path


def _rewrite_file(path, chars, rng, used, extra=""):
    """One marked Python file of about `chars` characters (markers included) from the code generator."""
    begin, end = rewrite_markers(path)
    parts = ['"""%s - internal helpers for the billing and logistics service."""\n' % path,
             "import logging\n\nlog = logging.getLogger(__name__)\n" + extra]
    size = len(begin) + len(end) + 3 + sum(len(p) for p in parts) + 2
    while size < chars:
        fn = _code_function(rng, used)
        if size + len(fn) + 2 - chars > chars - size:   # nearer to the size without this function
            break
        parts.append(fn)
        size += len(fn) + 2
    return "%s\n%s%s\n" % (begin, "\n\n".join(parts), end)


def rewrite_spec(seed):
    """(path, constant name, old value, new value) of the rewrite prompt of a seed."""
    rng = random.Random("rewrite-spec-%d" % seed)
    old = rng.randrange(1000, 9000)
    return REWRITE_PATH, REWRITE_CONSTANT, old, old + rng.randrange(1, 1000)


def build_rewrite_prompt(target_tokens, seed, head=""):
    """A prompt of about target_tokens (estimate: CPT) that asks for one file again with one changed constant.

    Order: head (nonce line), a short introduction, files of other code, the file to rewrite, files of other code
    (REWRITE_TAIL_PART of the prompt), the instruction. The same seed and head give the same text; the function
    names are unique in the whole prompt.
    """
    path, const, old, new = rewrite_spec(seed)
    begin, end = rewrite_markers(path)
    rng = random.Random(seed)
    used = set()
    intro = ("You are working on the Python project below. Each file is between a line "
             "\"=== BEGIN FILE <path> ===\" and a line \"=== END FILE <path> ===\".\n\n")
    task = ("\nTask: print the complete file %s again, from the line \"%s\" to the line \"%s\" (print these two "
            "marker lines too). Make exactly one change: the constant %s has the value %d now, set it to %d (the line "
            "\"%s = %d\" becomes \"%s = %d\"). Copy all other lines of the file without a change. Do not print other "
            "files. Do not print an explanation, a comment about the change, a code fence or reasoning text. The first "
            "line of your answer is \"%s\".") % (path, begin, end, const, old, new, const, old, const, new, begin)
    total = int(target_tokens * CPT)
    file_chars = int(total * REWRITE_FILE_PART)
    tail_chars = int(total * REWRITE_TAIL_PART) - len(task)
    lead_chars = total - len(head) - len(intro) - file_chars - len(task) - tail_chars
    step = int(REWRITE_CONTEXT_FILE_TOKENS * CPT)
    n = [0]

    def context(chars):   # files of equal size, each not larger than `step`; a size error goes to the next file
        out = []
        for left in range(-(-max(chars, 0) // step), 0, -1):
            n[0] += 1
            out.append(_rewrite_file("billing/helpers_%02d.py" % n[0], chars // left, rng, used) + "\n")
            chars -= len(out[-1])
        return "".join(out)

    lead = context(lead_chars)
    target = _rewrite_file(path, file_chars, rng, used, "\n%s = %d\n" % (const, old))
    return head + intro + lead + target + "\n" + context(tail_chars) + task


def get(url, path, api_key=None, timeout=10):
    req = urllib.request.Request(url + path, headers=({"Authorization": "Bearer " + api_key} if api_key else {}))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def metrics(url, api_key):
    out = {}
    try:
        for line in get(url, "/metrics", api_key).splitlines():
            p = line.split()
            if len(p) == 2 and not line.startswith("#"):
                try:
                    out[p[0]] = float(p[1])
                except ValueError:
                    pass
    except Exception as e:  # the gate reports the missing counters as SKIP / FAIL
        out["_error"] = repr(e)
    return out


def stream_request(url, api_key, body):
    """One streamed chat request. Times: t0 (send), first and last streamed piece (reasoning, content or tool-call
    arguments), end (stream closed)."""
    hdr = {"Content-Type": "application/json"}
    if api_key:
        hdr["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=hdr)
    t0 = time.time(); first = last = None; text = []; usage = None; err = None; finish = None
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            for raw in r:
                s = raw.decode("utf-8", "replace").strip()
                if not s.startswith("data:") or s == "data: [DONE]":
                    continue
                d = json.loads(s[5:])
                for c in d.get("choices", []):
                    dl = c.get("delta") or {}
                    piece = (dl.get("reasoning_content") or dl.get("reasoning") or "") + (dl.get("content") or "")
                    piece += "".join((tc.get("function") or {}).get("arguments") or "" for tc in dl.get("tool_calls") or [])
                    if piece:
                        now = time.time(); first = first or now; last = now; text.append(piece)
                    finish = c.get("finish_reason") or finish
                if d.get("usage"):
                    usage = d["usage"]
    except Exception as e:
        err = repr(e)
    u = usage or {}
    return {"t0": t0, "first": first, "last": last, "end": time.time(), "err": err, "finish": finish,
            "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "sha": hashlib.sha256("".join(text).encode()).hexdigest()[:16]}


def run_streams(url, api_key, prompts, max_tok):
    res = [None] * len(prompts)

    def one(i):
        body = {"messages": [{"role": "user", "content": prompts[i]}], "max_tokens": max_tok, "temperature": 0,
                "stream": True, "stream_options": {"include_usage": True}}
        res[i] = stream_request(url, api_key, body)

    th = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    for t in th:
        t.start(); time.sleep(0.05)
    for t in th:
        t.join()
    return res


def session_bodies(sess, head=""):
    """The request bodies of a packed session, in plan order: params + tools + messages[:cut] of the chain. A head
    text goes before the system message of every chain (the same text in all chains: the subagents keep their
    shared prefix)."""
    out = []
    for p in sess["plan"]:
        ch = sess["chains"][p["chain"]]
        msgs = ch["messages"][:p["cut"]]
        if head and msgs and msgs[0].get("role") == "system":
            msgs = [dict(msgs[0], content=head + msgs[0]["content"])] + msgs[1:]
        out.append(dict(ch["params"], messages=msgs, tools=ch["tools"]))
    return out


def run_session(url, api_key, plan, bodies):
    """Replays the plan, one thread per request: a request starts delay_ms after the end of its pred request (pred
    "-": after the start). Returns (results in plan order, start time)."""
    res = [None] * len(plan)
    done = {p["tag"]: threading.Event() for p in plan}
    ends = {}
    t_start = time.time()

    def one(i):
        p = plan[i]
        try:
            base = t_start
            if p["pred"] != "-":
                done[p["pred"]].wait()
                base = ends[p["pred"]]
            time.sleep(max(0.0, base + p["delay_ms"] / 1000.0 - time.time()))
            res[i] = dict(stream_request(url, api_key, bodies[i]), tag=p["tag"], chain=p["chain"])
        finally:
            ends[p["tag"]] = res[i]["end"] if res[i] else time.time()
            done[p["tag"]].set()

    th = [threading.Thread(target=one, args=(i,)) for i in range(len(plan))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res, t_start


def session_values(res, t_start, min_tokens=SESSION_MIN_DECODE_TOKENS):
    """Values of a session replay. decode_tps = (output tokens - 1) / (last - first piece), summed over the requests
    with min_tokens output tokens or more (short tool-call turns are mostly first-token time)."""
    first = [r["first"] - r["t0"] for r in res if r["first"] is not None]
    dec = [(r["last"] - r["first"], r["completion_tokens"] or 0) for r in res if r["first"] is not None]
    long_dec = [(s, n) for s, n in dec if n >= min_tokens]
    span = sum(s for s, _ in long_dec)
    return {"wall_s": max(r["end"] for r in res) - t_start, "sum_first_token_s": sum(first),
            "sum_decode_s": sum(s for s, _ in dec), "output_tokens": sum((r["completion_tokens"] or 0) for r in res),
            "decode_tps": (sum(n - 1 for _, n in long_dec) / span) if span > 0 else 0.0,
            "max_first_token_s": max(first) if first else None, "max_turn_s": max(r["end"] - r["t0"] for r in res),
            "turns": [{"tag": r["tag"], "chain": r["chain"], "start_s": r["t0"] - t_start,
                       "first_token_s": None if r["first"] is None else r["first"] - r["t0"],
                       "decode_s": None if r["first"] is None else r["last"] - r["first"], "turn_s": r["end"] - r["t0"],
                       "completion_tokens": r["completion_tokens"], "prompt_tokens": r["prompt_tokens"],
                       "cached_tokens": r["cached_tokens"], "finish": r["finish"], "err": r["err"]} for r in res]}


def run_scenario(url, api_key, name, nonce=""):
    # The nonce line makes the prompts of this gate run new for the prefix cache (a second gate run on the same
    # server, or a cache that comes back from SSD, must not turn the miss scenarios into hits).
    head = ("# gate run %s\n" % nonce) if nonce else ""
    if name in SESSION_SCENARIOS:
        with open(SESSION_SCENARIOS[name]) as f:
            sess = json.load(f)
        bodies = session_bodies(sess, head)
        s0 = json.loads(get(url, "/api/status", api_key))
        res, t_start = run_session(url, api_key, sess["plan"], bodies)
    else:
        ways, total, seed0, max_tok = SCENARIOS[name]
        if name in REWRITE_SCENARIOS:
            prompts = [build_rewrite_prompt(total // ways, seed0 + 17 * i, head) for i in range(ways)]
        else:
            prompts = [head + build_long_code(total // ways, seed0 + 17 * i, chars_per_token=CPT) for i in range(ways)]
        s0 = json.loads(get(url, "/api/status", api_key))
        res = run_streams(url, api_key, prompts, max_tok)
    time.sleep(0.3)  # the server publishes the counters of its last loop iteration up to 50 ms later
    s1 = json.loads(get(url, "/api/status", api_key))
    m1 = metrics(url, api_key)
    a, b = s0.get("sched", {}), s1.get("sched", {})

    def d(k):
        return (b.get(k, 0) - a.get(k, 0)) if k in b else None

    if name in SESSION_SCENARIOS:   # a tool-call turn can have no streamed text: HTTP 200 and a finish reason
        ok = all(r and not r["err"] and r["finish"] for r in res)
    else:
        ok = all(r and not r["err"] and r["completion_tokens"] and r["first"] is not None for r in res)
    out = {"name": name, "ok": ok, "errors": [r["err"] for r in res if r and r["err"]],
           "failed_requests_delta": s1.get("failed_requests", 0) - s0.get("failed_requests", 0),
           "prompt_tokens_total": sum((r["prompt_tokens"] or 0) for r in res if r),
           "cached_tokens_total": sum((r["cached_tokens"] or 0) for r in res if r),
           "sha": [r["sha"] for r in res if r], "max_context_tokens": s1.get("max_context_tokens"),
           "kv_host_blocks_total": m1.get("ink4060_kv_host_blocks_total"), "metrics": m1,
           "status": {k: s1.get(k) for k in ("prefill_chunk", "kv_quant", "max_active_requests", "model")}}
    if name in SESSION_SCENARIOS:
        out.update(session_values(res, t_start))
    elif ok:
        t_start = min(r["t0"] for r in res); f_last = max(r["first"] for r in res)
        span = max(r["last"] for r in res) - min(r["first"] for r in res)
        out["prefill_s"] = f_last - t_start
        out["decode_tps"] = sum(r["completion_tokens"] - 1 for r in res) / span if span > 0 else 0.0
    n4 = d("fused4_rounds")
    out["fused4_rounds"] = n4
    out["fused4_round_ms"] = (d("fused4_iter_ms_sum") / n4) if n4 else None
    fu, si = d("multi_decode_tokens_fused"), d("multi_decode_tokens_single")
    out["fused_tokens"], out["single_tokens_multi"] = fu, si
    # No multi-stream decode token at all (for example the streams ran one after the other): coverage 0, not "absent".
    out["fused_coverage"] = None if (fu is None or si is None) else ((fu / (fu + si)) if fu + si > 0 else 0.0)
    # Tokens that one fused round gives to its streams, all widths. Without accepted draft tokens this is the
    # number of streams in the round (4 or less); accepted draft tokens make it larger.
    widths = [v for v in (d("fused%d_rounds" % w) for w in (2, 3, 4)) if v is not None]
    out["fused_rounds"] = sum(widths) if widths else None
    out["tokens_per_fused_round"] = None if (fu is None or not widths) else ((fu / sum(widths)) if sum(widths) > 0 else 0.0)
    for k in ("rr_reason_blocks", "rr_reason_prefill", "rr_reason_ineligible", "rr_reason_width", "single_decode_steps",
              "single_decode_steps_multi", "victim_pauses", "fused_evict_calls", "fused_evict_blocks",
              "headroom_evict_calls", "graph_captures", "prefill_steps", "prefill_steps_interleaved",
              "rr_prefill_no_decoder", "jobs_no_fused"):
        out[k] = d(k)
    return out


def check(results, base):
    """Returns (lines, failed). A limit that is absent from the baseline is not checked."""
    lines, failed = [], False
    need_all = bool(base.get("require_counters"))

    def add(sc, what, val, op, lim):
        nonlocal failed
        if lim is None:
            return
        if val is None:
            failed = failed or need_all
            lines.append("%s %-12s %-28s (the server does not report it)" % ("FAIL" if need_all else "SKIP", sc, what))
            return
        good = {"min": val >= lim, "max": val <= lim, "eq": val == lim}[op]
        failed = failed or not good
        lines.append("%s %-12s %-28s %s (%s %s)" % ("PASS" if good else "FAIL", sc, what,
                                                      ("%.3f" % val) if isinstance(val, float) else val, op, lim))

    for r in results:
        sc = r["name"]; lim = dict(base.get("defaults", {})); lim.update(base.get("scenarios", {}).get(sc, {}))
        add(sc, "requests ok", 1 if r["ok"] else 0, "eq", 1)
        add(sc, "failed_requests_delta", r["failed_requests_delta"], "max", lim.get("max_failed_requests"))
        add(sc, "decode tok/s (aggregate)", r.get("decode_tps"), "min", lim.get("min_decode_tps"))
        add(sc, "prefill s", r.get("prefill_s"), "max", lim.get("max_prefill_s"))
        add(sc, "wall s", r.get("wall_s"), "max", lim.get("max_wall_s"))
        add(sc, "sum first token s", r.get("sum_first_token_s"), "max", lim.get("max_sum_first_token_s"))
        add(sc, "max turn s", r.get("max_turn_s"), "max", lim.get("max_max_turn_s"))
        add(sc, "fused4 round ms", r.get("fused4_round_ms"), "max", lim.get("max_fused4_round_ms"))
        add(sc, "fused4 rounds", r.get("fused4_rounds"), "min", lim.get("min_fused4_rounds"))
        add(sc, "fused coverage", r.get("fused_coverage"), "min", lim.get("min_fused_coverage"))
        add(sc, "tokens per fused round", r.get("tokens_per_fused_round"), "min", lim.get("min_tokens_per_fused_round"))
        add(sc, "rr_reason_blocks", r.get("rr_reason_blocks"), "max", lim.get("max_rr_reason_blocks"))
        add(sc, "single_decode_steps_multi", r.get("single_decode_steps_multi"), "max", lim.get("max_single_decode_steps_multi"))
        add(sc, "single_decode_steps", r.get("single_decode_steps"), "max", lim.get("max_single_decode_steps"))
        add(sc, "victim_pauses", r.get("victim_pauses"), "max", lim.get("max_victim_pauses"))
        add(sc, "jobs_no_fused", r.get("jobs_no_fused"), "max", lim.get("max_jobs_no_fused"))
        add(sc, "cached prompt tokens", r.get("cached_tokens_total"), "min", lim.get("min_cached_tokens"))
        add(sc, "cached prompt tokens", r.get("cached_tokens_total"), "max", lim.get("max_cached_tokens"))
        add(sc, "max_context_tokens", r.get("max_context_tokens"), "min", lim.get("min_max_context_tokens"))
        add(sc, "kv_host_blocks_total", r.get("kv_host_blocks_total"), "max", lim.get("max_kv_host_blocks"))
    if results:
        for k, want in base.get("expect_status", {}).items():
            have = results[-1]["status"].get(k); good = have == want; failed = failed or not good
            lines.append("%s %-12s %-28s %s (eq %s)" % ("PASS" if good else "FAIL", "config", k, have, want))
        m = results[-1]["metrics"]
        for name in base.get("counters_gt0", []):
            v = m.get(name)
            if v is None:
                lines.append("FAIL %-12s %-28s missing in /metrics" % ("counters", name)); failed = True
            else:
                good = v > 0; failed = failed or not good
                lines.append("%s %-12s %-28s %d (> 0)" % ("PASS" if good else "FAIL", "counters", name, v))
        # A group of alternative paths, of which a start switch selects one (for example the FP32 fast global
        # attention kernel, or the tensor-core kernel with INK4060_ATTN_TC_DECODE on): the sum must be > 0, and the
        # line names the counters that moved. A counter that /metrics does not have counts as 0.
        for group in base.get("counters_any_gt0", []):
            vals = [m.get(name) for name in group]
            good = sum(v or 0 for v in vals) > 0; failed = failed or not good
            served = [name for name, v in zip(group, vals) if v]
            lines.append("%s %-12s %s %s (sum > 0; served by %s)" % (
                "PASS" if good else "FAIL", "counters", " + ".join(group),
                " + ".join("missing" if v is None else "%d" % v for v in vals), ", ".join(served) or "none"))
        # Counters that must stay 0: fallback counters of a path that is on (for example the launches that the
        # failed self-check of the n-tile attention kernel sent back to the row-tile kernel). A counter that
        # /metrics does not have (older server) passes.
        for name in base.get("counters_eq0", []):
            v = m.get(name)
            good = not v; failed = failed or not good
            lines.append("%s %-12s %-28s %s (eq 0)" % ("PASS" if good else "FAIL", "counters", name,
                                                       "missing" if v is None else "%d" % v))
    return lines, failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="server base URL, for example http://127.0.0.1:18081")
    ap.add_argument("--baseline", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "perf_gate_baseline.json"))
    ap.add_argument("--scenarios", default=",".join(DEFAULT_ORDER), help="comma list, run in the fixed order (default: %s; all: %s)" % (",".join(DEFAULT_ORDER), ",".join(ORDER)))
    ap.add_argument("--api-key", default=os.environ.get("INK4060_API_KEY"))
    ap.add_argument("--out", default=None, help="write all measured values as JSON")
    ap.add_argument("--nonce", default=None, help="text in the first prompt line (default: new random text per gate run; '' = none)")
    args = ap.parse_args(argv)
    try:
        with open(args.baseline) as f:
            base = json.load(f)
    except Exception as e:
        print("PERF GATE: ERROR baseline %s: %r" % (args.baseline, e)); return 2
    asked = [s for s in args.scenarios.split(",") if s]
    unknown = [s for s in asked if s not in ORDER]
    want = [s for s in ORDER if s in asked]
    if unknown or not want:
        print("PERF GATE: ERROR scenarios %r (known: %s)" % (args.scenarios, ",".join(ORDER))); return 2
    nonce = secrets.token_hex(6) if args.nonce is None else args.nonce
    results = []
    try:
        if base.get("require_counters"):
            sched = json.loads(get(args.url.rstrip("/"), "/api/status", args.api_key)).get("sched", {})
            if "multi_decode_tokens_fused" not in sched:   # an exe from before the gate: no verdict is possible
                print("PERF GATE: ERROR the server does not report the guard counters (exe older than the gate)"); return 2
        for name in want:
            print("[gate] run %s ..." % name, flush=True)
            r = run_scenario(args.url.rstrip("/"), args.api_key, name, nonce)
            results.append(r)
            if name in SESSION_SCENARIOS:
                print("[gate] %s: wall %s s, sum first token %s s, sum decode %s s, decode %s tok/s, %s output tokens, "
                      "max first token %s s, max turn %s s" % (name, *[("%.2f" % v) if isinstance(v, float) else v for v in (
                          r.get("wall_s"), r.get("sum_first_token_s"), r.get("sum_decode_s"), r.get("decode_tps"),
                          r.get("output_tokens"), r.get("max_first_token_s"), r.get("max_turn_s"))]), flush=True)
                continue
            print("[gate] %s: decode %s tok/s, prefill %s s, fused4 %s x %s ms, coverage %s, rr_blocks %s, single steps %s, tokens per fused round %s" % (
                name, *[("%.2f" % v) if isinstance(v, float) else v for v in (
                    r.get("decode_tps"), r.get("prefill_s"), r.get("fused4_rounds"), r.get("fused4_round_ms"),
                    r.get("fused_coverage"), r.get("rr_reason_blocks"), r.get("single_decode_steps"),
                    r.get("tokens_per_fused_round"))]), flush=True)
    except Exception as e:
        print("PERF GATE: ERROR %r" % (e,)); return 2
    lines, failed = check(results, base)
    for line in lines:
        print(line)
    print("PERF GATE: %s" % ("FAIL" if failed else "PASS"), flush=True)   # the verdict comes before the JSON write
    if args.out:
        for r in results:
            r.pop("metrics", None)
        try:
            with open(args.out, "w") as f:
                json.dump({"baseline": args.baseline, "results": results, "checks": lines, "pass": not failed}, f, indent=1)
        except OSError as e:
            print("[gate] could not write %s: %r" % (args.out, e))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
