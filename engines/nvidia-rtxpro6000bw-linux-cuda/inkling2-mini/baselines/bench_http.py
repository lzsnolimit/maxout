#!/usr/bin/env python3
"""OpenAI-compatible streaming benchmark for vLLM, SGLang and the custom engine.

Standard library only (Python 3.8+). It sends POST /v1/chat/completions with stream true to one or more
servers, at fixed concurrency levels, with realistic prompts (data/ in this directory), and writes one JSON
per run plus a short text table. It follows the conventions of eval/bench_speed.py (Protocol C) and
engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/scripts/bench_realistic.py:

  * TTFT = request send -> first SSE chunk that carries content, reasoning text or a tool call.
  * per-stream decode tok/s = (completion_tokens - 1) / (last chunk time - first chunk time).
  * completion_tokens come from the usage field of the stream; if the server sends no usage, the count of
    content chunks is used and the run is labelled "token_source": "stream_chunks_fallback".
  * cold pass: each request starts with a unique header line, so no prefix cache hit is possible.
    warm pass (--warm): the same requests again.
  * a stream that ends without a finish_reason is an error (a truncated stream is not a success).
  * all-streams decode window: from the latest first chunk to the earliest finish of the pass; in it every
    stream decodes. agg_decode_tps_all_streams counts the tokens of all streams inside this window only, so
    prefill and queue time of other streams are not in it.
  * card exclusivity: the compute processes on the card before and after each cell (nvidia-smi
    --query-compute-apps, or --card-procs CMD) and the server process ids (--server-pids, with their child
    processes) go into the cell JSON ("card"); a cell with another process on the card is marked "shared".

Workloads (sizes are targets; the measured prompt_tokens are in the result):
  chat      ~0.5K prompt tokens: one window of data/realistic_mixed_corpus.txt and a question
  code      ~4K   prompt tokens: source files from data/long_context_source.txt and a review task
  agent16k  ~16K  prompt tokens: one coding-agent session of data/pisub.json as a transcript, and a file read
  agent64k  ~64K  prompt tokens: the same, with a larger file read

A/B: --targets A=http://host:8000,B=http://host:8001 --order A,B,B,A,A,B. For each cell
(workload x max_tokens x concurrency) the targets run in the given order, so that A and B are close in time.

Examples:
  python3 bench_http.py --targets vllm=http://127.0.0.1:8000 --out-dir results/vllm_plain
  python3 bench_http.py --targets A=http://127.0.0.1:8000,B=http://127.0.0.1:8001 --ab --workloads chat \\
      --concurrency 1,4 --max-tokens 128 --out-dir results/ab1
  python3 bench_http.py --list-workloads
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse

TOOL_VERSION = "bench_http 2"
CARD_PROCS_CMD = "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader"
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1", "0.0.0.0")
HERE = os.path.dirname(os.path.abspath(__file__))
WORKLOADS = {
    # name: (target prompt tokens, builder name)
    "chat": (500, "chat"),
    "code": (4000, "code"),
    "agent16k": (16000, "agent"),
    "agent64k": (64000, "agent"),
}
CHAT_QUESTIONS = [
    "Explain what the text above does in plain words. Then name one weak point and suggest one improvement.",
    "Summarize the text above in five bullet points, then list two questions a reviewer should ask.",
    "Find one possible bug or unclear statement in the text above and explain how to fix it.",
    "Rewrite the main idea of the text above for a new team member, then give one example of its use.",
]
CODE_TASK = ("You are reviewing the source files above.\n"
             "1. List the main components and say what each one does.\n"
             "2. Point out one likely bug or risk. Give the file name and the code that causes it.\n"
             "3. Propose one concrete refactoring and show the changed code.")
AGENT_TASK = ("Continue the session above as the assistant. Decide the next step, write the exact tool call "
              "that you would make (tool name and JSON arguments), and explain in two sentences why.")


# ---------------------------------------------------------------------------
# Prompt data
# ---------------------------------------------------------------------------

class Data:
    def __init__(self, data_dir):
        self.dir = data_dir
        with open(os.path.join(data_dir, "realistic_mixed_corpus.txt"), encoding="utf-8") as f:
            self.corpus = f.read()
        with open(os.path.join(data_dir, "long_context_source.txt"), encoding="utf-8") as f:
            self.source = f.read()
        with open(os.path.join(data_dir, "pisub.json"), encoding="utf-8") as f:
            pi = json.load(f)
        self.chains = [pi["chains"][k] for k in sorted(pi["chains"])]
        self.chain_names = sorted(pi["chains"])


def window(text, start, length):
    """length characters of text from start (wrapping), moved to the next line start."""
    n = len(text)
    start %= n
    nl = text.find("\n", start)
    if nl != -1 and nl - start < 400:
        start = nl + 1
    out = text[start:start + length]
    if len(out) < length:
        out += "\n" + text[:length - len(out)]
    return out


def flat_content(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for it in c:
            if isinstance(it, dict):
                parts.append(it.get("text") or ("[%s]" % it.get("type", "part")))
            else:
                parts.append(str(it))
        return "\n".join(parts)
    return json.dumps(c, ensure_ascii=False)


def chain_transcript(chain, max_chars):
    """System text and a transcript of the session messages that fits in max_chars (whole messages)."""
    msgs = chain["messages"]
    system = flat_content(msgs[0]["content"]) if msgs and msgs[0]["role"] == "system" else ""
    lines, size = [], 0
    for m in msgs[1:] if system else msgs:
        role = m.get("role")
        body = flat_content(m.get("content"))
        if role == "assistant":
            if m.get("reasoning_content"):
                body = ("(thinking) %s\n" % m["reasoning_content"]) + body
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                body += "\n(tool call) %s %s" % (fn.get("name"), fn.get("arguments"))
        tag = {"user": "[user]", "assistant": "[assistant]", "tool": "[tool result]"}.get(role, "[%s]" % role)
        item = "%s\n%s\n" % (tag, body.strip())
        if lines and size + len(item) > max_chars:
            break
        lines.append(item)
        size += len(item)
    return system, "\n".join(lines)


def build_prompt(data, workload, n, chars_per_token):
    """Messages of prompt number n of a workload (deterministic). The run header is added later."""
    target_tokens, kind = WORKLOADS[workload]
    target_chars = int(target_tokens * chars_per_token)
    if kind == "chat":
        q = CHAT_QUESTIONS[n % len(CHAT_QUESTIONS)]
        body = window(data.corpus, n * 1789, max(200, target_chars - len(q) - 40))
        system = "You are a helpful and precise assistant."
        user = "%s\n\n%s" % (body, q)
    elif kind == "code":
        stride = len(data.source) // 16
        start = (n % 16) * stride + (n // 16) * 7919
        body = window(data.source, start, max(200, target_chars - len(CODE_TASK) - 40))
        system = "You are an expert software engineer. Answer directly."
        user = "%s\n\n%s" % (body, CODE_TASK)
    else:
        chain = data.chains[n % len(data.chains)]
        sys_len = len(chain_transcript(chain, 0)[0])
        system, transcript = chain_transcript(chain, max(2000, int(target_chars * 0.6) - sys_len))
        fill = max(200, target_chars - len(system) - len(transcript) - len(AGENT_TASK) - 120)
        stride = len(data.source) // 16
        start = (n % 16) * stride + (n // 16) * 7919 + 3 * stride // 7
        read = window(data.source, start, fill)
        user = ("Session so far:\n\n%s\n[tool result]\n(read of repository files)\n%s\n\n%s"
                % (transcript, read, AGENT_TASK))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def with_header(messages, header):
    out = [dict(m) for m in messages]
    out[0]["content"] = header + "\n" + out[0]["content"]
    return out


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def parse_base(url):
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise SystemExit("bad URL: %s" % url)
    return u.scheme, u.hostname, u.port or (443 if u.scheme == "https" else 80), u.path.rstrip("/")


def api_headers(api_key):
    h = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        h["Authorization"] = "Bearer " + api_key
    return h


def get_json(url, path, api_key, timeout=10.0):
    scheme, host, port, prefix = parse_base(url)
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = cls(host, port, timeout=timeout)
    try:
        conn.request("GET", prefix + path, headers=api_headers(api_key))
        r = conn.getresponse()
        body = r.read()
        if r.status != 200:
            raise RuntimeError("GET %s: HTTP %d" % (path, r.status))
        return json.loads(body.decode("utf-8"))
    finally:
        conn.close()


def stream_chat(url, api_key, body, timeout, t0):
    """One streaming request. Times are seconds since t0 (time.monotonic)."""
    scheme, host, port, prefix = parse_base(url)
    row = {"error": None, "finish_reason": None, "t_finish": None, "usage": None, "chunk_t": [], "chunk_kinds": {},
           "content_chars": 0, "reasoning_chars": 0, "text_head": ""}
    head = []
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = cls(host, port, timeout=timeout)
    row["t_send"] = time.monotonic() - t0
    try:
        conn.request("POST", prefix + "/v1/chat/completions", json.dumps(body).encode("utf-8"),
                     api_headers(api_key))
        resp = conn.getresponse()
        if resp.status != 200:
            row["error"] = "HTTP %d: %s" % (resp.status, resp.read(400).decode("utf-8", "replace"))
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
                continue
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                c = d.get("content")
                rc = d.get("reasoning_content") or d.get("reasoning")
                tc = d.get("tool_calls")
                if c or rc or tc:
                    row["chunk_t"].append(now)
                    kind = "content" if c else ("reasoning" if rc else "tool_call")
                    row["chunk_kinds"][kind] = row["chunk_kinds"].get(kind, 0) + 1
                    if c:
                        row["content_chars"] += len(c)
                    if rc:
                        row["reasoning_chars"] += len(rc)
                    if len(head) < 40:
                        head.append(c or rc or "")
                if ch.get("finish_reason"):
                    row["finish_reason"] = ch["finish_reason"]
                    if row.get("t_finish") is None:
                        row["t_finish"] = now
            if ev.get("usage"):
                row["usage"] = ev["usage"]
        if row["error"] is None and not row["finish_reason"]:
            row["error"] = "stream ended without finish_reason"
    except (OSError, http.client.HTTPException, socket.timeout) as e:
        row["error"] = "%s: %s" % (type(e).__name__, e)
    finally:
        row["t_end"] = time.monotonic() - t0
        conn.close()
        row["text_head"] = "".join(head)[:200]
    return row


def finalize(row):
    ct = row["chunk_t"]
    u = row["usage"] or {}
    row["stream_chunks"] = len(ct)
    row["usage_completion_tokens"] = u.get("completion_tokens")
    row["prompt_tokens"] = u.get("prompt_tokens")
    row["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    if row["usage_completion_tokens"] is not None:
        row["token_source"] = "usage"
        row["tokens"] = row["usage_completion_tokens"]
    else:
        row["token_source"] = "stream_chunks_fallback"
        row["tokens"] = len(ct)
    row["ttft_s"] = (ct[0] - row["t_send"]) if ct else None
    row["t_first"] = ct[0] if ct else None
    row["t_last"] = ct[-1] if ct else None
    row["decode_s"] = (ct[-1] - ct[0]) if len(ct) > 1 else None
    row["decode_tokens"] = max(0, (row["tokens"] or 0) - 1)
    row["decode_tps"] = (row["decode_tokens"] / row["decode_s"]) if row["decode_s"] else None
    row["tpot_ms"] = (row["decode_s"] * 1000.0 / row["decode_tokens"]) if row["decode_s"] and row["decode_tokens"] else None
    row["itl_ms"] = [(b - a) * 1000.0 for a, b in zip(ct, ct[1:])]
    # Window end = the finish chunk (or the end of the response): tokens without a visible delta at the end
    # of a stream (special tokens, buffered tool JSON) then use window time too.
    row["t_stop"] = row.get("t_finish") if row.get("t_finish") is not None else row.get("t_end")
    span = (row["t_stop"] - ct[0]) if (ct and row["t_stop"] is not None) else None
    row["decode_to_finish_s"] = span if (span and span > 0 and len(ct) > 1) else None
    row["decode_tps_to_finish"] = (row["decode_tokens"] / row["decode_to_finish_s"]) if row["decode_to_finish_s"] else None
    pt = row["prompt_tokens"]
    row["prefill_est_tps"] = (pt / row["ttft_s"]) if (pt and row["ttft_s"]) else None
    unc = (pt - (row["cached_tokens"] or 0)) if pt else None
    row["prefill_est_uncached_tps"] = (unc / row["ttft_s"]) if (unc and row["ttft_s"]) else None
    return row


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def pct(vals, p):
    """Nearest-rank percentile (p in 0..100) of the non-None values, or None."""
    v = sorted(x for x in vals if x is not None)
    if not v:
        return None
    k = max(1, int(math.ceil(p / 100.0 * len(v))))
    return v[k - 1]


def dist(vals):
    v = [x for x in vals if x is not None]
    return {"n": len(v), "p50": pct(v, 50), "p95": pct(v, 95), "min": min(v) if v else None,
            "max": max(v) if v else None, "mean": statistics.mean(v) if v else None}


def summarize(rows):
    ok = [r for r in rows if not r["error"] and r["stream_chunks"]]
    s = {
        "requests": len(rows), "ok": len(ok), "errors": len(rows) - len(ok),
        "error_samples": [r["error"] for r in rows if r["error"]][:5],
        "token_source": sorted(set(r["token_source"] for r in rows)),
        "completion_tokens_usage_total": (sum(r["usage_completion_tokens"] for r in ok)
                                          if ok and all(r["usage_completion_tokens"] is not None for r in ok) else None),
        "stream_chunks_total": sum(r["stream_chunks"] for r in ok),
        "completion_tokens": dist([r["tokens"] for r in ok]),
        "prompt_tokens": dist([r["prompt_tokens"] for r in ok]),
        "cached_tokens_total": (sum(r["cached_tokens"] for r in ok)
                                if ok and all(r["cached_tokens"] is not None for r in ok) else None),
        "ttft_ms": dist([r["ttft_s"] * 1000.0 if r["ttft_s"] is not None else None for r in ok]),
        "itl_chunk_ms": dist([x for r in ok for x in r["itl_ms"]]),
        "tpot_ms": dist([r["tpot_ms"] for r in ok]),
        "per_stream_decode_tps": dist([r["decode_tps"] for r in ok]),
        "prefill_est_tps": dist([r["prefill_est_tps"] for r in ok]),
        "prefill_est_uncached_tps": dist([r["prefill_est_uncached_tps"] for r in ok]),
        "finish_reasons": {},
    }
    for r in rows:
        k = r["finish_reason"] or ("error" if r["error"] else "none")
        s["finish_reasons"][k] = s["finish_reasons"].get(k, 0) + 1
    if rows:
        t_start = min(r["t_send"] for r in rows)
        t_stop = max(r["t_end"] for r in rows)
        s["wall_s"] = t_stop - t_start
        tot = sum(r["tokens"] for r in ok)
        s["output_tokens_total"] = tot
        s["agg_output_tps_incl_ttft"] = (tot / s["wall_s"]) if s["wall_s"] > 0 else None
        dec = [r for r in ok if r["decode_s"]]
        if dec:
            w0, w1 = min(r["t_first"] for r in dec), max(r["t_last"] for r in dec)
            s["decode_window_s"] = w1 - w0
            s["agg_decode_tps_excl_ttft"] = (sum(r["decode_tokens"] for r in dec) / (w1 - w0)) if w1 > w0 else None
        else:
            s["decode_window_s"] = s["agg_decode_tps_excl_ttft"] = None
        ttfts = [r["ttft_s"] for r in ok if r["ttft_s"]]
        pts = [r["prompt_tokens"] for r in ok]
        s["agg_prefill_est_tps"] = (sum(pts) / max(ttfts)) if (ttfts and all(p is not None for p in pts)) else None
        if ok and all(r["prompt_tokens"] for r in ok):
            s["chars_per_prompt_token"] = statistics.mean(r["prompt_chars"] / r["prompt_tokens"] for r in ok)
    s["prompt_tokens_total"] = (sum(r["prompt_tokens"] for r in ok)
                                if ok and all(r["prompt_tokens"] is not None for r in ok) else None)
    s["per_stream_decode_tps_to_finish"] = dist([r.get("decode_tps_to_finish") for r in ok])
    s["all_decode_window"] = all_streams_window(rows)
    s["agg_decode_tps_all_streams"] = s["all_decode_window"]["tps"]
    return s


def all_streams_window(rows):
    """Aggregate decode rate in the window in which every stream decodes: latest first chunk .. earliest finish.

    Tokens of a stream in the window = its chunks with w0 < t <= w1 times its tokens per chunk after the first
    chunk ((tokens - 1) / (chunks - 1)); "exact" is true when every stream has one token per chunk. Defined only
    when every request of the pass is ok, has two or more chunks, and each stream has one request (rounds 1).
    """
    out = {"t0": None, "t1": None, "s": None, "tokens": None, "tps": None, "exact": None, "reason": None}
    streams = [r.get("stream") for r in rows]
    if not rows:
        out["reason"] = "no request"
    elif any(r["error"] or len(r["chunk_t"]) < 2 for r in rows):
        out["reason"] = "a request failed or has fewer than 2 chunks"
    elif None not in streams and len(set(streams)) != len(streams):
        out["reason"] = "more than one request per stream (rounds > 1)"
    else:
        w0 = max(r["chunk_t"][0] for r in rows)
        w1 = min(r["t_stop"] for r in rows)
        out.update(t0=w0, t1=w1, s=w1 - w0)
        if w1 <= w0:
            out["reason"] = "no common window: a stream finished before the last stream got its first token"
        else:
            tok, exact = 0.0, True
            for r in rows:
                ratio = r["decode_tokens"] / float(len(r["chunk_t"]) - 1)
                exact = exact and ratio == 1.0
                tok += ratio * sum(1 for t in r["chunk_t"] if w0 < t <= w1)
            out.update(tokens=tok, tps=tok / (w1 - w0), exact=exact)
    return out


METRIC_NOTES = {
    "ttft_ms": "request send -> first SSE chunk with content, reasoning text or a tool call (includes queueing)",
    "itl_chunk_ms": "time between two content chunks of one request, all requests pooled; a chunk can hold more "
                    "than one token (speculative decoding), so this is per chunk, not per token",
    "tpot_ms": "per request: (last chunk - first chunk) / (completion_tokens - 1)",
    "per_stream_decode_tps": "per request: (completion_tokens - 1) / (last chunk - first chunk)",
    "agg_output_tps_incl_ttft": "all completion tokens / (last response end - first request send)",
    "agg_decode_tps_excl_ttft": "all completion tokens minus 1 per request / (latest last chunk - earliest first chunk)",
    "prefill_est_tps": "coarse estimate, not a prefill measurement: prompt_tokens / TTFT per request. TTFT holds "
                       "queueing, network and the first decode step, so the value is lower than the true prefill "
                       "speed; with a cache hit (warm) it is higher. prefill_est_uncached_tps uses prompt_tokens "
                       "minus cached_tokens",
    "agg_prefill_est_tps": "coarse estimate: sum of prompt_tokens / largest TTFT of the run",
    "token_source": "usage = completion_tokens of the server usage field; stream_chunks_fallback = count of "
                    "content chunks (equals tokens only at 1 token per chunk)",
    "percentiles": "nearest-rank",
    "per_stream_decode_tps_to_finish": "per request: (completion_tokens - 1) / (finish chunk, else response end, "
                                       "- first chunk)",
    "agg_decode_tps_all_streams": "tokens of all streams inside the window from the latest first chunk to the "
                                  "earliest finish (all streams decode in it) / window length; see all_decode_window "
                                  "(exact false: tokens per chunk estimated per stream from its usage)",
    "prompt_tokens_total": "sum of usage.prompt_tokens of the ok requests (null when a server sends no usage)",
    "card": "compute processes on the card before and after the cell and the server process tree; status "
            "exclusive | shared | unverified | off",
}


# ---------------------------------------------------------------------------
# GPU sample
# ---------------------------------------------------------------------------

def all_local(urls):
    return all(parse_base(u)[1] in LOCAL_HOSTS for u in urls)


def gpu_sample(mode, urls):
    if mode == "off":
        return None
    if mode == "auto" and not all_local(urls):
        return None
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"error": "nvidia-smi not found"}
    q = "index,name,memory.used,memory.total,utilization.gpu,power.draw"
    try:
        r = subprocess.run([exe, "--query-gpu=" + q, "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": "%s: %s" % (type(e).__name__, e)}
    gpus = []
    for line in r.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 6:
            gpus.append({"index": p[0], "name": p[1], "memory_used_mib": p[2], "memory_total_mib": p[3],
                         "util_pct": p[4], "power_w": p[5]})
    return {"t_utc": utc_now(), "gpus": gpus, "rc": r.returncode}


def card_procs_cmd(setting, urls):
    """The command that lists the compute processes on the card, or None. setting: auto | off | a command."""
    if setting == "off":
        return None
    if setting == "auto":
        return CARD_PROCS_CMD if all_local(urls) else None
    return setting


def card_procs(cmd):
    """Run cmd (no shell); lines 'pid, used_memory'. Returns {"cmd", "t_utc", "procs": [{"pid", "used"}], ...}."""
    out = {"cmd": cmd, "t_utc": utc_now(), "procs": [], "unparsed": [], "error": None}
    try:
        r = subprocess.run(shlex.split(cmd), capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        out["error"] = "%s: %s" % (type(e).__name__, e)
        return out
    if r.returncode != 0:
        out["error"] = "rc %d: %s" % (r.returncode, r.stderr.strip()[:200])
        return out
    for line in r.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if p[0].isdigit():
            out["procs"].append({"pid": int(p[0]), "used": p[1] if len(p) > 1 else None})
        elif line.strip():
            out["unparsed"].append(line.strip()[:200])
    return out


def pid_tree(pids, proc_dir="/proc"):
    """The given pids and all their descendants (from proc_dir/*/stat). Without proc_dir: the given pids only."""
    tree = set(pids)
    if not os.path.isdir(proc_dir):
        return tree
    parent = {}
    for name in os.listdir(proc_dir):
        if not name.isdigit():
            continue
        try:
            with open(os.path.join(proc_dir, name, "stat")) as f:
                stat = f.read()
            parent[int(name)] = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
    grew = True
    while grew:
        new = {p for p, pp in parent.items() if pp in tree and p not in tree}
        tree |= new
        grew = bool(new)
    return tree


def card_status(cmd, before, after, server_pids, proc_dir="/proc"):
    """Exclusivity record of one cell. status: off | unverified | shared | exclusive."""
    rec = {"cmd": cmd, "before": before, "after": after, "server_pids": sorted(server_pids),
           "server_tree": None, "foreign_pids": None, "status": "off", "reason": "no process check"}
    if cmd is None:
        return rec
    errs = [x["error"] for x in (before, after) if x["error"]]
    if errs:
        rec.update(status="unverified", reason="process list failed: %s" % errs[0])
        return rec
    seen = sorted({p["pid"] for x in (before, after) for p in x["procs"]})
    if not seen:
        rec.update(status="unverified", reason="no compute process listed (the list cannot see the server, "
                                               "for example in a container)")
        return rec
    if not server_pids:
        if len(seen) > 1:
            rec.update(status="shared", foreign_pids=None,
                       reason="%d compute processes and no --server-pids" % len(seen))
        else:
            rec.update(status="unverified", reason="one compute process and no --server-pids to identify it")
        return rec
    tree = pid_tree(server_pids, proc_dir)
    foreign = [p for p in seen if p not in tree]
    rec.update(server_tree=sorted(tree), foreign_pids=foreign)
    if foreign:
        rec.update(status="shared", reason="processes not of the server: %s" % foreign)
    else:
        rec.update(status="exclusive", reason="")
    return rec


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run_pass(args, url, requests):
    """requests: list per stream of request bodies (closed loop: a stream sends its next one after the last)."""
    t0 = time.monotonic()
    barrier = threading.Barrier(len(requests))
    rows, lock = [], threading.Lock()

    def worker(si, bodies):
        barrier.wait()
        for ri, (body, meta) in enumerate(bodies):
            r = stream_chat(url, args.api_key, body, args.timeout, t0)
            r.update(meta)
            r["stream"], r["round"] = si, ri
            finalize(r)
            with lock:
                rows.append(r)

    th = [threading.Thread(target=worker, args=(i, b), daemon=True) for i, b in enumerate(requests)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    rows.sort(key=lambda r: (r["t_send"], r["stream"]))
    return rows


def cell_requests(args, data, model, workload, conc, max_tokens, header_base):
    reqs = []
    for si in range(conc):
        bodies = []
        for ri in range(args.rounds):
            n = si + ri * conc
            msgs = with_header(build_prompt(data, workload, n, args.chars_per_token),
                               "[%s s%d r%d]" % (header_base, si, ri))
            body = {"model": model, "messages": msgs, "stream": True, "max_tokens": max_tokens,
                    "temperature": args.temperature, "seed": args.seed}
            if getattr(args, "client_sampling", False):   # the client sends no sampling field: server default
                del body["temperature"], body["seed"]
            if not args.no_stream_usage:
                body["stream_options"] = {"include_usage": True}
            if args.ignore_eos:
                body["ignore_eos"] = True
            body.update(args.extra_body)
            text = "\n".join(m["content"] for m in msgs)
            meta = {"prompt_n": n, "prompt_chars": len(text),
                    "prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]}
            bodies.append((body, meta))
        reqs.append(bodies)
    return reqs


def slim(rows):
    keep = ("stream", "round", "prompt_n", "prompt_chars", "prompt_sha256", "error", "finish_reason",
            "token_source", "tokens", "usage_completion_tokens", "stream_chunks", "chunk_kinds", "prompt_tokens",
            "cached_tokens", "t_send", "t_first", "t_last", "t_end", "ttft_s", "decode_s", "decode_tps",
            "tpot_ms", "prefill_est_tps", "content_chars", "reasoning_chars", "text_head", "t_finish",
            "decode_tps_to_finish")
    return [{k: r.get(k) for k in keep} for r in rows]


def fmt(v, nd=1):
    return "-" if v is None else "%.*f" % (nd, v)


TABLE_HEAD = ("%-10s %-4s %-9s %4s %4s %-5s %4s %8s %8s %7s %7s %8s %9s %9s %9s %9s %6s %-7s %s" % (
    "label", "rep", "workload", "C", "max", "pass", "err", "TTFT50", "TTFT95", "ITL50", "ITL95", "dec/s50",
    "agg+ttft", "agg-ttft", "agg_all", "pf_est50", "ptok", "tok_src", "card"))


def table_line(label, rep, workload, conc, mt, phase, s, card="off"):
    mark = {"shared": "SHARED", "exclusive": "excl", "unverified": "unverif"}.get(card, card)
    return "%-10s %-4d %-9s %4d %4d %-5s %4d %8s %8s %7s %7s %8s %9s %9s %9s %9s %6s %-7s %s" % (
        label[:10], rep, workload, conc, mt, phase, s["errors"], fmt(s["ttft_ms"]["p50"], 0),
        fmt(s["ttft_ms"]["p95"], 0), fmt(s["itl_chunk_ms"]["p50"], 2), fmt(s["itl_chunk_ms"]["p95"], 2),
        fmt(s["per_stream_decode_tps"]["p50"]), fmt(s.get("agg_output_tps_incl_ttft")),
        fmt(s.get("agg_decode_tps_excl_ttft")), fmt(s.get("agg_decode_tps_all_streams")),
        fmt(s["prefill_est_tps"]["p50"], 0), fmt(s["prompt_tokens"]["p50"], 0), ",".join(s["token_source"]), mark)


def detect_model(url, api_key):
    try:
        d = get_json(url, "/v1/models", api_key)
        return d["data"][0]["id"]
    except Exception as e:  # noqa: BLE001 - report and let the caller decide
        raise SystemExit("cannot read the model id from %s/v1/models (%s); pass --model" % (url, e))


def parse_targets(s):
    out = []
    for i, part in enumerate(x.strip() for x in s.split(",") if x.strip()):
        if "=" in part and not part.startswith("http"):
            lab, url = part.split("=", 1)
        else:
            lab, url = chr(ord("A") + i), part
        parse_base(url)
        out.append((lab.strip(), url.strip()))
    if len({l for l, _ in out}) != len(out):
        raise SystemExit("target labels must be unique")
    return out


def int_list(s):
    return [int(x) for x in s.split(",") if x.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", default="A=http://127.0.0.1:8000",
                    help="comma list LABEL=BASE_URL (base URL without /v1)")
    ap.add_argument("--order", default="", help="comma list of labels, for example A,B,B,A,A,B (default: each once)")
    ap.add_argument("--ab", action="store_true", help="shortcut for --order A,B,B,A,A,B with the first two labels")
    ap.add_argument("--model", default="", help="model id (default: first id of GET /v1/models of each target)")
    ap.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY", ""), help="or env BENCH_API_KEY")
    ap.add_argument("--workloads", default="chat,code,agent16k,agent64k")
    ap.add_argument("--concurrency", default="1,4,8,16")
    ap.add_argument("--max-tokens", default="128,512")
    ap.add_argument("--rounds", type=int, default=1, help="requests per stream in one pass (closed loop)")
    ap.add_argument("--warm", action="store_true", help="after the cold pass, send the same requests again")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234, help="'seed' field of each request")
    ap.add_argument("--client-sampling", action="store_true",
                    help="leave the 'temperature' and 'seed' fields out (a coding-agent client such as pi sends "
                         "neither; the server applies its default, for this checkpoint temperature 1.0)")
    ap.add_argument("--ignore-eos", action="store_true", help="send ignore_eos true (vLLM / SGLang extension)")
    ap.add_argument("--no-stream-usage", action="store_true", help="do not send stream_options.include_usage")
    ap.add_argument("--extra-body", default="{}", help="JSON object merged into every request body")
    ap.add_argument("--chars-per-token", type=float, default=3.6, help="sizes the prompts (no tokenizer here)")
    ap.add_argument("--timeout", type=float, default=1800.0, help="socket timeout of one request, seconds")
    ap.add_argument("--no-warmup", action="store_true", help="skip the short warmup request of each target")
    ap.add_argument("--nvidia-smi", choices=("auto", "on", "off"), default="auto",
                    help="GPU sample before and after each run; auto = only when all targets are on this host")
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--out-dir", default="", help="directory for the JSON files and summary.txt")
    ap.add_argument("--run-tag", default="", help="text in the unique request header (default: start time)")
    ap.add_argument("--skip-done", action="store_true", help="skip a run whose JSON exists and is complete")
    ap.add_argument("--note", default="", help="free text stored in each JSON (for example the server variant)")
    ap.add_argument("--card-procs", default="auto",
                    help="command that lists the compute processes on the card before and after each cell "
                         "(lines 'pid, used_memory'); auto = '%s' when all targets are on this host, else off; "
                         "off = no check" % CARD_PROCS_CMD)
    ap.add_argument("--server-pids", default="",
                    help="comma list of server process ids; their child processes count as the server too")
    ap.add_argument("--rep-offset", type=int, default=0,
                    help="first repeat index in the file names and headers (claim runs: one call per repeat)")
    ap.add_argument("--neutral-header", action="store_true",
                    help="leave the label out of the request header, so that every engine gets the same prompt "
                         "text (and the same prompt token count) in the same repeat")
    ap.add_argument("--list-workloads", action="store_true", help="print the prompt sizes and exit")
    args = ap.parse_args(argv)
    try:
        args.extra_body = json.loads(args.extra_body)
        assert isinstance(args.extra_body, dict)
    except (ValueError, AssertionError):
        ap.error("--extra-body must be a JSON object")
    if args.rounds < 1:
        ap.error("--rounds must be >= 1")
    if args.rep_offset < 0:
        ap.error("--rep-offset must be >= 0")
    try:
        server_pids = [int(x) for x in args.server_pids.split(",") if x.strip()]
    except ValueError:
        ap.error("--server-pids must be a comma list of integers")
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    bad = [w for w in workloads if w not in WORKLOADS]
    if bad:
        ap.error("unknown workloads %s (known: %s)" % (bad, ",".join(WORKLOADS)))
    concs, mts = int_list(args.concurrency), int_list(args.max_tokens)
    data = Data(args.data_dir)

    if args.list_workloads:
        for w in workloads:
            sizes = [sum(len(m["content"]) for m in build_prompt(data, w, n, args.chars_per_token)) for n in range(16)]
            print("%-9s target %6d tok  chars min %d max %d  (n=16, %.1f chars/token assumed)" % (
                w, WORKLOADS[w][0], min(sizes), max(sizes), args.chars_per_token))
        return 0

    targets = parse_targets(args.targets)
    labels = [l for l, _ in targets]
    if args.ab:
        if len(labels) < 2:
            ap.error("--ab needs two targets")
        a, b = labels[:2]
        order = [a, b, b, a, a, b]
    elif args.order:
        order = [x.strip() for x in args.order.split(",") if x.strip()]
    else:
        order = labels
    unknown = [x for x in order if x not in labels]
    if unknown:
        ap.error("--order has unknown labels %s" % unknown)
    url_of = dict(targets)
    run_tag = args.run_tag or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_dir = args.out_dir or os.path.join(os.getcwd(), "bench_http_" + run_tag)
    os.makedirs(out_dir, exist_ok=True)

    models = {}
    for lab, url in targets:
        models[lab] = args.model or detect_model(url, args.api_key)
        if not args.no_warmup:
            wb = {"model": models[lab], "messages": [{"role": "user", "content": "Reply OK."}], "stream": True,
                  "max_tokens": 8, "temperature": 0.0}
            w = stream_chat(url, args.api_key, wb, args.timeout, time.monotonic())
            if w["error"]:
                print("warmup %s: %s" % (lab, w["error"]), file=sys.stderr)
    print("bench_http: targets %s  order %s  out %s" % (
        ", ".join("%s=%s (%s)" % (l, u, models[l]) for l, u in targets), ",".join(order), out_dir), flush=True)
    summary_path = os.path.join(out_dir, "summary.txt")
    new_file = not os.path.exists(summary_path)
    sf = open(summary_path, "a", encoding="utf-8")
    if new_file:
        sf.write(TABLE_HEAD + "\n")
    print(TABLE_HEAD)
    n_err = 0
    collected = []
    for w in workloads:
        for mt in mts:
            for c in concs:
                for rep, lab in enumerate(order, args.rep_offset):
                    name = "%s_rep%d_%s_c%d_m%d.json" % (lab, rep, w, c, mt)
                    path = os.path.join(out_dir, name)
                    if args.skip_done and os.path.exists(path):
                        try:
                            with open(path, encoding="utf-8") as f:
                                old = json.load(f)
                            if old.get("complete"):
                                print("skip (done) %s" % name)
                                collected.append(old)
                                continue
                        except ValueError:
                            pass
                    url = url_of[lab]
                    if args.neutral_header:
                        header = "bench %s rep%d %s c%d m%d" % (run_tag, rep, w, c, mt)
                    else:
                        header = "bench %s %s rep%d %s c%d m%d" % (run_tag, lab, rep, w, c, mt)
                    pcmd = card_procs_cmd(args.card_procs, [url])
                    procs_before = card_procs(pcmd) if pcmd else None
                    reqs = cell_requests(args, data, models[lab], w, c, mt, header)
                    rec = {"tool": TOOL_VERSION, "started_utc": utc_now(), "label": lab, "rep": rep, "url": url,
                           "model": models[lab], "workload": w, "workload_target_prompt_tokens": WORKLOADS[w][0],
                           "concurrency": c, "max_tokens": mt, "rounds": args.rounds, "run_tag": run_tag,
                           "note": args.note, "complete": False,
                           "request_fields": {k: v for k, v in reqs[0][0][0].items() if k != "messages"},
                           "client": {"python": sys.version.split()[0], "host": socket.gethostname()},
                           "metric_notes": METRIC_NOTES}
                    rec["gpu_before"] = gpu_sample(args.nvidia_smi, [url])
                    rows = run_pass(args, url, reqs)
                    rec["cold"] = {"summary": summarize(rows), "rows": slim(rows)}
                    rec["warm"] = None
                    if args.warm:
                        wrows = run_pass(args, url, reqs)
                        rec["warm"] = {"summary": summarize(wrows), "rows": slim(wrows)}
                    rec["gpu_after"] = gpu_sample(args.nvidia_smi, [url])
                    rec["card"] = card_status(pcmd, procs_before, card_procs(pcmd) if pcmd else None, server_pids)
                    rec["finished_utc"] = utc_now()
                    rec["complete"] = True
                    tmp = path + ".tmp"
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump(rec, f, ensure_ascii=False, indent=1)
                    os.replace(tmp, path)
                    for phase in ("cold", "warm"):
                        if rec[phase]:
                            s = rec[phase]["summary"]
                            n_err += s["errors"]
                            line = table_line(lab, rep, w, c, mt, phase, s, rec["card"]["status"])
                            print(line, flush=True)
                            sf.write(line + "\n")
                            sf.flush()
                    collected.append(rec)
    if len(set(order)) > 1:
        ab_lines = ab_table(collected, labels)
        for line in ab_lines:
            print(line)
            sf.write(line + "\n")
    sf.close()
    print("results: %s" % out_dir)
    return 0 if n_err == 0 else 1


def ab_table(recs, labels):
    """Survey table of the protocol D metric (docs/PROTOCOL.md: warm agg_decode_tps_excl_ttft).

    Per cell and label: median [min..max] over the repeats; the label with the highest median; and whether its
    range is above the range of every other label. Runs with errors in the warm pass, without a warm pass or
    on a shared card are left out (and counted). The claim verdict is tools/protocol/verdict.py."""
    cells, left_out = {}, {}
    for r in recs:
        key = (r["workload"], r["concurrency"], r["max_tokens"])
        s = (r.get("warm") or {}).get("summary") or {}
        v = s.get("agg_decode_tps_excl_ttft")
        if v is None or s.get("errors") or (r.get("card") or {}).get("status") == "shared":
            left_out[key] = left_out.get(key, 0) + 1
            continue
        cells.setdefault(key, {}).setdefault(r["label"], []).append(v)
    out = ["", "A/B (protocol D: warm agg_decode_tps_excl_ttft, median [min..max] of the repeats; "
               "claim verdict: tools/protocol/verdict.py):"]
    for key in sorted(set(cells) | set(left_out)):
        d = cells.get(key, {})
        parts = []
        for lab in labels:
            if lab in d:
                parts.append("%s %s [%s..%s] n=%d" % (lab, fmt(statistics.median(d[lab])), fmt(min(d[lab])),
                                                       fmt(max(d[lab])), len(d[lab])))
        tail = ""
        present = sorted(d, key=lambda l: -statistics.median(d[l]))
        if len(present) >= 2:
            top = present[0]
            above = all(min(d[top]) > max(d[l]) for l in present[1:])
            tail += "  higher=%s above_all_ranges=%s" % (top, above)
        if key in left_out:
            tail += "  left_out=%d" % left_out[key]
        out.append("%-9s c%-3d m%-4d %s%s" % (key[0], key[1], key[2], " | ".join(parts), tail))
    return out


if __name__ == "__main__":
    sys.exit(main())
