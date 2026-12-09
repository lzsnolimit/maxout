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
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse

TOOL_VERSION = "bench_http 1"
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
    row = {"error": None, "finish_reason": None, "usage": None, "chunk_t": [], "chunk_kinds": {},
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
            if ev.get("usage"):
                row["usage"] = ev["usage"]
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
    return s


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
}


# ---------------------------------------------------------------------------
# GPU sample
# ---------------------------------------------------------------------------

def gpu_sample(mode, urls):
    if mode == "off":
        return None
    local = all(parse_base(u)[1] in ("127.0.0.1", "localhost", "::1", "0.0.0.0") for u in urls)
    if mode == "auto" and not local:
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
            "tpot_ms", "prefill_est_tps", "content_chars", "reasoning_chars", "text_head")
    return [{k: r.get(k) for k in keep} for r in rows]


def fmt(v, nd=1):
    return "-" if v is None else "%.*f" % (nd, v)


TABLE_HEAD = ("%-10s %-4s %-9s %4s %4s %-5s %4s %8s %8s %7s %7s %8s %9s %9s %9s %6s %s" % (
    "label", "rep", "workload", "C", "max", "pass", "err", "TTFT50", "TTFT95", "ITL50", "ITL95", "dec/s50",
    "agg+ttft", "agg-ttft", "pf_est50", "ptok", "tok_src"))


def table_line(label, rep, workload, conc, mt, phase, s):
    return "%-10s %-4d %-9s %4d %4d %-5s %4d %8s %8s %7s %7s %8s %9s %9s %9s %6s %s" % (
        label[:10], rep, workload, conc, mt, phase, s["errors"], fmt(s["ttft_ms"]["p50"], 0),
        fmt(s["ttft_ms"]["p95"], 0), fmt(s["itl_chunk_ms"]["p50"], 2), fmt(s["itl_chunk_ms"]["p95"], 2),
        fmt(s["per_stream_decode_tps"]["p50"]), fmt(s.get("agg_output_tps_incl_ttft")),
        fmt(s.get("agg_decode_tps_excl_ttft")), fmt(s["prefill_est_tps"]["p50"], 0),
        fmt(s["prompt_tokens"]["p50"], 0), ",".join(s["token_source"]))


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
    ap.add_argument("--list-workloads", action="store_true", help="print the prompt sizes and exit")
    args = ap.parse_args(argv)
    try:
        args.extra_body = json.loads(args.extra_body)
        assert isinstance(args.extra_body, dict)
    except (ValueError, AssertionError):
        ap.error("--extra-body must be a JSON object")
    if args.rounds < 1:
        ap.error("--rounds must be >= 1")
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
                for rep, lab in enumerate(order):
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
                    header = "bench %s %s rep%d %s c%d m%d" % (run_tag, lab, rep, w, c, mt)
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
                            line = table_line(lab, rep, w, c, mt, phase, s)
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
    """Per cell and label: median over repeats of agg output tok/s (cold); and whether the ranges overlap."""
    cells = {}
    for r in recs:
        key = (r["workload"], r["concurrency"], r["max_tokens"])
        v = r["cold"]["summary"].get("agg_output_tps_incl_ttft")
        if v is not None:
            cells.setdefault(key, {}).setdefault(r["label"], []).append(v)
    out = ["", "A/B (cold agg_output_tps_incl_ttft, median of repeats [min..max]):"]
    for key in sorted(cells):
        d = cells[key]
        parts = []
        for lab in labels:
            if lab in d:
                parts.append("%s %s [%s..%s] n=%d" % (lab, fmt(statistics.median(d[lab])), fmt(min(d[lab])),
                                                       fmt(max(d[lab])), len(d[lab])))
        sep = ""
        present = [l for l in labels if l in d]
        if len(present) >= 2:
            a, b = d[present[0]], d[present[1]]
            sep = "  non_overlap=%s" % (min(b) > max(a) or max(b) < min(a))
        out.append("%-9s c%-3d m%-4d %s%s" % (key[0], key[1], key[2], " | ".join(parts), sep))
    return out


if __name__ == "__main__":
    sys.exit(main())
