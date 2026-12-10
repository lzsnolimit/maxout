#!/usr/bin/env python3
"""Session cell: N coding-agent conversations at the same time against one OpenAI-compatible server
(docs/PROTOCOL.md; workload definition of 2026-12-10: 10 to 16 streams, large context, warm turns).

Each stream has its own conversation that grows turn by turn, in the pattern of the pi sessions of
baselines/data/pisub.json:
  turn 0: a long first context (the agent prompt of bench_http.py: system text, a session transcript of one
          pisub chain and a file read; workload agent16k or agent64k, stream i takes prompt number i);
  turn t > 0: the messages of turn t - 1, the answer of turn t - 1 (assistant; its content, or its reasoning
          text when the content is empty), and a new user message with a tool result of about --add-tokens
          tokens (text of the tool results and user turns of all pisub chains, a fixed window per stream and turn).
A stream sends turn t + 1 when turn t has finished (closed loop, no think time). Every engine gets the same plan:
the same first contexts, the same added texts, and max_tokens of turn t = --new-tokens[t % len] with ignore_eos,
so that every engine generates the same number of tokens. Only OpenAI fields are sent (plus ignore_eos, as the
protocol cells do); no engine-specific field.

Metrics, per turn class (first = turn 0, warm = turns 1..T-1):
  ttft_s p50 / p95 (request send -> first chunk with text; holds queueing and prefill);
  decode_window_tps: tokens of all streams inside the common window of each turn index (latest first chunk ..
          earliest finish of that turn over the streams, bench_http.all_streams_window), summed over the turn
          indices of the class, divided by the summed window length; windows that do not exist are counted;
  per_stream_decode_tps p50 (per request: (tokens - 1) / (finish - first chunk));
  prompt_tokens and cached_tokens (usage) in all;
and for the whole run: session_s (first send .. last end), generated tokens / session_s, errors, and the card
process record of bench_http.py version 2 ("card": exclusive | shared | unverified | off).

  python3 agent_session.py --url http://127.0.0.1:8000 --label own --out-dir DIR [--streams 16]
      [--first agent16k,agent64k] [--turns 5] [--new-tokens 256,128] [--add-tokens 1500]
      [--client-sampling | --temperature 0] [--server-pids PID] [--run-tag T] [--dry-run]

Standard library only (and baselines/bench_http.py for the prompts, the streaming client and the card record).
"""
import argparse
import json
import os
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "baselines"))
import bench_http as bh  # noqa: E402

TOOL_VERSION = "agent_session 1"


def tool_pool(data):
    """The text of all tool results and user turns of the pisub chains (in chain order), one string."""
    parts = []
    for ch in data.chains:
        for m in ch["messages"]:
            if m.get("role") in ("tool", "user"):
                t = bh.flat_content(m.get("content")).strip()
                if t:
                    parts.append(t)
    return "\n\n".join(parts)


def added_text(pool, stream, turn, chars):
    """The new tool result of turn `turn` of `stream` (deterministic; the same for every engine)."""
    start = (stream * 104729 + turn * 7919 * 13) % max(1, len(pool))
    return "[tool result]\n" + bh.window(pool, start, chars)


def plan(args, data):
    """First messages and max_tokens schedule of each stream."""
    firsts = [w.strip() for w in args.first.split(",") if w.strip()]
    news = [int(x) for x in args.new_tokens.split(",") if x.strip()]
    streams = []
    for i in range(args.streams):
        wl = firsts[i % len(firsts)]
        msgs = bh.with_header(bh.build_prompt(data, wl, i, args.chars_per_token),
                              "[session %s s%d %s]" % (args.run_tag, i, wl))
        streams.append({"stream": i, "first": wl, "messages": msgs,
                        "max_tokens": [news[t % len(news)] for t in range(args.turns)]})
    return streams


def request_body(args, model, messages, max_tokens):
    body = {"model": model, "messages": messages, "stream": True, "max_tokens": max_tokens,
            "stream_options": {"include_usage": True}}
    if not args.client_sampling:
        body["temperature"] = args.temperature
        body["seed"] = args.seed
    if not args.no_ignore_eos:
        body["ignore_eos"] = True
    return body


def answer_text(row):
    """The assistant message of the next turn: the content, or the reasoning text when the content is empty."""
    return row.get("_content") or row.get("_reasoning") or ""


def stream_chat_text(url, api_key, body, timeout, t0):
    """One streaming request: the row of bench_http.stream_chat (same fields, same rules) plus the full content
    and reasoning text of the answer (_content, _reasoning), which the next turn needs."""
    scheme, host, port, prefix = bh.parse_base(url)
    row = {"error": None, "finish_reason": None, "t_finish": None, "usage": None, "chunk_t": [], "chunk_kinds": {},
           "content_chars": 0, "reasoning_chars": 0, "text_head": "", "_content": "", "_reasoning": ""}
    cont, reas = [], []
    cls = bh.http.client.HTTPSConnection if scheme == "https" else bh.http.client.HTTPConnection
    conn = cls(host, port, timeout=timeout)
    row["t_send"] = time.monotonic() - t0
    try:
        conn.request("POST", prefix + "/v1/chat/completions", json.dumps(body).encode("utf-8"), bh.api_headers(api_key))
        resp = conn.getresponse()
        if resp.status != 200:
            row["error"] = "HTTP %d: %s" % (resp.status, resp.read(400).decode("utf-8", "replace"))
            return row
        while True:
            raw = resp.readline()
            if not raw:
                break
            now = time.monotonic() - t0
            raw = raw.strip()
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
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
                        cont.append(c)
                        row["content_chars"] += len(c)
                    if rc:
                        reas.append(rc)
                        row["reasoning_chars"] += len(rc)
                if ch.get("finish_reason"):
                    row["finish_reason"] = ch["finish_reason"]
                    if row["t_finish"] is None:
                        row["t_finish"] = now
            if ev.get("usage"):
                row["usage"] = ev["usage"]
        if row["error"] is None and not row["finish_reason"]:
            row["error"] = "stream ended without finish_reason"
    except (OSError, bh.http.client.HTTPException, socket.timeout) as e:
        row["error"] = "%s: %s" % (type(e).__name__, e)
    finally:
        row["t_end"] = time.monotonic() - t0
        conn.close()
        row["_content"], row["_reasoning"] = "".join(cont), "".join(reas)
        row["text_head"] = (row["_reasoning"] + "|" + row["_content"])[:200]
    return row


def run_session(args, model, streams, t0=None, chat=None):
    """All streams at the same time; returns the request rows (finalized, sorted by send time)."""
    chat = chat or stream_chat_text
    t0 = time.monotonic() if t0 is None else t0
    pool = tool_pool(args.data)
    add_chars = int(args.add_tokens * args.chars_per_token)
    rows, lock = [], threading.Lock()
    barrier = threading.Barrier(len(streams))

    def worker(st):
        msgs = [dict(m) for m in st["messages"]]
        barrier.wait()
        for t, mt in enumerate(st["max_tokens"]):
            body = request_body(args, model, msgs, mt)
            r = chat(args.url, args.api_key, body, args.timeout, t0)
            r["stream"], r["turn"], r["max_tokens"] = st["stream"], t, mt
            r["prompt_chars"] = sum(len(m["content"]) for m in msgs)
            bh.finalize(r)
            with lock:
                rows.append(r)
            if r["error"]:
                break   # the conversation can not go on without its answer
            msgs = msgs + [{"role": "assistant", "content": answer_text(r)},
                           {"role": "user", "content": added_text(pool, st["stream"], t + 1, add_chars)}]

    th = [threading.Thread(target=worker, args=(st,), daemon=True) for st in streams]
    for x in th:
        x.start()
    for x in th:
        x.join()
    rows.sort(key=lambda r: (r["t_send"], r["stream"]))
    return rows


def class_summary(rows, turns):
    """Metrics of one turn class (rows of the turn indices `turns`)."""
    sel = [r for r in rows if r["turn"] in turns]
    ok = [r for r in sel if not r["error"]]
    wins, tok, sec, missing = [], 0.0, 0.0, 0
    for t in sorted(turns):
        w = bh.all_streams_window([dict(r, stream=r["stream"]) for r in sel if r["turn"] == t])
        wins.append(dict(w, turn=t))
        if w["tps"] is not None:
            tok += w["tokens"]
            sec += w["s"]
        else:
            missing += 1
    return {"requests": len(sel), "errors": len(sel) - len(ok),
            "ttft_s": bh.dist([r["ttft_s"] for r in ok]),
            "decode_window_tps": (tok / sec) if sec > 0 else None, "decode_window_s": sec,
            "turns_without_window": missing, "windows": wins,
            "per_stream_decode_tps": bh.dist([r["decode_tps_to_finish"] for r in ok]),
            "generated_tokens": sum(r["tokens"] or 0 for r in ok),
            "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in ok) if all(r["prompt_tokens"] is not None for r in ok) else None,
            "cached_tokens": sum(r["cached_tokens"] or 0 for r in ok)}


def summarize(rows, n_turns):
    ok = [r for r in rows if not r["error"]]
    t_first = min((r["t_send"] for r in rows), default=0.0)
    t_last = max((r["t_end"] for r in rows), default=0.0)
    span = t_last - t_first
    gen = sum(r["tokens"] or 0 for r in ok)
    return {"requests": len(rows), "errors": len(rows) - len(ok), "session_s": span, "generated_tokens": gen,
            "generated_tps": (gen / span) if span > 0 else None,
            "first": class_summary(rows, {0}), "warm": class_summary(rows, set(range(1, n_turns)))}


def slim(rows):
    keep = ("stream", "turn", "max_tokens", "error", "finish_reason", "t_send", "t_first", "t_stop", "t_end",
            "ttft_s", "tokens", "token_source", "prompt_tokens", "cached_tokens", "prompt_chars", "stream_chunks",
            "decode_tps_to_finish", "text_head")
    out = []
    for r in rows:
        x = {k: r.get(k) for k in keep}
        x["chunk_t"] = [round(t, 4) for t in r["chunk_t"]]
        out.append(x)
    return out


def line(label, s):
    f, w = s["first"], s["warm"]

    def g(v, nd=2):
        return "-" if v is None else ("%.*f" % (nd, v))
    return ("%s: session %s s, generated %d tokens, %s tokens/s, errors %d | first: TTFT p50 %s p95 %s s, window %s tokens/s | "
            "warm: TTFT p50 %s p95 %s s, window %s tokens/s (%d turns without window), cached %d of %s prompt tokens" % (
                label, g(s["session_s"], 1), s["generated_tokens"], g(s["generated_tps"], 1), s["errors"],
                g(f["ttft_s"]["p50"]), g(f["ttft_s"]["p95"]), g(f["decode_window_tps"], 1), g(w["ttft_s"]["p50"]),
                g(w["ttft_s"]["p95"]), g(w["decode_window_tps"], 1), w["turns_without_window"], w["cached_tokens"],
                w["prompt_tokens"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--label", default="engine")
    ap.add_argument("--model", default="", help="model id (default: first id of GET /v1/models)")
    ap.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY", ""))
    ap.add_argument("--streams", type=int, default=16)
    ap.add_argument("--first", default="agent16k,agent64k",
                    help="first-context workloads of bench_http.py, cycled over the streams (default: half 16K, half 64K)")
    ap.add_argument("--turns", type=int, default=5, help="turns per stream (the first turn counts)")
    ap.add_argument("--new-tokens", default="256,128", help="max_tokens of turn t = list[t %% len]")
    ap.add_argument("--add-tokens", type=int, default=1500, help="size of the tool result added in each later turn")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--client-sampling", action="store_true",
                    help="leave the temperature and seed fields out (the client setting of pi: server default)")
    ap.add_argument("--no-ignore-eos", action="store_true", help="do not send ignore_eos (the token counts can differ)")
    ap.add_argument("--chars-per-token", type=float, default=3.6)
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.dirname(HERE)), "baselines", "data"))
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--run-tag", default="", help="text in the unique header (default: start time)")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--server-pids", default="")
    ap.add_argument("--card-procs", default="auto", help="as bench_http.py: auto | off | a command")
    ap.add_argument("--nvidia-smi", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--dry-run", action="store_true", help="print the plan (prompt sizes, turns) and exit")
    args = ap.parse_args(argv)
    if args.streams < 1 or args.turns < 1 or args.add_tokens < 1:
        ap.error("--streams, --turns and --add-tokens must be >= 1")
    try:
        news = [int(x) for x in args.new_tokens.split(",") if x.strip()]
        server_pids = [int(x) for x in args.server_pids.split(",") if x.strip()]
    except ValueError:
        ap.error("--new-tokens and --server-pids must be comma lists of integers")
    if not news or min(news) < 1:
        ap.error("--new-tokens needs positive values")
    firsts = [w.strip() for w in args.first.split(",") if w.strip()]
    bad = [w for w in firsts if w not in bh.WORKLOADS]
    if bad or not firsts:
        ap.error("--first: unknown workloads %s" % bad)
    args.run_tag = args.run_tag or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    args.data = bh.Data(args.data_dir)
    streams = plan(args, args.data)
    if args.dry_run:
        for st in streams:
            print("stream %d: first %s, %d chars, max_tokens %s, added %d tokens per later turn" % (
                st["stream"], st["first"], sum(len(m["content"]) for m in st["messages"]), st["max_tokens"], args.add_tokens))
        return 0
    model = args.model or bh.detect_model(args.url, args.api_key)
    out_dir = args.out_dir or os.path.join(os.getcwd(), "agent_session_" + args.run_tag)
    os.makedirs(out_dir, exist_ok=True)
    pcmd = bh.card_procs_cmd(args.card_procs, [args.url])
    before = bh.card_procs(pcmd) if pcmd else None
    rec = {"tool": TOOL_VERSION, "bench_tool": bh.TOOL_VERSION, "started_utc": bh.utc_now(), "label": args.label,
           "url": args.url, "model": model, "run_tag": args.run_tag, "note": args.note, "complete": False,
           "settings": {k: getattr(args, k) for k in ("streams", "first", "turns", "new_tokens", "add_tokens", "temperature",
                                                      "seed", "client_sampling", "no_ignore_eos", "chars_per_token")},
           "request_fields": {k: v for k, v in request_body(args, model, [], streams[0]["max_tokens"][0]).items() if k != "messages"},
           "client": {"python": sys.version.split()[0], "host": socket.gethostname()}}
    rec["gpu_before"] = bh.gpu_sample(args.nvidia_smi, [args.url])
    rows = run_session(args, model, streams)
    rec["summary"] = summarize(rows, args.turns)
    rec["rows"] = slim(rows)
    rec["gpu_after"] = bh.gpu_sample(args.nvidia_smi, [args.url])
    rec["card"] = bh.card_status(pcmd, before, bh.card_procs(pcmd) if pcmd else None, server_pids)
    rec["finished_utc"] = bh.utc_now()
    rec["complete"] = True
    path = os.path.join(out_dir, "session_%s.json" % args.label)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)
    print(line(args.label, rec["summary"]) + " | card %s" % rec["card"]["status"])
    print("result: %s" % path)
    return 0 if rec["summary"]["errors"] == 0 else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
