#!/usr/bin/env python3
"""Light production check for the ink4060 server: read /api/status once and write a log line when a fallback
shows since the last call (fused coverage below the limit, fused rounds refused for KV blocks, paused streams,
host-mapped KV blocks, failed requests). It creates no load and restarts nothing. Run it from cron or a timer:

  */5 * * * * python3 /path/fused_watch.py --url http://127.0.0.1:18080 --dir ~/.ink4060-watch

Standard library only. State: <dir>/state.json. Log: <dir>/watch.log (one line per finding).
"""
import argparse, json, os, sys, time, urllib.request


def rj(p):
    """State of the last call; None when there is none or the file is damaged (the next write repairs it)."""
    try:
        with open(p) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def wj(p, obj):
    with open(p + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(p + ".tmp", p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--dir", default=os.path.expanduser("~/.ink4060-watch"))
    ap.add_argument("--min-coverage", type=float, default=0.95)
    ap.add_argument("--min-tokens", type=int, default=200, help="smallest window (multi-stream decode tokens) for the coverage check")
    ap.add_argument("--api-key", default=os.environ.get("INK4060_API_KEY"))
    ap.add_argument("--max-log-kb", type=int, default=1024, help="rotate watch.log (to watch.log.1) above this size")
    ap.add_argument("--heartbeat", action="store_true", help="also write a line when there is no finding")
    args = ap.parse_args(argv)
    os.makedirs(args.dir, exist_ok=True)
    state_p, log_p = os.path.join(args.dir, "state.json"), os.path.join(args.dir, "watch.log")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def log(msg):
        with open(log_p, "a") as f:
            f.write("%s %s\n" % (stamp, msg))

    try:
        req = urllib.request.Request(args.url.rstrip("/") + "/api/status",
                                     headers=({"Authorization": "Bearer " + args.api_key} if args.api_key else {}))
        st = json.loads(urllib.request.urlopen(req, timeout=10).read().decode("utf-8", "replace"))
    except Exception as e:
        prev = rj(state_p) or {}
        if not prev.get("unreachable"):
            log("UNREACHABLE %r" % (e,))
        prev["unreachable"] = True
        wj(state_p, prev)
        return 0
    sc = st.get("sched", {})
    keys = ["multi_decode_tokens_fused", "multi_decode_tokens_single", "rr_reason_blocks", "rr_reason_width",
            "rr_reason_ineligible", "victim_pauses", "single_decode_steps", "fused4_rounds", "iterations",
            "jobs_no_fused"]
    cur = {k: sc.get(k) for k in keys}
    cur["failed_requests"] = st.get("failed_requests")
    cur["kv_host_blocks"] = None
    try:
        mreq = urllib.request.Request(args.url.rstrip("/") + "/metrics",
                                      headers=({"Authorization": "Bearer " + args.api_key} if args.api_key else {}))
        for line in urllib.request.urlopen(mreq, timeout=10).read().decode("utf-8", "replace").splitlines():
            if line.startswith("ink4060_kv_host_blocks_total "):
                cur["kv_host_blocks"] = int(float(line.split()[1]))
    except Exception:
        pass
    prev = rj(state_p)
    wj(state_p, dict(cur, t=stamp))
    # A level, not a delta: one line when the value is first seen or changes (a change needs a server restart, so
    # this check comes before the START / RESTART returns).
    if cur.get("kv_host_blocks") and cur["kv_host_blocks"] != (prev or {}).get("kv_host_blocks"):
        log("HOST_KV_BLOCKS %s (a host-mapped KV tier is configured: the fast global attention kernels are off)" % cur["kv_host_blocks"])
    if prev is None or prev.get("unreachable"):
        if args.heartbeat:
            log("START counters=%s" % json.dumps(cur, sort_keys=True))
        return 0
    back = [k for k in keys + ["failed_requests"] if cur.get(k) is not None and prev.get(k) is not None and cur[k] < prev[k]]
    if back:
        log("RESTART server counters went back (%s %s -> %s)" % (back[0], prev[back[0]], cur[back[0]]))
        return 0

    def d(k):
        return (cur[k] - prev[k]) if (cur.get(k) is not None and prev.get(k) is not None) else None

    finds = []
    fu, si = d("multi_decode_tokens_fused"), d("multi_decode_tokens_single")
    if fu is not None and si is not None and fu + si >= args.min_tokens:
        cov = fu / (fu + si)
        if cov < args.min_coverage:
            finds.append("LOW_FUSED_COVERAGE %.3f (fused %d, single %d tokens)" % (cov, fu, si))
    for k, name in (("rr_reason_blocks", "FUSED_REFUSED_FOR_BLOCKS"), ("victim_pauses", "STREAM_PAUSED_FOR_BLOCKS"),
                    ("rr_reason_width", "MORE_STREAMS_THAN_FUSED_WIDTH"), ("failed_requests", "FAILED_REQUESTS"),
                    ("jobs_no_fused", "JOBS_WITHOUT_FUSED_ROUNDS")):
        v = d(k)
        if v:
            finds.append("%s +%d" % (name, v))
    if os.path.exists(log_p) and os.path.getsize(log_p) > args.max_log_kb * 1024:   # keep one old file
        os.replace(log_p, log_p + ".1")
    for f in finds:
        log(f)
    if not finds and args.heartbeat:
        log("OK fused %s single %s" % (fu, si))
    return 0


if __name__ == "__main__":
    sys.exit(main())
