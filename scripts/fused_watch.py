#!/usr/bin/env python3
"""Light production check for the ink4060 server: read /api/status once and write a log line when a fallback
shows since the last call (fused coverage below the limit, fused rounds refused for KV blocks, paused streams,
host-mapped KV blocks, failed requests, a low memory clock under load, GPU memory of the server in shared system
memory above its expected value). It creates no load and restarts nothing. Run it from cron or a timer:

  */5 * * * * python3 /path/fused_watch.py --url http://127.0.0.1:18080 --dir ~/.ink4060-watch

Standard library only. State: <dir>/state.json. Log: <dir>/watch.log (one line per finding).

GPU values (all from /api/status; a server that does not report a value is not checked for it):
  - gpu_load_clock_mem_mhz / gpu_load_clock_sm_mhz / gpu_load_power_w: the reading that the server took right after
    its last request, with the GPU in its work state. MEM_CLOCK_LOW when the memory clock is below --min-mem-clock-mhz
    (work state with the +1200 MHz offset: 9951 MHz; without it: 8751 MHz. A driver reset removes the offset).
    The clocks of an idle GPU (405 / 810 MHz) say nothing, so the check uses only this reading.
  - gpu_process_dedicated_mib / gpu_process_shared_mib: memory of the server process in VRAM and in shared system
    memory. Shared holds the pinned host buffers by design (--shared-base-mib, about 952 MiB) and the RAM tier of
    the prefix cache (ram_used_bytes). SHARED_GPU_MEMORY_HIGH when Shared is more than --shared-slack-mib above
    that sum: WDDM can have moved VRAM of the server to system memory. Limit: a host-mapped KV tier and other
    pinned buffers that are not in ram_used_bytes are not subtracted; set --shared-base-mib for such a server.
  Both are levels: one line when the state starts and one when it ends. --heartbeat adds the values to each line.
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


def num(v):
    """A reported number; None when the server does not report it (missing, not a number, or the -1 marker)."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else None


def fmt(v):
    return "?" if v is None else ("%.0f" % v)


def gpu_values(st):
    """GPU values of /api/status; each one is None when it cannot be read."""
    g = {"mem": num(st.get("gpu_clock_mem_mhz")), "sm": num(st.get("gpu_clock_sm_mhz")), "power": num(st.get("gpu_power_w")),
         "load_samples": num(st.get("gpu_load_samples")), "load_mem": num(st.get("gpu_load_clock_mem_mhz")),
         "load_sm": num(st.get("gpu_load_clock_sm_mhz")), "load_power": num(st.get("gpu_load_power_w")),
         "dedicated": num(st.get("gpu_process_dedicated_mib")), "shared": num(st.get("gpu_process_shared_mib")),
         "phys_free": num(st.get("vram_physical_free_mib"))}
    ram = num(st.get("ram_used_bytes"))
    g["ram_tier"] = None if ram is None else ram / (1024.0 * 1024.0)
    return g


def mem_clock_low(g, limit):
    """True / False from the under-load reading of the server; None when there is no such reading or no check."""
    if limit <= 0 or not g["load_samples"] or not g["load_mem"]:
        return None
    return g["load_mem"] < limit


def shared_excess_mib(g, base_mib):
    """Shared GPU memory of the server above pinned base + RAM tier; None when it cannot be read."""
    if g["shared"] is None or g["ram_tier"] is None:
        return None
    return g["shared"] - base_mib - g["ram_tier"]


def gpu_line(g, excess):
    return ("gpu now mem_clk=%s sm_clk=%s power=%sW | under load (%s readings) mem_clk=%s sm_clk=%s power=%sW | "
            "dedicated=%s shared=%s (excess %s) physical_free=%s MiB"
            % (fmt(g["mem"]), fmt(g["sm"]), fmt(g["power"]), fmt(g["load_samples"]), fmt(g["load_mem"]), fmt(g["load_sm"]),
               fmt(g["load_power"]), fmt(g["dedicated"]), fmt(g["shared"]), fmt(excess), fmt(g["phys_free"])))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--dir", default=os.path.expanduser("~/.ink4060-watch"))
    ap.add_argument("--min-coverage", type=float, default=0.95)
    ap.add_argument("--min-tokens", type=int, default=200, help="smallest window (multi-stream decode tokens) for the coverage check")
    ap.add_argument("--api-key", default=os.environ.get("INK4060_API_KEY"))
    ap.add_argument("--max-log-kb", type=int, default=1024, help="rotate watch.log (to watch.log.1) above this size")
    ap.add_argument("--heartbeat", action="store_true", help="also write a line when there is no finding")
    ap.add_argument("--min-mem-clock-mhz", type=float, default=9900.0,
                    help="smallest memory clock of the under-load reading (0 = no check)")
    ap.add_argument("--shared-base-mib", type=float, default=952.0,
                    help="shared GPU memory of the server with an empty RAM tier (pinned host buffers)")
    ap.add_argument("--shared-slack-mib", type=float, default=96.0,
                    help="shared GPU memory above base + RAM tier that is not a finding (-1 = no check)")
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
    gpu = gpu_values(st)
    cur["gpu_load_samples"] = gpu["load_samples"]
    try:
        mreq = urllib.request.Request(args.url.rstrip("/") + "/metrics",
                                      headers=({"Authorization": "Bearer " + args.api_key} if args.api_key else {}))
        for line in urllib.request.urlopen(mreq, timeout=10).read().decode("utf-8", "replace").splitlines():
            if line.startswith("ink4060_kv_host_blocks_total "):
                cur["kv_host_blocks"] = int(float(line.split()[1]))
    except Exception:
        pass
    prev = rj(state_p)
    # Levels of the GPU checks: None = not known (no reading); the last known level stays until a new reading.
    mem_low = mem_clock_low(gpu, args.min_mem_clock_mhz)
    sh_excess = shared_excess_mib(gpu, args.shared_base_mib)
    sh_high = None if (sh_excess is None or args.shared_slack_mib < 0) else (sh_excess > args.shared_slack_mib)
    restarted = prev is not None and any(
        cur.get(k) is not None and prev.get(k) is not None and cur[k] < prev[k] for k in keys + ["failed_requests"])
    if prev is None or restarted or prev.get("unreachable"):
        was_mem_low = was_sh_high = None      # a new server: the levels start again
    else:
        was_mem_low, was_sh_high = prev.get("mem_clock_low"), prev.get("shared_high")
    cur["mem_clock_low"] = was_mem_low if mem_low is None else mem_low
    cur["shared_high"] = was_sh_high if sh_high is None else sh_high
    wj(state_p, dict(cur, t=stamp))
    if mem_low and not was_mem_low:
        log("MEM_CLOCK_LOW %d MHz at SM clock %s MHz under load (limit %d: the memory clock offset is not active)"
            % (gpu["load_mem"], fmt(gpu["load_sm"]), args.min_mem_clock_mhz))
    elif mem_low is False and was_mem_low:
        log("MEM_CLOCK_OK %d MHz under load" % gpu["load_mem"])
    if sh_high and not was_sh_high:
        log("SHARED_GPU_MEMORY_HIGH shared %.0f MiB = %.0f above pinned base %.0f + RAM tier %.0f MiB (dedicated %s MiB, "
            "physical free %s MiB): VRAM of the server can be in system memory"
            % (gpu["shared"], sh_excess, args.shared_base_mib, gpu["ram_tier"], fmt(gpu["dedicated"]), fmt(gpu["phys_free"])))
    elif sh_high is False and was_sh_high:
        log("SHARED_GPU_MEMORY_OK shared %.0f MiB (%.0f above base + RAM tier)" % (gpu["shared"], sh_excess))
    # A level, not a delta: one line when the value is first seen or changes (a change needs a server restart, so
    # this check comes before the START / RESTART returns).
    if cur.get("kv_host_blocks") and cur["kv_host_blocks"] != (prev or {}).get("kv_host_blocks"):
        log("HOST_KV_BLOCKS %s (a host-mapped KV tier is configured: the fast global attention kernels are off)" % cur["kv_host_blocks"])
    if prev is None or prev.get("unreachable"):
        if args.heartbeat:
            log("START counters=%s %s" % (json.dumps(cur, sort_keys=True), gpu_line(gpu, sh_excess)))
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
        log("OK fused %s single %s %s" % (fu, si, gpu_line(gpu, sh_excess)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
