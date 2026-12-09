#!/usr/bin/env python3
"""Claim runs of docs/PROTOCOL.md section 3: interleaved repeats of two or more engines, one engine on the card
at a time. Standard library only.

The order of the slots is a rotation: repeat r runs the targets in the given order when r is even and in the
reverse order when r is odd. For two targets and 3 repeats this is A B B A A B. In each slot the runner:

  1. lists the compute processes on the card (when the check is on) and refuses to start when the card is not
     empty (one engine at a time);
  2. runs the start command of the target (it must return 0 when the server answers), then waits until
     GET url+health answers 200;
  3. runs baselines/bench_http.py once per cell, with --rep-offset K (K = repeat index of this target), the
     same --run-tag for all slots, --neutral-header (the same prompt text for every engine in repeat K),
     --skip-done and the server process ids from the pid file of the target;
  4. runs the stop command.

File names hold the label and the repeat index (LABEL_repK_WORKLOAD_cC_mM.json), so nothing is overwritten. A
slot whose cell files are all complete is skipped without a server start: run the same command again after a
stop. At the end the verdict (verdict.py, metric d_warm, and d_all_cold) goes to verdict.txt.

Config (JSON file):
  {"out_dir": "/path/claim1", "run_tag": "claim1", "repeats": 3,
   "workloads": ["chat", "agent16k", "agent64k"], "concurrency": [8, 16], "max_tokens": 256,
   "bench_args": ["--warm", "--ignore-eos"], "cell_timeout_s": 3600, "start_timeout_s": 2700,
   "health_timeout_s": 600, "card_procs": "auto", "own": "mx",
   "targets": [{"label": "mx", "url": "http://127.0.0.1:8080", "health": "/health",
                "start": ["bash", "start_mx.sh"], "stop": ["bash", "stop_mx.sh"], "pid_file": "/run/mx.pid"},
               {"label": "vllm-dspark", "url": "http://127.0.0.1:8000", "start": [...], "stop": [...],
                "pid_file": "/content/baseline-runs/servers/vllm.pid"}]}

  python3 claim_run.py --config claim.json [--dry-run]
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verdict  # noqa: E402

BENCH = os.path.normpath(os.path.join(HERE, "..", "..", "baselines", "bench_http.py"))
sys.path.insert(0, os.path.dirname(BENCH))
import bench_http  # noqa: E402

DEFAULTS = {"repeats": 3, "workloads": ["chat", "agent16k", "agent64k"], "concurrency": [8, 16],
            "max_tokens": 256, "bench_args": ["--warm", "--ignore-eos"], "cell_timeout_s": 3600,
            "start_timeout_s": 2700, "health_timeout_s": 600, "stop_timeout_s": 300, "card_procs": "auto",
            "own": "", "python": sys.executable, "health_poll_s": 2.0}


def schedule(labels, repeats):
    """[(label, repeat index)] in rotation order: forward on even repeats, reversed on odd ones."""
    out, seen = [], {}
    for r in range(repeats):
        for lab in (labels if r % 2 == 0 else list(reversed(labels))):
            out.append((lab, seen.get(lab, 0)))
            seen[lab] = seen.get(lab, 0) + 1
    return out


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    for k, v in DEFAULTS.items():
        cfg.setdefault(k, v)
    tg = cfg.get("targets") or []
    labels = [t.get("label") for t in tg]
    if len(tg) < 2 or None in labels or len(set(labels)) != len(labels):
        raise SystemExit("config: two or more targets with unique labels are needed")
    for t in tg:
        for k in ("url", "start", "stop"):
            if not t.get(k):
                raise SystemExit("config: target %s has no %s" % (t["label"], k))
        bench_http.parse_base(t["url"])
        t.setdefault("health", "/v1/models")
    if not cfg.get("out_dir") or not cfg.get("run_tag"):
        raise SystemExit("config: out_dir and run_tag are needed")
    if cfg["repeats"] < 1:
        raise SystemExit("config: repeats must be >= 1")
    return cfg


def cell_files(cfg, label, k):
    return [os.path.join(cfg["out_dir"], "%s_rep%d_%s_c%d_m%d.json" % (label, k, w, c, cfg["max_tokens"]))
            for w in cfg["workloads"] for c in cfg["concurrency"]]


def complete(path):
    try:
        with open(path, encoding="utf-8") as f:
            return bool(json.load(f).get("complete"))
    except (OSError, ValueError):
        return False


def as_argv(cmd):
    return shlex.split(cmd) if isinstance(cmd, str) else list(cmd)


def run_cmd(cmd, timeout, log_f):
    """Run cmd; output into the log file. Returns the exit code (124 on timeout, 127 when it cannot start)."""
    try:
        return subprocess.run(as_argv(cmd), stdout=log_f, stderr=subprocess.STDOUT, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        return 124
    except OSError as e:
        log_f.write("cannot run %s: %s\n" % (cmd, e))
        return 127


def healthy(url, path, timeout_s, poll_s):
    t0 = time.monotonic()
    while True:
        try:
            with urllib.request.urlopen(url.rstrip("/") + path, timeout=10):
                return True  # urlopen raises on a status other than 2xx
        except (OSError, urllib.error.URLError, ValueError):
            pass
        if time.monotonic() - t0 >= timeout_s:
            return False
        time.sleep(poll_s)


def read_pids(path):
    if not path:
        return []
    try:
        with open(path, encoding="utf-8") as f:
            return [int(x) for x in f.read().split() if x.isdigit()]
    except OSError:
        return []


class Runner:
    def __init__(self, cfg, log=print):
        self.cfg = cfg
        self.log_lines = log
        os.makedirs(cfg["out_dir"], exist_ok=True)
        self.claim_log = os.path.join(cfg["out_dir"], "claim.log")

    def note(self, text):
        line = "%s %s" % (bench_http.utc_now(), text)
        self.log_lines(line)
        with open(self.claim_log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def card_busy(self, url):
        """The compute processes on the card before a start ([] when the check is off or the list fails)."""
        cmd = bench_http.card_procs_cmd(self.cfg["card_procs"], [url])
        if not cmd:
            return []
        res = bench_http.card_procs(cmd)
        if res["error"]:
            self.note("card check failed (%s); go on, the cells will be marked unverified" % res["error"])
            return []
        return [p["pid"] for p in res["procs"]]

    def bench_cmd(self, t, k, w, c, pids):
        cfg = self.cfg
        cmd = [cfg["python"], BENCH, "--targets", "%s=%s" % (t["label"], t["url"]), "--workloads", w,
               "--concurrency", str(c), "--max-tokens", str(cfg["max_tokens"]), "--rep-offset", str(k),
               "--run-tag", cfg["run_tag"], "--neutral-header", "--skip-done", "--out-dir", cfg["out_dir"],
               "--card-procs", cfg["card_procs"],
               "--note", "claim run %s; %s repeat %d" % (cfg["run_tag"], t["label"], k)]
        if pids:
            cmd += ["--server-pids", ",".join(str(p) for p in pids)]
        return cmd + list(cfg["bench_args"])

    def slot(self, t, k):
        cfg = self.cfg
        files = cell_files(cfg, t["label"], k)
        if all(complete(p) for p in files):
            self.note("%s rep%d: all %d cells complete; skip" % (t["label"], k, len(files)))
            return 0
        busy = self.card_busy(t["url"])
        if busy:
            self.note("%s rep%d: CARD_NOT_EMPTY before start (pids %s); stop" % (t["label"], k, busy))
            return 3
        slog = open(os.path.join(cfg["out_dir"], "server_%s_rep%d.log" % (t["label"], k)), "a", encoding="utf-8")
        try:
            rc = run_cmd(t["start"], cfg["start_timeout_s"], slog)
            if rc != 0 or not healthy(t["url"], t["health"], cfg["health_timeout_s"], cfg["health_poll_s"]):
                self.note("%s rep%d: START_FAILED (rc %d)" % (t["label"], k, rc))
                run_cmd(t["stop"], cfg["stop_timeout_s"], slog)
                return 1
            pids = read_pids(t.get("pid_file"))
            self.note("%s rep%d: server up, pids %s" % (t["label"], k, pids or "unknown"))
            bad = 0
            with open(os.path.join(cfg["out_dir"], "bench.log"), "a", encoding="utf-8") as blog:
                for w in cfg["workloads"]:
                    for c in cfg["concurrency"]:
                        t0 = time.monotonic()
                        rc = run_cmd(self.bench_cmd(t, k, w, c, pids), cfg["cell_timeout_s"], blog)
                        status = "ok" if rc == 0 else ("TIMEOUT" if rc == 124 else "rc=%d" % rc)
                        bad += rc != 0
                        self.note("%s rep%d %s c%d: %s (%.0f s)" % (t["label"], k, w, c, status,
                                                                    time.monotonic() - t0))
            rc = run_cmd(t["stop"], cfg["stop_timeout_s"], slog)
            if rc != 0:
                self.note("%s rep%d: stop rc %d" % (t["label"], k, rc))
            return 1 if bad else 0
        finally:
            slog.close()

    def run(self):
        cfg = self.cfg
        labels = [t["label"] for t in cfg["targets"]]
        by_label = {t["label"]: t for t in cfg["targets"]}
        plan = schedule(labels, cfg["repeats"])
        with open(os.path.join(cfg["out_dir"], "claim_plan.json"), "w", encoding="utf-8") as f:
            json.dump({"config": cfg, "order": ["%s/rep%d" % s for s in plan]}, f, indent=1)
        self.note("claim run %s: order %s" % (cfg["run_tag"], " ".join(l for l, _ in plan)))
        rc_all = 0
        for lab, k in plan:
            rc = self.slot(by_label[lab], k)
            if rc == 3:
                return 3
            rc_all = rc_all or rc
        self.write_verdict()
        return rc_all

    def write_verdict(self):
        recs = verdict.load([self.cfg["out_dir"]])
        out = []
        for m in ("d_warm", "d_all_cold"):
            lines, _ = verdict.report(verdict.collect(recs, m), m, self.cfg["own"] or None)
            out += lines + [""]
        with open(os.path.join(self.cfg["out_dir"], "verdict.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(out))
        self.log_lines("\n".join(out))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Interleaved claim runs (docs/PROTOCOL.md section 3)")
    ap.add_argument("--config", required=True, help="JSON config (see the module text)")
    ap.add_argument("--dry-run", action="store_true", help="print the slot order and the files, run nothing")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.dry_run:
        for lab, k in schedule([t["label"] for t in cfg["targets"]], cfg["repeats"]):
            done = sum(complete(p) for p in cell_files(cfg, lab, k))
            print("%s rep%d: %d of %d cells complete" % (lab, k, done, len(cfg["workloads"]) * len(cfg["concurrency"])))
        return 0
    return Runner(cfg).run()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
