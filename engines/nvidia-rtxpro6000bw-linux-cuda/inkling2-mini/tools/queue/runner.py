#!/usr/bin/env python3
"""Queue runner of the card: walks queue.txt so that the card is never idle. Runs detached on the VM.

Files (state directory S = $MX_ROOT/queue, default /content/mx/queue):
  S/queue.txt        ordered items, one per line:  name | script [args] | timeout_s | needs | gpu
                     needs = comma list of bootstrap jobs or earlier items ("-" = none);
                     gpu = exclusive | shared | none. Lines that start with # are comments.
                     The file is read again on each loop: items can be added while the runner runs.
  S/fillers.txt      low-priority repeat jobs in the same format. When no queue item can run now and no GPU
                     item runs, the runner starts the next filler (round robin). It stops the filler as soon as a
                     queue item with a GPU need can start.
  S/items/NAME/      log, state, pids, failure.txt (on failure), out/ (MX_OUT of the item)
  S/events.log       one line per event
  S/STATUS.json      current state (rewritten each loop)
  S/out/NNN_NAME_STATE.tgz   small result archive of each finished item or filler run (pull.sh copies them)
  S/STOP             makes the runner stop its jobs and exit
Bootstrap state (bootstrap.sh): $MX_ROOT/boot/state/JOB = "RUNNING" | "DONE 0" | "FAILED rc",
  $MX_ROOT/boot/jobs.txt (all job names), $MX_ROOT/boot/BOOT_DONE (all jobs ended).

Item states: DONE, FAILED rc, TIMEOUT, SKIPPED (exit code 75: something the item needs is not there),
LOST_NEEDS need (a need failed, so the item does not run), INTERRUPTED (the runner stopped while it ran).
A failed item never stops the runner. A script path is relative to the code directory (the directory of this file).

Environment: MX_ROOT, MX_DRY (passed to the items), MX_POLL (s, default 2), MX_KILL_GRACE (s, default 20),
MX_FOREIGN_MIB (default 2000) and MX_FOREIGN_WAIT (s, default 1800): before an exclusive item starts while no job
of the runner uses the GPU, the runner waits while the GPU memory in use is above MX_FOREIGN_MIB (work that was
started by hand), at most MX_FOREIGN_WAIT seconds. MX_ARCHIVE_MAX_MB (default 64): larger files are left out of
the result archive (they are listed in its manifest). MX_EXIT_WHEN_DONE=1: exit when all items have ended (tests). MX_PROC (default /proc): the process table that
gives the session of each process, so that a timeout or the end of a job also stops processes that left its
process group (each `timeout` step makes its own group).
"""
import json
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import time

EX_SKIP = 75
FINAL = ("DONE", "FAILED", "TIMEOUT", "SKIPPED", "LOST_NEEDS", "INTERRUPTED")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def parse_line(line):
    """One queue line -> dict, or None for a blank line or comment. ValueError for a bad line."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    f = [x.strip() for x in line.split("|")]
    if len(f) != 5:
        raise ValueError("need 5 fields separated by |: %r" % line)
    name, script, tmo, needs, gpu = f
    if gpu not in ("exclusive", "shared", "none"):
        raise ValueError("gpu must be exclusive, shared or none: %r" % line)
    needs = [] if needs in ("", "-") else [n.strip() for n in needs.split(",") if n.strip()]
    return {"name": name, "script": script, "timeout": float(tmo), "needs": needs, "gpu": gpu}


def read_queue(path):
    """Items of a queue file in order. Bad lines are returned as errors (the runner logs them once)."""
    items, errors = [], []
    if not os.path.exists(path):
        return items, errors
    with open(path) as f:
        for ln in f:
            try:
                it = parse_line(ln)
            except ValueError as e:
                errors.append(str(e))
                continue
            if it:
                items.append(it)
    return items, errors


def read_state(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def write_atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def killpg(pgid, sig):
    try:
        os.killpg(pgid, sig)
        return True
    except OSError:
        return False


class Job:
    """One running item or filler run."""

    def __init__(self, item, d, proc, kind):
        self.item, self.dir, self.proc, self.kind = item, d, proc, kind
        self.t0 = time.time()

    @property
    def name(self):
        return self.item["name"]

    def pgids(self):
        """Session (= process group) leaders: the job itself and every detached server in its pids file."""
        out = [self.proc.pid]
        for ln in read_state(os.path.join(self.dir, "pids")).split():
            if ln.isdigit() and int(ln) not in out:
                out.append(int(ln))
        return out


class Runner:
    def __init__(self, root=None, code=None, env=None):
        self.env = dict(os.environ if env is None else env)
        self.root = root or self.env.get("MX_ROOT", "/content/mx")
        self.code = code or os.path.dirname(os.path.abspath(__file__))
        self.s = os.path.join(self.root, "queue")
        self.boot = os.path.join(self.root, "boot")
        self.poll = float(self.env.get("MX_POLL", "2"))
        self.grace = float(self.env.get("MX_KILL_GRACE", "20"))
        self.foreign_mib = float(self.env.get("MX_FOREIGN_MIB", "2000"))
        self.foreign_wait = float(self.env.get("MX_FOREIGN_WAIT", "1800"))
        self.arch_max = float(self.env.get("MX_ARCHIVE_MAX_MB", "64")) * 2**20
        self.exit_when_done = self.env.get("MX_EXIT_WHEN_DONE", "0") == "1"
        self.proc = self.env.get("MX_PROC", "/proc")
        self.jobs = {}
        self.filler = None
        self.filler_next = 0
        self.filler_runs = {}
        self.bad_lines = set()
        self.foreign_since = None
        self.gpu = {"t": 0, "text": ""}
        for d in ("items", "out"):
            os.makedirs(os.path.join(self.s, d), exist_ok=True)

    # ---- events and state
    def event(self, ev, name="-", **kv):
        line = "%s %s %s %s" % (utc(), ev, name, " ".join("%s=%s" % (k, v) for k, v in kv.items()))
        with open(os.path.join(self.s, "events.log"), "a") as f:
            f.write(line.rstrip() + "\n")

    def item_dir(self, name):
        return os.path.join(self.s, "items", name)

    def state(self, name):
        return read_state(os.path.join(self.item_dir(name), "state"))

    def set_state(self, name, text):
        d = self.item_dir(name)
        os.makedirs(d, exist_ok=True)
        write_atomic(os.path.join(d, "state"), text + "\n")

    def gpu_used_mib(self):
        """GPU memory in use (MiB) from nvidia-smi, or None when it cannot be read."""
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20, env=self.env)
            return float(r.stdout.split()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None

    # ---- needs
    def need_status(self, need, names):
        """'ok', 'wait' or 'lost' for one need (an item name of the queue or a bootstrap job)."""
        if need in names:
            st = self.state(need).split()
            if not st:
                return "wait"
            if st[0] == "DONE":
                return "ok"
            return "lost" if st[0] in FINAL else "wait"
        st = read_state(os.path.join(self.boot, "state", need)).split()
        if st and st[0] == "DONE":
            return "ok"
        if st and st[0] == "FAILED":
            return "lost"
        jobs = read_state(os.path.join(self.boot, "jobs.txt")).split()
        if os.path.exists(os.path.join(self.boot, "BOOT_DONE")) or (jobs and need not in jobs):
            return "lost"
        return "wait"

    # ---- start, finish, kill
    def start(self, item, kind, d):
        os.makedirs(os.path.join(d, "out"), exist_ok=True)
        for f in ("pids", "failure.txt"):
            if os.path.exists(os.path.join(d, f)):
                os.remove(os.path.join(d, f))
        argv = shlex.split(item["script"])
        if not os.path.isabs(argv[0]):
            argv[0] = os.path.join(self.code, argv[0])
        env = dict(self.env, MX_ROOT=self.root, MX_OUT=os.path.join(d, "out"), MX_ITEM=item["name"],
                   MX_PIDS_FILE=os.path.join(d, "pids"), MX_CODE=self.code)
        log = open(os.path.join(d, "log"), "a")
        log.write("== %s start %s: %s\n" % (utc(), item["name"], " ".join(argv)))
        log.flush()
        proc = subprocess.Popen(["bash"] + argv, cwd=d, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        log.close()
        job = Job(item, d, proc, kind)
        if kind == "item":
            self.set_state(item["name"], "RUNNING %d %s" % (proc.pid, utc()))
            self.jobs[item["name"]] = job
        self.event("start", item["name"], kind=kind, pid=proc.pid, gpu=item["gpu"], timeout=int(item["timeout"]))
        return job

    def session_members(self, sid):
        """Pids of all processes of session sid (from /proc; empty where there is no /proc). This also finds the
        processes that left the process group of the job (for example the own process group of `timeout`)."""
        out = []
        try:
            names = os.listdir(self.proc)
        except OSError:
            return out
        for n in names:
            if not n.isdigit():
                continue
            try:
                with open(os.path.join(self.proc, n, "stat")) as f:
                    fields = f.read().rsplit(")", 1)[1].split()
                if int(fields[3]) == sid:
                    out.append(int(n))
            except (OSError, ValueError, IndexError):
                continue
        return out

    def signal_session(self, sid, sig):
        """Signal the process group sid and every process of session sid."""
        killpg(sid, sig)
        for p in self.session_members(sid):
            try:
                os.kill(p, sig)
            except OSError:
                pass

    def session_alive(self, sid):
        return self.group_alive(sid) or any(pid_alive(p) for p in self.session_members(sid))

    def kill(self, job, groups=None):
        """TERM to all sessions of the job, KILL after the grace time."""
        groups = job.pgids() if groups is None else groups
        for g in groups:
            self.signal_session(g, signal.SIGTERM)
        end = time.time() + self.grace
        while time.time() < end and any(self.session_alive(g) for g in groups):
            time.sleep(0.2)
        for g in groups:
            self.signal_session(g, signal.SIGKILL)
        try:
            job.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:  # pragma: no cover - a process that survives SIGKILL
            pass

    @staticmethod
    def group_alive(pgid):
        try:
            os.killpg(pgid, 0)
        except OSError:
            return False
        return True

    def capture_failure(self, job, why):
        """Last 100 log lines, GPU state, free memory, kernel log tail into failure.txt."""
        parts = ["failure of %s at %s: %s" % (job.name, utc(), why)]
        try:
            with open(os.path.join(job.dir, "log"), errors="replace") as f:
                parts.append("== last 100 log lines\n" + "".join(f.readlines()[-100:]))
        except OSError:
            parts.append("== no log")
        for title, cmd in (("nvidia-smi", ["nvidia-smi"]), ("free -m", ["free", "-m"]),
                           ("dmesg tail", ["bash", "-c", "dmesg 2>&1 | tail -40"])):
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=20, env=self.env)
                parts.append("== %s\n%s%s" % (title, r.stdout, r.stderr))
            except (OSError, subprocess.SubprocessError) as e:
                parts.append("== %s: not readable (%s)" % (title, e))
        write_atomic(os.path.join(job.dir, "failure.txt"), "\n".join(parts) + "\n")

    def archive(self, d, label, state):
        """Small result archive of one job directory; large files are listed, not packed."""
        out = os.path.join(self.s, "out")
        n = len([f for f in os.listdir(out) if f.endswith(".tgz")]) + 1
        name = "%03d_%s_%s.tgz" % (n, label, state.split()[0])
        skipped, keep = [], []
        for base, _, files in os.walk(d):
            for f in sorted(files):
                p = os.path.join(base, f)
                (skipped if os.path.getsize(p) > self.arch_max else keep).append(p)
        manifest = "archive %s made %s\nleft out (larger than the limit):\n%s\n" % (
            name, utc(), "\n".join("%s %d" % (os.path.relpath(p, d), os.path.getsize(p)) for p in skipped))
        write_atomic(os.path.join(d, "ARCHIVE_MANIFEST.txt"), manifest)
        keep.append(os.path.join(d, "ARCHIVE_MANIFEST.txt"))
        tmp = os.path.join(out, "." + name + ".part")
        with tarfile.open(tmp, "w:gz") as t:
            for p in keep:
                t.add(p, arcname=os.path.join(label, os.path.relpath(p, d)))
        os.replace(tmp, os.path.join(out, name))
        with open(os.path.join(out, "INDEX.txt"), "a") as f:
            f.write("%s %s\n" % (name, utc()))
        return name

    def finish(self, job, state, why=""):
        if job.kind == "item":
            del self.jobs[job.name]
            self.set_state(job.name, state)
            label = job.name
        else:
            self.filler = None
            label = os.path.basename(job.dir)
            write_atomic(os.path.join(job.dir, "state"), state + "\n")
        if state.split()[0] in ("FAILED", "TIMEOUT"):
            self.capture_failure(job, why or state)
        a = self.archive(job.dir, label, state)
        self.event("end", job.name, kind=job.kind, state=state.replace(" ", "_"),
                   seconds=int(time.time() - job.t0), archive=a)

    def reap(self):
        for job in list(self.jobs.values()) + ([self.filler] if self.filler else []):
            rc = job.proc.poll()
            if rc is None:
                if time.time() - job.t0 > job.item["timeout"]:
                    self.event("timeout", job.name, kind=job.kind, seconds=int(job.item["timeout"]))
                    self.kill(job)
                    self.finish(job, "TIMEOUT", "timeout after %d s" % job.item["timeout"])
                continue
            # the job ended: what is left of its session and its detached servers ends with it
            left = [g for g in job.pgids() if self.session_alive(g)]
            if left:
                self.event("leftover_killed", job.name, sessions=",".join(map(str, left)))
                self.kill(job, left)
            st = "DONE 0" if rc == 0 else ("SKIPPED %d" % rc if rc == EX_SKIP else "FAILED %d" % rc)
            self.finish(job, st, "exit code %d" % rc)

    # ---- scheduling
    def ready_items(self, items):
        """Pending items whose needs are met, in queue order; items with a lost need are closed."""
        names = {it["name"] for it in items}
        ready, waiting = [], []
        for it in items:
            if it["name"] in self.jobs or self.state(it["name"]):
                continue
            st = [(n, self.need_status(n, names)) for n in it["needs"]]
            lost = [n for n, s in st if s == "lost"]
            if lost:
                self.set_state(it["name"], "LOST_NEEDS " + ",".join(lost))
                self.event("lost_needs", it["name"], needs=",".join(lost))
                continue
            (waiting if any(s == "wait" for _, s in st) else ready).append(it)
        return ready, waiting

    def gpu_kinds(self):
        return {j.item["gpu"] for j in self.jobs.values()} - {"none"}

    def foreign_busy(self):
        """True while work that is not ours holds the GPU (bounded by MX_FOREIGN_WAIT)."""
        used = self.gpu_used_mib()
        if used is None or used <= self.foreign_mib:
            self.foreign_since = None
            return False
        if self.foreign_since is None:
            self.foreign_since = time.time()
            self.event("foreign_gpu_wait", used_mib=int(used))
        if time.time() - self.foreign_since > self.foreign_wait:
            self.event("foreign_gpu_wait_end", used_mib=int(used))
            self.foreign_since = None
            return False
        return True

    def schedule(self, items):
        ready, waiting = self.ready_items(items)
        blocked = False
        gpu_ready = False
        for it in ready:
            kinds = self.gpu_kinds()
            if it["gpu"] == "none":
                self.start(it, "item", self.item_dir(it["name"]))
                continue
            if blocked:
                continue
            fits = not kinds if it["gpu"] == "exclusive" else "exclusive" not in kinds
            if not fits:
                if it["gpu"] == "exclusive":
                    blocked = True
                continue
            gpu_ready = True
            if self.filler:
                self.event("filler_stop", self.filler.name, reason="item_ready:" + it["name"])
                self.kill(self.filler)
                self.finish(self.filler, "STOPPED")
            if it["gpu"] == "exclusive" and not kinds and self.foreign_busy():
                blocked = True
                continue
            self.start(it, "item", self.item_dir(it["name"]))
            if it["gpu"] == "exclusive":
                blocked = True
        if not self.gpu_kinds() and not gpu_ready and not self.filler:
            self.start_filler(items)
        return ready, waiting

    def start_filler(self, items):
        fillers, errors = read_queue(os.path.join(self.s, "fillers.txt"))
        self.log_bad(errors)
        names = {it["name"] for it in items}
        for k in range(len(fillers)):
            f = fillers[(self.filler_next + k) % len(fillers)]
            if all(self.need_status(n, names) == "ok" for n in f["needs"]):
                self.filler_next = (self.filler_next + k + 1) % len(fillers)
                n = self.filler_runs.get(f["name"], 0) + 1
                self.filler_runs[f["name"]] = n
                d = os.path.join(self.s, "items", "_fill", "%s-%03d" % (f["name"], n))
                self.filler = self.start(f, "filler", d)
                return

    def log_bad(self, errors):
        for e in errors:
            if e not in self.bad_lines:
                self.bad_lines.add(e)
                self.event("bad_line", detail=json.dumps(e))

    def status(self, items, waiting):
        now = time.time()
        if now - self.gpu["t"] > 30:
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
                                    "--format=csv,noheader"], capture_output=True, text=True, timeout=20,
                                   env=self.env)
                self.gpu = {"t": now, "text": r.stdout.strip()}
            except (OSError, subprocess.SubprocessError) as e:
                self.gpu = {"t": now, "text": "not readable: %s" % e}
        boot = {}
        bd = os.path.join(self.boot, "state")
        if os.path.isdir(bd):
            boot = {j: read_state(os.path.join(bd, j)) for j in sorted(os.listdir(bd))}
        st = {"time": utc(), "runner_pid": os.getpid(), "root": self.root,
              "running": [{"name": j.name, "pid": j.proc.pid, "gpu": j.item["gpu"], "seconds": int(now - j.t0),
                           "timeout": j.item["timeout"]} for j in self.jobs.values()],
              "filler": None if not self.filler else {"name": self.filler.name, "dir": self.filler.dir,
                                                      "seconds": int(now - self.filler.t0)},
              "waiting_for_needs": [it["name"] for it in waiting],
              "items": [{"name": it["name"], "state": self.state(it["name"]) or "PENDING"} for it in items],
              "boot": boot, "gpu": self.gpu["text"],
              "archives": len([f for f in os.listdir(os.path.join(self.s, "out")) if f.endswith(".tgz")])}
        write_atomic(os.path.join(self.s, "STATUS.json"), json.dumps(st, indent=1) + "\n")

    def recover(self):
        """Items left RUNNING by an earlier runner process: kill what is left of them, mark INTERRUPTED."""
        d = os.path.join(self.s, "items")
        for name in sorted(os.listdir(d)):
            st = self.state(name).split()
            if st and st[0] == "RUNNING":
                pid = int(st[1])
                self.signal_session(pid, signal.SIGKILL)
                for ln in read_state(os.path.join(d, name, "pids")).split():
                    if ln.isdigit():
                        self.signal_session(int(ln), signal.SIGKILL)
                self.set_state(name, "INTERRUPTED")
                self.event("interrupted", name, pid=pid)

    def stop_all(self):
        for job in list(self.jobs.values()):
            self.kill(job)
            self.finish(job, "INTERRUPTED", "runner stop")
        if self.filler:
            self.kill(self.filler)
            self.finish(self.filler, "STOPPED")

    def run(self):
        self.event("runner_start", pid=os.getpid(), root=self.root, dry=self.env.get("MX_DRY", "0"))
        self.recover()
        while True:
            if os.path.exists(os.path.join(self.s, "STOP")):
                self.stop_all()
                self.event("runner_stop", reason="STOP_file")
                return 0
            items, errors = read_queue(os.path.join(self.s, "queue.txt"))
            self.log_bad(errors)
            self.reap()
            _, waiting = self.schedule(items)
            self.status(items, waiting)
            if self.exit_when_done and not self.jobs and all(self.state(i["name"]) for i in items):
                if self.filler:
                    self.event("filler_stop", self.filler.name, reason="queue_done")
                    self.kill(self.filler)
                    self.finish(self.filler, "STOPPED")
                self.status(items, [])
                self.event("runner_exit", reason="all_items_ended")
                return 0
            time.sleep(self.poll)


def main():
    r = Runner()
    pidf = os.path.join(r.s, "runner.pid")
    old = read_state(pidf)
    if old.isdigit() and int(old) != os.getpid() and pid_alive(int(old)):
        print("runner already running, pid %s" % old)
        return 3
    write_atomic(pidf, str(os.getpid()))
    return r.run()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
