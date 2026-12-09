#!/usr/bin/env python3
"""p_storage.py [directory] - sequential write and read of one large file on the disk of <directory>.

Results (JSON lines, probe "storage"):
  disk           : file system, device and free space of the directory
  seq_write      : GB/s with the final fsync in the time; "gbps_before_fsync" without it
  seq_read_cold  : first read after the page cache was dropped ("cache_dropped" tells if that worked)
  seq_read_warm  : second read (page cache)
Formula: GB/s = file bytes / wall seconds / 1e9. File size: PROBE_STORAGE_GIB (default 4) GiB.
The data is random bytes (one 64 MiB block, written again and again): not compressible, but a
disk with block de-duplication can still fold it. The file is deleted at the end.
"""
import json
import os
import statistics
import subprocess
import sys
import time

CHUNK = 64 << 20


def emit(result, **kw):
    print(json.dumps({"probe": "storage", "result": result, **kw}), flush=True)


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def drop_caches(path):
    ok = False
    try:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except (OSError, AttributeError):
        pass
    try:
        os.sync()
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("3\n")
        ok = True
    except OSError:
        ok = False
    return ok


def write_file(path, size, block):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    t0 = time.perf_counter()
    done = 0
    while done < size:
        n = min(CHUNK, size - done)
        done += os.write(fd, block[:n])
    t1 = time.perf_counter()
    os.fsync(fd)
    t2 = time.perf_counter()
    os.close(fd)
    return size / (t2 - t0) / 1e9, size / (t1 - t0) / 1e9


def read_file(path):
    fd = os.open(path, os.O_RDONLY)
    t0 = time.perf_counter()
    done = 0
    while True:
        b = os.read(fd, CHUNK)
        if not b:
            break
        done += len(b)
    t1 = time.perf_counter()
    os.close(fd)
    return done / (t1 - t0) / 1e9, done


def stats(v):
    return {"min": min(v), "median": statistics.median(v), "max": max(v), "unit": "GB/s", "reps": len(v)}


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PROBE_STORAGE_DIR", ".")
    size = int(float(os.environ.get("PROBE_STORAGE_GIB", "4")) * (1 << 30))
    reps = int(os.environ.get("PROBE_STORAGE_REPS", "2"))
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "probe_storage.tmp")
    st = os.statvfs(d)
    free = st.f_bavail * st.f_frsize
    emit("disk", directory=os.path.abspath(d), free_gib=free / (1 << 30),
         findmnt=sh(f"findmnt -n -o SOURCE,FSTYPE,TARGET --target '{d}'"),
         df=sh(f"df -P '{d}' | tail -n 1"), file_bytes=size)
    if free < size + (1 << 30):
        emit("error", msg="not enough free space for the test file", free_gib=free / (1 << 30))
        return 2
    block = os.urandom(CHUNK)
    try:
        w_all, w_nosync, r_cold, r_warm, dropped = [], [], [], [], []
        for _ in range(reps):
            a, b = write_file(path, size, block)
            w_all.append(a)
            w_nosync.append(b)
            dropped.append(drop_caches(path))
            g, n = read_file(path)
            if n != size:
                emit("error", msg="read size differs from written size", read=n, written=size)
            r_cold.append(g)
            g, _ = read_file(path)
            r_warm.append(g)
        emit("seq_write", file_bytes=size, gbps_before_fsync=statistics.median(w_nosync), **stats(w_all))
        emit("seq_read_cold", file_bytes=size, cache_dropped=all(dropped), **stats(r_cold))
        emit("seq_read_warm", file_bytes=size, **stats(r_warm))
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
