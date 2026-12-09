#!/usr/bin/env python3
"""lib_torch.py - second-method probes through PyTorch (hardware-peaks rule 10).

Results (JSON lines, probe "torch"):
  read_sum_f32 / read_count_nonzero_u8 : a reduction over a large tensor (read only)
  copy_f32                             : y.copy_(x)            payload GB/s; bus = 2 x payload
  write_fill_f32                       : y.fill_(c)
  gemm_<bf16|f16>_m<M>_k<K>            : C[M, K] = A[M, K] @ W[K, K]
Formulas:
  read / write : GB/s = tensor bytes * inner / seconds / 1e9
  GEMM         : FLOP = 2 * M * K * N per product, N = K ; TFLOPS = FLOP * inner / seconds / 1e12
"inner" products run back to back in one timed region (one synchronize at the end), so the GPU
has no gap inside a measurement. A library kernel is not a hardware peak: it is a lower bound of
the peak and a check of the factor-2 errors of the custom probes.
PyTorch has no FP8 or FP4 matrix product: those are not covered here.
"""
import json
import os
import statistics
import subprocess
import sys
import time

import torch


def emit(result, **kw):
    print(json.dumps({"probe": "torch", "result": result, **kw}), flush=True)


def smi():
    q = "utilization.gpu,memory.used,temperature.gpu,power.draw"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        clk = subprocess.run(["nvidia-smi", "--query-gpu=clocks.current.sm,clocks.current.graphics",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return {"fields": q, "csv": out, "clocks_sm_graphics_mhz": clk[0] if clk else "na"}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def sync():
    torch.cuda.synchronize()


def warm(ms):
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1e3 < ms:
        for _ in range(8):
            torch.matmul(a, a)
        sync()


def measure(fn, reps, target_s=0.1):
    """Return (seconds of each repeat, inner). Each repeat runs fn 'inner' times, then one sync."""
    fn()
    sync()
    t0 = time.perf_counter()
    fn()
    sync()
    one = max(time.perf_counter() - t0, 1e-6)
    inner = max(1, min(100000, int(target_s / one)))
    warm(float(os.environ.get("PROBE_WARM_MS", "800")))
    for _ in range(inner):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return ts, inner


def stats(rates, unit):
    return {"min": min(rates), "median": statistics.median(rates), "max": max(rates), "unit": unit,
            "reps": len(rates)}


def main():
    if not torch.cuda.is_available():
        emit("error", msg="CUDA is not available in this PyTorch")
        return 2
    reps = int(os.environ.get("PROBE_REPS", "7"))
    emit("device", name=torch.cuda.get_device_name(0), torch=torch.__version__,
         torch_cuda=torch.version.cuda, capability=list(torch.cuda.get_device_capability(0)),
         cudnn=torch.backends.cudnn.version(), state=smi())

    # ---- bandwidth ----
    gib = float(os.environ.get("PROBE_BUF_GIB", "4"))
    n = int(gib * (1 << 30)) // 4
    x = torch.ones(n, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    u8 = torch.ones(n * 4, device="cuda", dtype=torch.uint8)
    nbytes = n * 4
    for name, fn, factor in (
        ("read_sum_f32", lambda: x.sum(), 1),
        ("read_count_nonzero_u8", lambda: torch.count_nonzero(u8), 1),
        ("copy_f32", lambda: y.copy_(x), 1),
        ("write_fill_f32", lambda: y.fill_(2.0), 1),
    ):
        pre = smi()
        ts, inner = measure(fn, reps)
        rates = [nbytes * inner * factor / t / 1e9 for t in ts]
        extra = {"bus_gbps_median": 2 * statistics.median(rates)} if name == "copy_f32" else {}
        emit(name, bytes_per_call=nbytes, inner=inner, pre=pre, post=smi(), **extra, **stats(rates, "GB/s"))
    del x, y, u8
    torch.cuda.empty_cache()

    # ---- GEMM ----
    ks = [int(v) for v in os.environ.get("PROBE_GEMM_K", "2048,4096,8192").split(",")]
    ms = [int(v) for v in os.environ.get("PROBE_GEMM_M", "1,8,16,64,128,1024,8192").split(",")]
    best = {}
    for dname, dt in (("bf16", torch.bfloat16), ("f16", torch.float16)):
        for k in ks:
            w = (torch.randn(k, k, device="cuda", dtype=torch.float32) * 0.02).to(dt)
            for m in ms:
                a = torch.randn(m, k, device="cuda", dtype=torch.float32).to(dt)
                c = torch.empty(m, k, device="cuda", dtype=dt)
                pre = smi()
                ts, inner = measure(lambda: torch.matmul(a, w, out=c), reps)
                flop = 2.0 * m * k * k
                rates = [flop * inner / t / 1e12 for t in ts]
                s = stats(rates, "TFLOPS")
                emit(f"gemm_{dname}_m{m}_k{k}", m=m, k=k, n=k, flop_per_call=flop, inner=inner,
                     ms_per_call=statistics.median(ts) / inner * 1e3, pre=pre, post=smi(), **s)
                if s["median"] > best.get(dname, (0, ""))[0]:
                    best[dname] = (s["median"], f"m{m}_k{k}")
                del a, c
            del w
    for dname, (v, at) in best.items():
        emit(f"peak_gemm_{dname}", tflops_median_best=v, at=at, unit="TFLOPS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
