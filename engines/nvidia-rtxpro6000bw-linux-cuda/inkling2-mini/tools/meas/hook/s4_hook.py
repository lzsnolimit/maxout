"""Measurement hooks for the vLLM Inkling2 model code (package vllm/models/inkling2/nvidia).

A monkeypatch at process start: no file of the installed package is changed. Use:

    PYTHONPATH=<this directory> S4_MEAS_DIR=<output directory> S4_MODE=<modes> vllm serve ... --enforce-eager

The server must run with --enforce-eager: with CUDA graphs the Python code of the model does not run in a
decode round, and the hooks see nothing.

Modes (comma list in S4_MODE):
  experts   for each model forward: row count, and for each MoE application (48 per forward) the expert ids of
            every row (rows <= 256) and the number of distinct experts. Files exp_<pid>_<n>.pkl. The expert set is
            also compared with the tile list of the routing kernel that feeds the expert GEMMs (routecheck_*).
  profile   wall time of the phases of each model forward, with torch.cuda.synchronize around each phase.
            This changes the timing. Files exp_<pid>_<n>.pkl (key "ph").
  hidden    for each model forward: input token ids, positions, final hidden states (BF16 bits as int16) and
            the engine logits of the last row. Files h_<pid>_<round>.npz (rows >= 32) and exp_*.pkl (small).
  bf16act   force the expert path of cards without native FP4/FP8 instructions (Humming GEMM, BF16
            activations): Inkling2Experts.sm120 = False.
The modes experts, profile and hidden can be switched while the server runs: S4_RUN gives the modes that are
active at start (default: S4_MODE), and the file <S4_MEAS_DIR>/run_modes.txt (comma list) replaces them; it is
read every 2 seconds. A mode must be in S4_MODE to be switched on later.
Always: counters of the expert GEMM path that ran (counters_<pid>.json) and a log (hook_<pid>.log).
"""
import importlib.abc
import json
import os
import pickle
import sys
import threading
import time

OUT = os.environ.get("S4_MEAS_DIR", "")
MODES = set(x for x in os.environ.get("S4_MODE", "").split(",") if x)
RUN = set(x for x in os.environ.get("S4_RUN", os.environ.get("S4_MODE", "")).split(",") if x)
MOE = "vllm.models.inkling2.nvidia.moe"
MODEL = "vllm.models.inkling2.nvidia.model"
C = {"bmm_sm120_nvfp4": 0, "bmm_sm120_mxfp8": 0, "humming_calls": 0, "moe_forward": 0, "model_forward": 0,
     "experts_forced_bf16act": 0, "experts_native": 0, "routecheck_apps": 0, "routecheck_mismatch": 0}
S = {"round": -1, "cur": None, "buf": [], "lock": threading.Lock(), "seq": 0, "thread_pid": 0, "last_ids": None}
IDS_MAX_ROWS = 256
HIDDEN_FILE_ROWS = 32


def log(msg):
    try:
        with open(os.path.join(OUT, "hook_%d.log" % os.getpid()), "a") as f:
            f.write("%.3f %s\n" % (time.time(), msg))
    except OSError:
        pass


def _read_run_modes():
    try:
        with open(os.path.join(OUT, "run_modes.txt")) as f:
            new = set(x for x in f.read().strip().split(",") if x) & MODES
    except OSError:
        return
    if new != RUN:
        RUN.clear()
        RUN.update(new)
        log("run modes now %s" % sorted(RUN))


def _flush():
    _read_run_modes()
    with S["lock"]:
        recs, S["buf"] = S["buf"], []
        cur = S["cur"]
        if cur is not None and cur.get("done") and time.time() - cur["t1"] > 1.0:
            recs.append(cur)
            S["cur"] = None
    if recs:
        S["seq"] += 1
        path = os.path.join(OUT, "exp_%d_%06d.pkl" % (os.getpid(), S["seq"]))
        with open(path + ".tmp", "wb") as f:
            pickle.dump(recs, f, protocol=4)
        os.replace(path + ".tmp", path)
    with open(os.path.join(OUT, "counters_%d.json" % os.getpid()), "w") as f:
        json.dump(dict(C, modes=sorted(MODES), run=sorted(RUN), t=time.time(), round=S["round"]), f)


def _flusher():
    while True:
        time.sleep(2.0)
        try:
            _flush()
        except Exception as e:  # noqa: BLE001
            log("flush failed: %r" % (e,))


def _ensure_thread():
    if S["thread_pid"] != os.getpid():
        S["thread_pid"] = os.getpid()
        threading.Thread(target=_flusher, daemon=True).start()
        log("flusher started, modes %s" % sorted(MODES))


def _timed(name, fn):
    import torch

    def wrapper(*a, **k):
        cur = S["cur"]
        if "profile" not in RUN or cur is None or cur.get("done"):
            return fn(*a, **k)
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = fn(*a, **k)
        torch.cuda.synchronize()
        cur["ph"][name] = cur["ph"].get(name, 0.0) + time.perf_counter() - t
        return r

    return wrapper


def _timed_after(name, fn):
    """Like _timed, for calls after the model forward (logits): the time goes to the finished record."""
    import torch

    def wrapper(*a, **k):
        cur = S["cur"]
        if "profile" not in RUN or cur is None:
            return fn(*a, **k)
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = fn(*a, **k)
        torch.cuda.synchronize()
        cur["ph"][name] = cur["ph"].get(name, 0.0) + time.perf_counter() - t
        return r

    return wrapper


def patch_moe(mod):
    import torch

    experts_cls, moe_cls = mod.Inkling2Experts, mod.Inkling2MoE

    orig_init = experts_cls.__init__

    def experts_init(self, *a, **k):
        orig_init(self, *a, **k)
        if "bf16act" in MODES:
            assert not self.sm100, "bf16act: not for sm100"
            self.sm120 = False
            self.humming_nvfp4 = False
            C["experts_forced_bf16act"] += 1
        else:
            C["experts_native"] += 1

    experts_cls.__init__ = experts_init

    orig_bmm = mod.bmm_sm120

    def bmm_counted(act, act_scale, row_scale, weight, *a, **k):
        C["bmm_sm120_mxfp8" if weight.dtype == torch.float8_e4m3fn else "bmm_sm120_nvfp4"] += 1
        return orig_bmm(act, act_scale, row_scale, weight, *a, **k)

    mod.bmm_sm120 = bmm_counted

    orig_humming_call = mod.HummingExperts.__call__

    def humming_call(self, *a, **k):
        C["humming_calls"] += 1
        return orig_humming_call(self, *a, **k)

    mod.HummingExperts.__call__ = humming_call

    orig_route = mod.route

    def route_capture(*a, **k):
        out = orig_route(*a, **k)
        plan = a[8] if len(a) > 8 else k["plan"]
        S["route_last"] = (out[0][3], plan.max_ctas)
        return out

    mod.route = route_capture
    orig_forward = moe_cls.forward

    def moe_forward(self, x, *args, **kwargs):
        C["moe_forward"] += 1
        cur = S["cur"]
        if "experts" not in RUN or cur is None or cur.get("done"):
            return orig_forward(self, x, *args, **kwargs)
        pass_idx = kwargs.get("pass_idx", args[3] if len(args) > 3 else 0)
        ids = self.routed_expert_ids(x.contiguous())
        hit = torch.zeros(self.all_experts[1].item() + 1, dtype=torch.bool, device=ids.device)
        hit[ids.flatten().long() + 1] = True
        distinct = hit[1:].sum()
        S["route_last"] = None
        out = orig_forward(self, x, *args, **kwargs)
        # The experts that the GEMM kernels read: the expert of each tile of the layout of ops.moe.route.
        # They must be the experts of routed_expert_ids (the count is -1 when route did not run).
        route_distinct = distinct.new_full((), -1)
        if S["route_last"] is not None:
            tiles, max_ctas = S["route_last"]
            used = torch.zeros_like(hit)
            used[tiles[: int(tiles[2 * max_ctas])].long() + 1] = True
            route_distinct = used[1:].sum()
            C["routecheck_apps"] += 1
            if not bool(torch.equal(used, hit)):
                C["routecheck_mismatch"] += 1
        cur["apps"].append((self.routing_captures[pass_idx].layer_id,
                            ids if ids.shape[0] <= IDS_MAX_ROWS else None, distinct, route_distinct))
        return out

    moe_cls.forward = moe_forward

    if "profile" in MODES:
        mod.route = _timed("router", mod.route)
        experts_cls.forward = _timed("experts", experts_cls.forward)
        moe_cls.forward = _timed("moe_total", moe_cls.forward)


def patch_model(mod):
    import numpy as np
    import torch

    cls = mod.Inkling2ForConditionalGeneration
    orig_forward, orig_embed = cls.forward, cls.embed_input_ids

    def embed_input_ids(self, input_ids, *a, **k):
        S["last_ids"] = input_ids
        return orig_embed(self, input_ids, *a, **k)

    def forward(self, *args, **kwargs):
        _ensure_thread()
        C["model_forward"] += 1
        input_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        if input_ids is None:
            input_ids = S["last_ids"]
        t0 = time.time()
        with S["lock"]:
            prev = S["cur"]
            if prev is not None:
                prev["gap_to_next"] = t0 - prev["t1"]
                S["buf"].append(prev)
            S["round"] += 1
            cur = S["cur"] = {"round": S["round"], "t0": t0, "apps": [], "ph": {}, "T": int(positions.shape[0])}
        prof = "profile" in RUN
        if prof:
            torch.cuda.synchronize()
            p0 = time.perf_counter()
        out = orig_forward(self, *args, **kwargs)
        if prof:
            torch.cuda.synchronize()
            cur["ph"]["model_forward"] = time.perf_counter() - p0
        T = cur["T"]
        apps = cur.pop("apps")
        if apps:
            cur["visit"] = np.array([a[0] for a in apps], dtype=np.int16)
            cur["distinct"] = torch.stack([a[2] for a in apps]).cpu().numpy().astype(np.int16)
            cur["route_distinct"] = torch.stack([a[3] for a in apps]).cpu().numpy().astype(np.int16)
            if apps[0][1] is not None:
                cur["ids"] = torch.stack([a[1] for a in apps]).to(torch.uint8).cpu().numpy()
        if T <= 4096:
            cur["pos"] = positions.to(torch.int32).cpu().numpy()
        else:
            cur["pos_first_last"] = (int(positions[0]), int(positions[-1]))
        if "hidden" in RUN:
            hidden = out if isinstance(out, torch.Tensor) else out[0]
            h = hidden.contiguous().view(torch.int16).cpu().numpy()
            ids_np = (input_ids.to(torch.int32).cpu().numpy() if input_ids is not None
                      else np.zeros((0,), dtype=np.int32))
            pos_np = positions.to(torch.int32).cpu().numpy()
            if T >= HIDDEN_FILE_ROWS:
                logits = self.compute_logits(hidden[-1:])[0].float()
                top = torch.topk(logits, 64)
                path = os.path.join(OUT, "h_%d_%07d.npz" % (os.getpid(), cur["round"]))
                np.savez(path + ".tmp.npz", ids=ids_np, pos=pos_np, hidden_bf16_bits=h, t0=t0,
                         last_logits=logits.cpu().numpy(), last_top_val=top.values.cpu().numpy(),
                         last_top_idx=top.indices.to(torch.int32).cpu().numpy())
                os.replace(path + ".tmp.npz", path)
            else:
                cur["hid_ids"], cur["hid_pos"], cur["hidden_bf16_bits"] = ids_np, pos_np, h
        cur["t1"] = time.time()
        cur["done"] = True
        return out

    cls.embed_input_ids = embed_input_ids
    cls.forward = forward
    if "profile" in MODES:
        mod.Inkling2DecoderLayer.attention = _timed("attention", mod.Inkling2DecoderLayer.attention)
        cls.compute_logits = _timed_after("unembed", cls.compute_logits)


PATCHES = {MOE: patch_moe, MODEL: patch_model}
_DONE = set()


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        fn = PATCHES.get(name)
        if fn is None or name in _DONE:
            return None
        _DONE.add(name)
        spec = None
        for finder in list(sys.meta_path):
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            log("no spec for %s" % name)
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            fn(module)
            log("patched %s (modes %s)" % (name, sorted(MODES)))

        spec.loader.exec_module = exec_module
        return spec


def install():
    if not OUT:
        return
    os.makedirs(OUT, exist_ok=True)
    for name, fn in PATCHES.items():
        if name in sys.modules:
            _DONE.add(name)
            fn(sys.modules[name])
            log("patched loaded module %s" % name)
    sys.meta_path.insert(0, _Finder())
