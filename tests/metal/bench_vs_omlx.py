#!/usr/bin/env python3
"""Sequential head-to-head benchmark: ink4060-metal vs local Mac oMLX (127.0.0.1:8000).

Runs ink4060-metal FIRST (while oMLX is idle/unloaded), shuts down ink4060_server cleanly
to free 100% of GPU/unified RAM, then runs oMLX SECOND with the exact same prompts,
max_tokens, and temperature=0.0 so neither engine ever steals GPU or RAM from the other.

Scenarios:
  (a) 1-way short/code decode (4 prompts, 256 tok, greedy)
  (b) 2-way, 4-way, 6-way, and 8-way concurrent short/medium decode (2 rounds each, 256 tok)
  (c) 4-way concurrent long-context (~8K tok/stream = ~32K total, cold prefill + warm Turn 2)
  (d) 4-way pi-style multi-agent workload (shared 4KB+ system + tools, 3 turns x 4 agents)

Reads oMLX API key securely from ~/.config/inkling-router/config.json (never prints secrets).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUILD_DIR = REPO_ROOT / "build-metal"
DEFAULT_WEIGHTS = REPO_ROOT / "weights" / "ink4060-12g-tight-dq6-pi.ik4060"
ROUTER_CONFIG_PATH = Path.home() / ".config" / "inkling-router" / "config.json"

PROMPTS_1WAY = [
    "Write a Python implementation of Dijkstra's shortest path algorithm using heapq with clear comments and complexity analysis.",
    "Write a Rust thread-safe bounded MPMC queue design explanation and idiomatic implementation sketch.",
    "Explain FlashAttention online softmax tiling math step-by-step with exact equations and pseudocode.",
    "Write a C++20 LRU cache class with O(1) get and put using std::list and std::unordered_map.",
]

PROMPTS_MEDIUM = [
    "Design a lock-free SPSC ring buffer in C++20 with acquire/release atomics and explain false sharing mitigation.",
    "Explain B+Tree node splitting and latch crabbing concurrency control in storage engines.",
    "Write an async Python HTTP SSE streaming proxy with backpressure and clean disconnect handling.",
    "Compare NVFP4, NF3, and Q6_G32 weight quantization trade-offs for memory-bandwidth-bound MoE decoding.",
]

PROMPTS_EXTRA = [
    "Implement a Go worker pool with context cancellation, bounded queues, and graceful drain.",
    "Explain Raft leader election, log matching safety, and snapshot compaction concisely.",
    "Write a C++20 intrusive slab allocator for fixed-size blocks with alignment guarantees.",
    "Explain Metal simdgroup_matrix MMA tiling and threadgroup SRAM bank conflict avoidance on Apple Silicon.",
    "Write a Python trie-based prefix router with LRU eviction and concurrency-aware load balancing.",
    "Explain speculative decoding rejection sampling and why exact target distribution is preserved.",
    "Write a Rust zero-copy ring buffer parser for chunked HTTP/1.1 transfer encoding.",
    "Compare sliding-window attention and paged global KV attention for 256K-token coding agents.",
]

SHARED_PI_SYSTEM = (
    "You are an expert systems software engineer working inside a local repository. "
    "Answer concisely, accurately, and directly with concrete code or analysis.\n"
    + ("Guideline: Verify invariants carefully, keep explanations crisp, and avoid unnecessary filler. " * 46)
)
assert len(SHARED_PI_SYSTEM) >= 4096

SHARED_PI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 file from the workspace by path and line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run a shell test command and capture stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def load_omlx_config() -> tuple[str, str, str]:
    """Return (base_url, model_id, api_key) for local Mac oMLX from router config."""
    if not ROUTER_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Router config not found at {ROUTER_CONFIG_PATH}")
    cfg = json.loads(ROUTER_CONFIG_PATH.read_text(encoding="utf-8"))
    for b in cfg.get("backends", []):
        if b.get("name") == "mac":
            return (
                str(b["base_url"]).rstrip("/"),
                str(b["model_id"]),
                str(b.get("api_key") or ""),
            )
    raise RuntimeError("No 'mac' backend found in ~/.config/inkling-router/config.json")


def make_long_context(tag: str, target_chars: int = 32000) -> str:
    """Build ~8K-token unique technical document per stream (4 streams = ~32K total)."""
    para = (
        f"[DOC {tag}] Paged KV cache and continuous batching architecture note for Apple Silicon M4 Pro. "
        "Each global KV block stores 16 tokens with quantized keys and values to fit 300K+ tokens inside "
        "unified memory while preserving high numerical fidelity across multi-turn coding agent sessions. "
        "Threadgroup SRAM tiles must remain strictly below 32768 bytes so all 20 GPU cores stay saturated.\n"
    )
    reps = max(1, target_chars // len(para))
    return (para * reps) + f"\nFinal verification token for {tag}: KEY-{tag}-4289.\n"


async def stream_chat(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    api_key: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    tools: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream_options": {"include_usage": True},
    }
    if tools is not None:
        payload["tools"] = tools

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.monotonic()
    first_tok_ts: Optional[float] = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunk_toks = 0
    usage: dict[str, Any] = {}
    saw_done = False

    async with client.stream(
        "POST",
        f"{base_url}/v1/chat/completions",
        json=payload,
        headers=headers,
    ) as resp:
        if resp.status_code != 200:
            body = (await resp.aread()).decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status_code} from {base_url}: {body[:400]}")

        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            ev = json.loads(data_str)
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                if c:
                    if first_tok_ts is None:
                        first_tok_ts = time.monotonic()
                    content_parts.append(c)
                    chunk_toks += 1
                if rc:
                    if first_tok_ts is None:
                        first_tok_ts = time.monotonic()
                    reasoning_parts.append(rc)
                    chunk_toks += 1

    t_end = time.monotonic()
    if not saw_done:
        raise RuntimeError(f"SSE stream from {base_url} ended without [DONE]")
    text = ("".join(content_parts).strip()) or ("".join(reasoning_parts).strip())
    if not text:
        raise RuntimeError(f"Empty output from {base_url}")

    comp_toks = int(usage.get("completion_tokens") or 0)
    out_toks = comp_toks if comp_toks > 0 else max(1, chunk_toks)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    cached_toks = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or usage.get("prompt_cache_hit_tokens")
        or 0
    )

    total_s = max(1e-6, t_end - t0)
    ttft_s = (first_tok_ts - t0) if first_tok_ts is not None else total_s
    decode_s = max(1e-6, t_end - (first_tok_ts if first_tok_ts is not None else t0))

    return {
        "text": text,
        "output_tokens": out_toks,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "ttft_ms": ttft_s * 1000.0,
        "total_s": total_s,
        "decode_s": decode_s,
        "wall_tps": out_toks / total_s,
        "decode_tps": max(1, out_toks - 1) / decode_s if out_toks > 1 else out_toks / total_s,
    }


async def benchmark_endpoint(
    label: str,
    base_url: str,
    model: str,
    api_key: str,
    long_chars: int,
    run_68: bool = True,
) -> dict[str, Any]:
    run_id = uuid.uuid4().hex[:6]
    print(f"\n================ BENCHMARKING: {label} ({base_url}, model={model}) ================")
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
    async with httpx.AsyncClient(timeout=300.0, limits=limits) as client:
        # Warmup 1 short call so model weights are resident and JIT/pipelines are warm
        _ = await stream_chat(
            client, base_url, model, api_key,
            [{"role": "user", "content": f"[warmup-{run_id}] Reply with OK."}],
            max_tokens=16,
        )

        # (a) 1-way short/code decode (4 prompts x 256 tok)
        one_res = []
        for idx, p in enumerate(PROMPTS_1WAY):
            r = await stream_chat(
                client, base_url, model, api_key,
                [{"role": "user", "content": f"[{run_id}-1w-{idx}] {p}"}],
                max_tokens=256,
            )
            one_res.append(r)
            print(
                f"  [1-way {idx}] tok={r['output_tokens']:3d} | ttft={r['ttft_ms']:6.1f}ms | "
                f"decode={r['decode_tps']:5.2f} tok/s | wall={r['wall_tps']:5.2f} tok/s"
            )
        one_decode_tps = sum(r["decode_tps"] for r in one_res) / len(one_res)
        one_wall_tps = sum(r["wall_tps"] for r in one_res) / len(one_res)
        one_ttft_ms = sum(r["ttft_ms"] for r in one_res) / len(one_res)

        async def run_nway(n: int, tag: str, rounds_prompts: list[list[str]]) -> tuple[float, float]:
            toks_all = 0
            wall_all = 0.0
            ttfts: list[float] = []
            for rnd, prompts in enumerate(rounds_prompts):
                assert len(prompts) == n
                t0 = time.monotonic()
                res = await asyncio.gather(
                    *(
                        stream_chat(
                            client, base_url, model, api_key,
                            [{"role": "user", "content": f"[{run_id}-{tag}-r{rnd}-s{i}] {p}"}],
                            max_tokens=256,
                        )
                        for i, p in enumerate(prompts)
                    )
                )
                dt = time.monotonic() - t0
                toks = sum(r["output_tokens"] for r in res)
                toks_all += toks
                wall_all += dt
                ttfts.extend(r["ttft_ms"] for r in res)
                avg_t = sum(r["ttft_ms"] for r in res) / n
                per_ag = (toks / dt) / n
                print(
                    f"  [{n}-way rnd {rnd}] {toks} tok in {dt:.2f}s = {toks/dt:.2f} tok/s "
                    f"({per_ag:.2f}/agent) | avg_ttft={avg_t:.0f}ms"
                )
            return toks_all / max(1e-6, wall_all), sum(ttfts) / len(ttfts)

        # (b1) 2-way concurrent short/medium decode (2 rounds x 2 streams x 256 tok)
        two_agg_tps, two_ttft_ms = await run_nway(2, "2w", [PROMPTS_1WAY[0:2], PROMPTS_MEDIUM[0:2]])

        # (b2) 4-way concurrent short/medium decode (2 rounds x 4 streams x 256 tok)
        four_agg_tps, four_ttft_ms = await run_nway(4, "4w", [PROMPTS_1WAY, PROMPTS_MEDIUM])

        # (b3-b4) 6-way and 8-way concurrent scaling (2 rounds each x 256 tok)
        six_agg_tps: Optional[float] = None
        six_ttft_ms: Optional[float] = None
        eight_agg_tps: Optional[float] = None
        eight_ttft_ms: Optional[float] = None
        if run_68:
            p8_r0 = PROMPTS_1WAY + PROMPTS_MEDIUM
            p8_r1 = PROMPTS_EXTRA
            six_agg_tps, six_ttft_ms = await run_nway(6, "6w", [p8_r0[:6], p8_r1[:6]])
            eight_agg_tps, eight_ttft_ms = await run_nway(8, "8w", [p8_r0, p8_r1])

        # (c) 4-way concurrent long-context (~8K tok/stream = ~32K total: cold + warm Turn 2)
        docs = [make_long_context(f"{run_id}-L{i}", long_chars) for i in range(4)]
        tc0 = time.monotonic()
        long_cold = await asyncio.gather(
            *(
                stream_chat(
                    client, base_url, model, api_key,
                    [{"role": "user", "content": docs[i] + "\nSummarize the memory constraints in 3 short bullets."}],
                    max_tokens=128,
                )
                for i in range(4)
            )
        )
        tc_wall = time.monotonic() - tc0
        cold_in = sum(r["prompt_tokens"] for r in long_cold)
        cold_out = sum(r["output_tokens"] for r in long_cold)
        cold_ttft_ms = sum(r["ttft_ms"] for r in long_cold) / 4.0
        cold_prefill_tps = cold_in / max(1e-6, max(r["ttft_ms"] for r in long_cold) / 1000.0)
        print(
            f"  [4-way LONG cold] in={cold_in} tok, out={cold_out} tok in {tc_wall:.2f}s | "
            f"avg_ttft={cold_ttft_ms:.0f}ms | eff_prefill={cold_prefill_tps:.1f} tok/s | agg_out={cold_out/tc_wall:.2f} tok/s"
        )

        tw0 = time.monotonic()
        long_warm = await asyncio.gather(
            *(
                stream_chat(
                    client, base_url, model, api_key,
                    [
                        {"role": "user", "content": docs[i] + "\nSummarize the memory constraints in 3 short bullets."},
                        {"role": "assistant", "content": long_cold[i]["text"]},
                        {"role": "user", "content": "State the exact final verification token and explain why SRAM stays under 32KB."},
                    ],
                    max_tokens=128,
                )
                for i in range(4)
            )
        )
        tw_wall = time.monotonic() - tw0
        warm_in = sum(r["prompt_tokens"] for r in long_warm)
        warm_cached = sum(r["cached_tokens"] for r in long_warm)
        warm_out = sum(r["output_tokens"] for r in long_warm)
        warm_ttft_ms = sum(r["ttft_ms"] for r in long_warm) / 4.0
        warm_agg_tps = warm_out / max(1e-6, tw_wall)
        print(
            f"  [4-way LONG warm] cached={warm_cached}/{warm_in} tok | avg_ttft={warm_ttft_ms:.0f}ms | "
            f"agg_out={warm_agg_tps:.2f} tok/s ({warm_out} tok in {tw_wall:.2f}s)"
        )

        # (d) 4-way pi-style multi-agent workload (shared 4KB+ system + tools, 3 turns x 4 agents)
        pi_tasks = [
            "Review thread safety of an LRU prefix trie under concurrent readers and writers.",
            "Design a zero-buffer SSE proxy pipeline with RAII in-flight slot accounting.",
            "Analyze memory bandwidth roof-line limits for NVFP4 MoE grouped GEMM on Apple Silicon.",
            "Explain how paged k4v4-g3 KV caches handle non-contiguous block tables cleanly.",
        ]

        pi_system = f"[pi-run-{run_id}] " + SHARED_PI_SYSTEM

        async def run_pi_agent(idx: int) -> dict[str, Any]:
            msgs: list[dict[str, Any]] = [{"role": "system", "content": pi_system}]
            turns = []
            for turn in range(1, 4):
                if turn == 1:
                    u = f"[{run_id}-pi-a{idx}-t1] {pi_tasks[idx]}"
                elif turn == 2:
                    u = f"Give a concrete implementation pattern and 2 edge cases for agent {idx}."
                else:
                    u = f"List 3 targeted verification tests for agent {idx}."
                msgs.append({"role": "user", "content": u})
                r = await stream_chat(
                    client, base_url, model, api_key, msgs, max_tokens=200, tools=SHARED_PI_TOOLS
                )
                msgs.append({"role": "assistant", "content": r["text"]})
                turns.append(r)
            return {
                "out_toks": sum(t["output_tokens"] for t in turns),
                "cached_toks": sum(t["cached_tokens"] for t in turns),
                "t1_ttft_ms": turns[0]["ttft_ms"],
                "t23_ttft_ms": (turns[1]["ttft_ms"] + turns[2]["ttft_ms"]) / 2.0,
            }

        tpi0 = time.monotonic()
        pi_res = await asyncio.gather(*(run_pi_agent(i) for i in range(4)))
        tpi_wall = time.monotonic() - tpi0
        pi_out = sum(a["out_toks"] for a in pi_res)
        pi_cached = sum(a["cached_toks"] for a in pi_res)
        pi_agg_tps = pi_out / max(1e-6, tpi_wall)
        pi_t1_ttft = sum(a["t1_ttft_ms"] for a in pi_res) / 4.0
        pi_t23_ttft = sum(a["t23_ttft_ms"] for a in pi_res) / 4.0
        print(
            f"  [4-way pi-agent] {pi_out} tok in {tpi_wall:.2f}s = {pi_agg_tps:.2f} tok/s | "
            f"cached={pi_cached} | T1_ttft={pi_t1_ttft:.0f}ms | T2/3_ttft={pi_t23_ttft:.0f}ms"
        )

    out = {
        "label": label,
        "1way_decode_tps": one_decode_tps,
        "1way_wall_tps": one_wall_tps,
        "1way_ttft_ms": one_ttft_ms,
        "2way_agg_tps": two_agg_tps,
        "2way_ttft_ms": two_ttft_ms,
        "4way_agg_tps": four_agg_tps,
        "4way_ttft_ms": four_ttft_ms,
        "4way_long_cold_in": cold_in,
        "4way_long_cold_ttft_ms": cold_ttft_ms,
        "4way_long_cold_prefill_tps": cold_prefill_tps,
        "4way_long_warm_tps": warm_agg_tps,
        "4way_long_warm_ttft_ms": warm_ttft_ms,
        "4way_long_warm_cached": warm_cached,
        "4way_long_warm_in": warm_in,
        "4way_pi_agg_tps": pi_agg_tps,
        "4way_pi_wall_s": tpi_wall,
        "4way_pi_out_toks": pi_out,
        "4way_pi_t1_ttft_ms": pi_t1_ttft,
        "4way_pi_t23_ttft_ms": pi_t23_ttft,
    }
    if six_agg_tps is not None and six_ttft_ms is not None:
        out["6way_agg_tps"] = six_agg_tps
        out["6way_ttft_ms"] = six_ttft_ms
    if eight_agg_tps is not None and eight_ttft_ms is not None:
        out["8way_agg_tps"] = eight_agg_tps
        out["8way_ttft_ms"] = eight_ttft_ms
    return out


async def run_metal_server_bench(
    build_dir: Path,
    model_path: Path,
    kv_quant: str,
    kv_mib: int,
    chunk: int,
    no_dspark: bool,
    long_chars: int,
    max_active: int,
    run_68: bool,
    dspark_kv_window: Optional[int] = None,
) -> dict[str, Any]:
    server_bin = build_dir / "ink4060_server"
    assert server_bin.exists(), f"ink4060_server not found at {server_bin}"
    assert model_path.exists(), f"Weights not found at {model_path}"

    port = pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(server_bin),
        "--model", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--kv-quant", kv_quant,
        "--kv-mib", str(kv_mib),
        "--chunk", str(chunk),
        "--ssd-cache-dir", "off",
        "--log-dir", "off",
        "--no-open",
    ]
    if dspark_kv_window is not None:
        cmd.extend(["--dspark-kv-window", str(dspark_kv_window)])
    if max_active > 0:
        cmd.extend(["--max-active", str(max_active), "--resident-slots", str(max_active)])
    if no_dspark:
        cmd.append("--no-dspark")

    proc = subprocess.Popen(
        cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            deadline = time.monotonic() + 90.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    out = proc.stdout.read() if proc.stdout else ""
                    raise RuntimeError(f"ink4060_server exited early (rc={proc.returncode}):\n{out}")
                try:
                    if (await client.get(f"{base_url}/health")).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.25)
            else:
                raise TimeoutError("ink4060_server failed to start within 90s")

        tag = f"ink4060-metal({kv_quant},{'plain' if no_dspark else 'dspark'},max={max_active})"
        return await benchmark_endpoint(
            tag, base_url, "ink4060-inkling-2-mini", "", long_chars, run_68=run_68
        )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        # Brief pause so macOS unified memory reclaims GPU buffers before next target
        await asyncio.sleep(2.0)


def print_comparison(metal: dict[str, Any], omlx: dict[str, Any]) -> None:
    print("\n================ HEAD-TO-HEAD: ink4060-metal vs oMLX (M4 Pro 48GB) ================")
    rows = [
        ("1-way decode (tok/s)", metal["1way_decode_tps"], omlx["1way_decode_tps"], True),
        ("1-way wall (tok/s)", metal["1way_wall_tps"], omlx["1way_wall_tps"], True),
        ("1-way TTFT (ms)", metal["1way_ttft_ms"], omlx["1way_ttft_ms"], False),
        ("2-way agg (tok/s)", metal["2way_agg_tps"], omlx["2way_agg_tps"], True),
        ("2-way TTFT (ms)", metal["2way_ttft_ms"], omlx["2way_ttft_ms"], False),
        ("4-way agg (tok/s)", metal["4way_agg_tps"], omlx["4way_agg_tps"], True),
        ("4-way TTFT (ms)", metal["4way_ttft_ms"], omlx["4way_ttft_ms"], False),
    ]
    if "6way_agg_tps" in metal and "6way_agg_tps" in omlx:
        rows.extend([
            ("6-way agg (tok/s)", metal["6way_agg_tps"], omlx["6way_agg_tps"], True),
            ("6-way TTFT (ms)", metal["6way_ttft_ms"], omlx["6way_ttft_ms"], False),
        ])
    if "8way_agg_tps" in metal and "8way_agg_tps" in omlx:
        rows.extend([
            ("8-way agg (tok/s)", metal["8way_agg_tps"], omlx["8way_agg_tps"], True),
            ("8-way TTFT (ms)", metal["8way_ttft_ms"], omlx["8way_ttft_ms"], False),
        ])
    rows.extend([
        ("4-way long cold prefill (tok/s)", metal["4way_long_cold_prefill_tps"], omlx["4way_long_cold_prefill_tps"], True),
        ("4-way long warm decode (tok/s)", metal["4way_long_warm_tps"], omlx["4way_long_warm_tps"], True),
        ("4-way long warm TTFT (ms)", metal["4way_long_warm_ttft_ms"], omlx["4way_long_warm_ttft_ms"], False),
        ("4-way pi-agent agg (tok/s)", metal["4way_pi_agg_tps"], omlx["4way_pi_agg_tps"], True),
        ("4-way pi-agent T1 TTFT (ms)", metal["4way_pi_t1_ttft_ms"], omlx["4way_pi_t1_ttft_ms"], False),
        ("4-way pi-agent T2/3 TTFT (ms)", metal["4way_pi_t23_ttft_ms"], omlx["4way_pi_t23_ttft_ms"], False),
    ])
    print(f"{'Metric':<34} {'ink4060-metal':>14} {'oMLX':>14} {'Ratio (Metal/oMLX)':>20}")
    print("-" * 86)
    for name, mv, ov, higher_better in rows:
        ratio = (mv / ov) if ov > 0 else 0.0
        tag = f"{ratio:.2f}x"
        if not higher_better and mv > 0:
            tag = f"{ov / mv:.2f}x faster" if mv < ov else f"{mv / ov:.2f}x slower"
        print(f"{name:<34} {mv:>14.2f} {ov:>14.2f} {tag:>20}")


async def async_main() -> int:
    parser = argparse.ArgumentParser(description="Sequential head-to-head benchmark: ink4060-metal vs oMLX")
    parser.add_argument("--target", choices=["both", "metal", "omlx"], default="both")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--kv-quant", default="k4v4")
    parser.add_argument("--kv-mib", type=int, default=2048)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--dspark-kv-window", type=int, default=None, help="Optional override for --dspark-kv-window (default: server native default)")
    parser.add_argument("--max-active", type=int, default=8, help="Max concurrent active requests & resident slots for ink4060_server")
    parser.add_argument("--skip-68", action="store_true", help="Skip 6-way and 8-way concurrency scaling scenarios")
    parser.add_argument("--no-dspark", action="store_true")
    parser.add_argument("--long-chars", type=int, default=32000, help="Approx chars per stream for 4-way long (~32K chars = ~8K tok/stream = 32K total)")
    parser.add_argument("--save-json", type=Path, default=None)
    parser.add_argument("--compare-omlx-json", type=Path, default=None)
    args = parser.parse_args()

    run_68 = not args.skip_68
    results: dict[str, Any] = {}
    if args.target in ("both", "metal"):
        results["metal"] = await run_metal_server_bench(
            args.build_dir.resolve(),
            args.model.resolve(),
            args.kv_quant,
            args.kv_mib,
            args.chunk,
            args.no_dspark,
            args.long_chars,
            args.max_active,
            run_68,
            args.dspark_kv_window,
        )
    if args.target in ("both", "omlx"):
        omlx_url, omlx_model, omlx_key = load_omlx_config()
        results["omlx"] = await benchmark_endpoint(
            "oMLX", omlx_url, omlx_model, omlx_key, args.long_chars, run_68=run_68
        )

    if args.save_json is not None:
        args.save_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved JSON results to {args.save_json}")

    if "metal" in results and "omlx" in results:
        print_comparison(results["metal"], results["omlx"])
    elif "metal" in results and args.compare_omlx_json and args.compare_omlx_json.exists():
        omlx_data = json.loads(args.compare_omlx_json.read_text(encoding="utf-8"))
        omlx_res = omlx_data.get("omlx", omlx_data)
        print_comparison(results["metal"], omlx_res)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(async_main()))
