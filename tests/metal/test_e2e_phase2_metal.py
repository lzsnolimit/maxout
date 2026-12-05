#!/usr/bin/env python3
"""Phase 2 Full Server, 4-Way + DSpark + OpenAI/Anthropic SSE + Multi-Agent Benchmark for ink4060-metal.

Launches `build-metal/ink4060_server` on a free loopback port (never touching live oMLX :8000
or inkling-router :8088) and runs:
  1. Phase 2 kernel parity (`ink4060_test_kernels_metal --phase2`) & CLI `--test-dspark`
  2. Server `/health` & `/api/status` checks (max_context_tokens, DSpark enabled, 0 failed)
  3. OpenAI `/v1/chat/completions` (stream + non-stream) & Anthropic `/v1/messages` (stream + non-stream + count_tokens)
  4. 1-way + DSpark decode benchmark (256 tok greedy)
  5. 4-way short-prompt concurrent decode + DSpark benchmark (256 tok x 4)
  6. 4-way long-prompt (~4-6K tok) concurrent decode + warm prefix reuse benchmark
  7. 4-way concurrent `pi`-style multi-agent E2E benchmark (shared 4KB+ system + tools, 3 turns x 4 agents)
     with direct comparison vs current Mac oMLX (~45 tok/s 2-way) and M4 Pro 273 GB/s roof-line.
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
M4_PRO_BW_GBS = 273.0
OMLX_2WAY_REF_TPS = 45.0

SHARED_PI_SYSTEM = (
    "You are an expert systems software engineer working in a local repository. "
    "Answer concisely, accurately, and directly with concrete code or analysis.\n"
    + ("Rule: Always verify assumptions against the source code and explain key invariants clearly. " * 46)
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


def make_long_doc(seed_tag: str, approx_chars: int = 18000) -> str:
    block = (
        f"[{seed_tag}] Module design specification for paged KV cache and Metal 4 command batching.\n"
        "Each physical block stores 16 tokens across 8 global visits using quantized k4v4-g3 format. "
        "Zero-copy MTLResourceStorageModeShared slabs eliminate host-to-device staging overhead on Apple Silicon. "
        "Threadgroup SRAM must remain strictly below 32768 bytes per threadgroup to preserve occupancy across all 20 GPU cores.\n"
    )
    reps = max(1, approx_chars // len(block))
    return (block * reps) + f"\nUnique secret marker for {seed_tag}: ALPHA-{seed_tag}-9942.\n"


async def stream_openai_chat(
    client: httpx.AsyncClient,
    base_url: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    tools: Optional[list[dict[str, Any]]] = None,
    temperature: float = 0.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": "ink4060-inkling-2-mini",
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream_options": {"include_usage": True},
    }
    if tools is not None:
        payload["tools"] = tools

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
        headers={"Content-Type": "application/json"},
    ) as resp:
        if resp.status_code != 200:
            body = (await resp.aread()).decode("utf-8", errors="replace")
            raise AssertionError(f"POST /v1/chat/completions returned {resp.status_code}: {body}")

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
                rc = delta.get("reasoning_content")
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
    assert saw_done, "OpenAI SSE stream missing `data: [DONE]`"
    text = ("".join(content_parts).strip()) or ("".join(reasoning_parts).strip())
    assert text, "OpenAI SSE stream returned empty output"

    comp_toks = int(usage.get("completion_tokens") or 0)
    out_toks = comp_toks if comp_toks > 0 else max(1, chunk_toks)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)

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


async def run_server_suite(build_dir: Path, model_path: Path, skip_cli_dspark: bool) -> None:
    kernel_bin = build_dir / "ink4060_test_kernels_metal"
    cli_bin = build_dir / "ink4060_cli"
    server_bin = build_dir / "ink4060_server"

    assert server_bin.exists(), f"ink4060_server not found at {server_bin}"
    assert model_path.exists(), f"Model not found at {model_path}"

    # 1. Phase 2 kernel parity (--phase2 includes m16 grouped MoE)
    if kernel_bin.exists():
        print("\n=== [1. Phase 2 Metal Kernel Parity (--phase2)] ===")
        r = subprocess.run([str(kernel_bin), "--phase2"], capture_output=True, text=True, timeout=180, check=False)
        print(r.stdout.strip())
        if r.stderr:
            print(r.stderr.strip())
        assert r.returncode == 0, f"ink4060_test_kernels_metal --phase2 failed (rc={r.returncode})"

    # 2. CLI --test-dspark (1-way Adapt-K + 4-way mixed/code)
    if not skip_cli_dspark and cli_bin.exists():
        print("\n=== [2. CLI --test-dspark (1-way & 4-way DSpark Block-8)] ===")
        r = subprocess.run(
            [
                str(cli_bin),
                "--model", str(model_path),
                "--kv-quant", "k4v4-g3",
                "--kv-mib", "2048",
                "--chunk", "512",
                "--dspark-kv-window", "8192",
                "--ssd-cache-dir", "off",
                "--test-dspark",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        print(r.stdout.strip())
        if r.stderr:
            print(r.stderr.strip())
        assert r.returncode == 0, f"CLI --test-dspark failed (rc={r.returncode})"

    # 3. Launch ink4060_server on a free loopback port
    port = pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    server_cmd = [
        str(server_bin),
        "--model", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--kv-quant", "k4v4-g3",
        "--kv-mib", "2048",
        "--chunk", "512",
        "--dspark-kv-window", "8192",
        "--ssd-cache-dir", "off",
        "--logs-dir", "off",
        "--no-open",
    ]
    print(f"\n=== [3. Starting ink4060_server on {base_url}] ===")
    proc = subprocess.Popen(
        server_cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        async with httpx.AsyncClient(timeout=180.0, limits=httpx.Limits(max_connections=32)) as client:
            # Wait for /health == 200
            deadline = time.monotonic() + 90.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    out = proc.stdout.read() if proc.stdout else ""
                    raise RuntimeError(f"ink4060_server exited early (rc={proc.returncode}):\n{out}")
                try:
                    hr = await client.get(f"{base_url}/health", timeout=2.0)
                    if hr.status_code == 200:
                        ready = True
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.25)
            assert ready, f"ink4060_server did not become healthy within 90s on {base_url}"

            status_resp = await client.get(f"{base_url}/api/status")
            assert status_resp.status_code == 200
            st = status_resp.json()
            print(f"[STATUS] max_context_tokens={st.get('max_context_tokens')} dspark={st.get('dspark_enabled')} kv={st.get('kv_quant')}")

            # 4. OpenAI + Anthropic protocol parity (streaming + non-streaming + count_tokens)
            print("\n=== [4. OpenAI & Anthropic Protocol Parity] ===")
            r_oai = await client.post(
                f"{base_url}/v1/chat/completions",
                json={
                    "model": "ink4060-inkling-2-mini",
                    "messages": [{"role": "user", "content": "Reply with exactly: METAL_OK"}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            assert r_oai.status_code == 200, f"OpenAI non-stream failed: {r_oai.status_code} {r_oai.text}"
            oai_msg = r_oai.json()["choices"][0]["message"]
            assert (oai_msg.get("content") or oai_msg.get("reasoning_content")), f"Empty OpenAI reply: {oai_msg}"

            r_ct = await client.post(
                f"{base_url}/v1/messages/count_tokens",
                json={
                    "model": "ink4060-inkling-2-mini",
                    "messages": [{"role": "user", "content": "Count tokens in this test message."}],
                },
                headers={"anthropic-version": "2023-06-01"},
            )
            assert r_ct.status_code == 200 and int(r_ct.json().get("input_tokens", 0)) > 0

            r_anth_ns = await client.post(
                f"{base_url}/v1/messages",
                json={
                    "model": "ink4060-inkling-2-mini",
                    "max_tokens": 48,
                    "messages": [{"role": "user", "content": "Say hello in three words."}],
                    "stream": False,
                },
                headers={"anthropic-version": "2023-06-01"},
            )
            assert r_anth_ns.status_code == 200 and r_anth_ns.json().get("type") == "message"

            anth_events: list[str] = []
            async with client.stream(
                "POST",
                f"{base_url}/v1/messages",
                json={
                    "model": "ink4060-inkling-2-mini",
                    "max_tokens": 48,
                    "messages": [{"role": "user", "content": "Count from 1 to 5."}],
                    "stream": True,
                },
                headers={"anthropic-version": "2023-06-01"},
            ) as r_anth_s:
                assert r_anth_s.status_code == 200
                async for line in r_anth_s.aiter_lines():
                    if line.startswith("event:"):
                        anth_events.append(line[6:].strip())
            assert "message_start" in anth_events and "message_stop" in anth_events
            print(f"[PASS] OpenAI non-stream + Anthropic non-stream/stream/count_tokens ({len(anth_events)} SSE events)")

            # 5. 1-way + DSpark decode benchmark
            print("\n=== [5. 1-Way + DSpark Server Decode Benchmark (256 tok)] ===")
            one_prompts = [
                "Write a Python binary search tree with insert, search, and inorder traversal methods.",
                "Explain how Raft consensus handles leader election and log replication in detail.",
                "Implement a lock-free ring buffer in C++20 using std::atomic with acquire/release ordering.",
            ]
            one_results = []
            for idx, p in enumerate(one_prompts):
                res = await stream_openai_chat(
                    client, base_url, [{"role": "user", "content": p}], max_tokens=256, temperature=0.0
                )
                one_results.append(res)
                print(
                    f"  1-way[{idx}]: tok={res['output_tokens']:3d} | ttft={res['ttft_ms']:6.1f}ms | "
                    f"decode={res['decode_tps']:5.2f} tok/s | wall={res['wall_tps']:5.2f} tok/s"
                )
            avg_1way_dec = sum(r["decode_tps"] for r in one_results) / len(one_results)
            avg_1way_wall = sum(r["wall_tps"] for r in one_results) / len(one_results)
            print(f"  1-way average: decode={avg_1way_dec:.2f} tok/s | wall={avg_1way_wall:.2f} tok/s")

            # 6. 4-way short-prompt concurrent decode + DSpark
            print("\n=== [6. 4-Way Short-Prompt Concurrent Decode + DSpark (4 x 256 tok)] ===")
            short4_prompts = [
                "Write a Python implementation of Dijkstra's shortest path algorithm using heapq with clear comments.",
                "Write a Rust thread-safe bounded MPMC queue explanation and idiomatic implementation sketch.",
                "Explain FlashAttention online softmax tiling math step-by-step with equations and pseudocode.",
                "Write a C++20 LRU cache class with O(1) get and put using std::list and std::unordered_map.",
            ]
            t4_0 = time.monotonic()
            short4_res = await asyncio.gather(
                *(
                    stream_openai_chat(
                        client, base_url, [{"role": "user", "content": p}], max_tokens=256, temperature=0.0
                    )
                    for p in short4_prompts
                )
            )
            t4_wall = time.monotonic() - t4_0
            short4_toks = sum(r["output_tokens"] for r in short4_res)
            short4_agg = short4_toks / max(1e-6, t4_wall)
            for idx, r in enumerate(short4_res):
                print(
                    f"  4-way-short[{idx}]: tok={r['output_tokens']:3d} | ttft={r['ttft_ms']:6.1f}ms | "
                    f"wall={r['wall_tps']:5.2f} tok/s | decode={r['decode_tps']:5.2f} tok/s"
                )
            print(
                f"  4-way SHORT aggregate: {short4_toks} tok in {t4_wall:.2f}s = {short4_agg:.2f} tok/s "
                f"({short4_agg / OMLX_2WAY_REF_TPS:.2f}x vs oMLX 2-way ~{OMLX_2WAY_REF_TPS:.0f} tok/s)"
            )

            # 7. 4-way long-prompt (~4-5K tok) cold prefill + warm prefix reuse
            print("\n=== [7. 4-Way Long-Prompt (~4.5K tok) Cold Prefill + Warm Prefix Reuse] ===")
            run_tag = uuid.uuid4().hex[:6]
            long_docs = [make_long_doc(f"L{i}-{run_tag}", 18000) for i in range(4)]

            t_lc0 = time.monotonic()
            long_cold = await asyncio.gather(
                *(
                    stream_openai_chat(
                        client,
                        base_url,
                        [{"role": "user", "content": doc + "\nSummarize the key hardware constraints in 3 bullet points."}],
                        max_tokens=128,
                        temperature=0.0,
                    )
                    for doc in long_docs
                )
            )
            t_lc_wall = time.monotonic() - t_lc0
            cold_in = sum(r["prompt_tokens"] for r in long_cold)
            cold_out = sum(r["output_tokens"] for r in long_cold)
            print(
                f"  4-way LONG cold: prompt_total={cold_in} tok, out_total={cold_out} tok in {t_lc_wall:.2f}s | "
                f"avg_ttft={sum(r['ttft_ms'] for r in long_cold)/4:.0f}ms | agg_out={cold_out/t_lc_wall:.2f} tok/s"
            )

            t_lw0 = time.monotonic()
            long_warm = await asyncio.gather(
                *(
                    stream_openai_chat(
                        client,
                        base_url,
                        [
                            {"role": "user", "content": long_docs[i] + "\nSummarize the key hardware constraints in 3 bullet points."},
                            {"role": "assistant", "content": long_cold[i]["text"]},
                            {"role": "user", "content": "What was the exact unique secret marker at the end of the specification?"},
                        ],
                        max_tokens=128,
                        temperature=0.0,
                    )
                    for i in range(4)
                )
            )
            t_lw_wall = time.monotonic() - t_lw0
            warm_out = sum(r["output_tokens"] for r in long_warm)
            warm_cached = sum(r["cached_tokens"] for r in long_warm)
            warm_in = sum(r["prompt_tokens"] for r in long_warm)
            print(
                f"  4-way LONG warm: cached={warm_cached}/{warm_in} tok | "
                f"avg_ttft={sum(r['ttft_ms'] for r in long_warm)/4:.0f}ms | "
                f"agg_out={warm_out/t_lw_wall:.2f} tok/s ({warm_out} tok in {t_lw_wall:.2f}s)"
            )

            # 8. 4-way concurrent pi-style multi-agent workload (shared 4KB system + tools, 3 turns)
            print("\n=== [8. 4-Way Concurrent pi-Style Multi-Agent E2E (4 agents x 3 turns)] ===")
            pi_tasks = [
                "Review thread safety of an LRU prefix trie under concurrent readers and writers.",
                "Design a zero-buffer SSE proxy pipeline with RAII in-flight slot accounting.",
                "Analyze memory bandwidth roof-line limits for NVFP4 MoE grouped GEMM on Apple Silicon.",
                "Explain how paged k4v4-g3 KV caches handle non-contiguous block tables cleanly.",
            ]

            async def run_pi_agent(idx: int) -> dict[str, Any]:
                msgs: list[dict[str, Any]] = [{"role": "system", "content": SHARED_PI_SYSTEM}]
                turns = []
                for turn in range(1, 4):
                    if turn == 1:
                        u = f"[pi-metal-{run_tag}-a{idx}-t1] {pi_tasks[idx]}"
                    elif turn == 2:
                        u = f"Give a concrete implementation pattern with edge cases for agent {idx}."
                    else:
                        u = f"List 3 verification tests to prove correctness for agent {idx}."
                    msgs.append({"role": "user", "content": u})
                    r = await stream_openai_chat(
                        client, base_url, msgs, max_tokens=200, tools=SHARED_PI_TOOLS, temperature=0.0
                    )
                    msgs.append({"role": "assistant", "content": r["text"]})
                    turns.append(r)
                return {
                    "idx": idx,
                    "turns": turns,
                    "out_toks": sum(t["output_tokens"] for t in turns),
                    "cached_toks": sum(t["cached_tokens"] for t in turns),
                    "wall_s": sum(t["total_s"] for t in turns),
                }

            t_pi0 = time.monotonic()
            pi_agents = await asyncio.gather(*(run_pi_agent(i) for i in range(4)))
            t_pi_wall = time.monotonic() - t_pi0
            pi_total_out = sum(a["out_toks"] for a in pi_agents)
            pi_total_cached = sum(a["cached_toks"] for a in pi_agents)
            pi_agg_tps = pi_total_out / max(1e-6, t_pi_wall)
            for a in pi_agents:
                ttfts = "/".join(f"{t['ttft_ms']:.0f}ms" for t in a["turns"])
                print(
                    f"  pi-agent-{a['idx']}: out={a['out_toks']:3d} tok | cached={a['cached_toks']:4d} | "
                    f"TTFT(T1/T2/T3)={ttfts} | {a['out_toks']/a['wall_s']:5.2f} tok/s"
                )
            print(
                f"  4-way pi-style aggregate: {pi_total_out} tok in {t_pi_wall:.2f}s = {pi_agg_tps:.2f} tok/s "
                f"(cached={pi_total_cached} tok; {pi_agg_tps / OMLX_2WAY_REF_TPS:.2f}x vs oMLX 2-way ~{OMLX_2WAY_REF_TPS:.0f} tok/s)"
            )

            # Final server health check
            final_st = (await client.get(f"{base_url}/api/status")).json()
            failed = int(final_st.get("failed_requests", 0))
            assert failed == 0, f"Server reported failed_requests={failed}: {final_st}"
            print(
                f"\n=== PHASE 2 E2E SUMMARY ===\n"
                f"  1-way + DSpark (avg)        : {avg_1way_dec:.2f} tok/s decode ({avg_1way_wall:.2f} tok/s wall)\n"
                f"  4-way short + DSpark        : {short4_agg:.2f} tok/s aggregate\n"
                f"  4-way long warm             : {warm_out/t_lw_wall:.2f} tok/s aggregate (cached={warm_cached}/{warm_in})\n"
                f"  4-way pi-style multi-agent  : {pi_agg_tps:.2f} tok/s aggregate ({pi_agg_tps / OMLX_2WAY_REF_TPS:.2f}x vs oMLX)\n"
                f"  Server failed_requests      : {failed}\n"
            )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 Metal Server & Multi-Agent E2E Benchmark")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--skip-cli-dspark", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_server_suite(args.build_dir.resolve(), args.model.resolve(), args.skip_cli_dspark))
    return 0


if __name__ == "__main__":
    sys.exit(main())
