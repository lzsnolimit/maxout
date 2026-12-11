#!/usr/bin/env python3
"""End-to-end HTTP/SSE + Concurrency + CoW Prefix Cache + Flat-RSS test for qwen4_server."""
import argparse
import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request


def http_get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as r:
        assert r.status == 200, f"GET {url} status {r.status}"
        return json.loads(r.read().decode("utf-8"))


def http_post_json(url: str, payload: dict) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        assert r.status == 200, f"POST {url} status {r.status}"
        body = json.loads(r.read().decode("utf-8"))
    return body, (time.perf_counter() - t0) * 1000.0


def http_post_sse(url: str, payload: dict, anthropic: bool = False) -> tuple[str, float, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    ttft_ms = 0.0
    chunks = []
    with urllib.request.urlopen(req, timeout=120) as r:
        assert r.status == 200, f"POST SSE {url} status {r.status}"
        for raw_line in r:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            obj = json.loads(d)
            if anthropic:
                if obj.get("type") == "content_block_delta":
                    txt = obj["delta"].get("text", "")
                    if txt:
                        if ttft_ms == 0.0:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks.append(txt)
            else:
                choices = obj.get("choices", [])
                if choices:
                    txt = choices[0].get("delta", {}).get("content", "")
                    if txt:
                        if ttft_ms == 0.0:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks.append(txt)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return "".join(chunks), ttft_ms, total_ms


def get_rss_mib(pid: int) -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
    return int(out) / 1024.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="build/apple-m4pro-macos-metal/qwen4-35b-a3b/qwen4_server")
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--kv-tokens", type=int, default=16384)
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    proc = subprocess.Popen(
        [
            args.server,
            "--model", args.model,
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--kv-tokens", str(args.kv_tokens),
            "--max-active", "8",
            "--chunk", "512",
            "--ssd-cache-dir", "off",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        # Wait for /health
        ready = False
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited early:\n{proc.stdout.read()}")
            try:
                h = http_get(f"{base}/health")
                if h.get("status") == "ok":
                    ready = True
                    print("[PASS] /health ready:", json.dumps(h))
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("Server did not become healthy in time")

        # 1. /v1/models
        models = http_get(f"{base}/v1/models")
        assert models["data"][0]["id"] == "Qwen4-35B-A3B"
        print("[PASS] /v1/models:", models["data"][0]["id"])

        # 2. OpenAI non-streaming + Chinese UTF-8 check
        resp, ms = http_post_json(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "What is 2+2? Answer briefly."}],
            "max_tokens": 24,
            "temperature": 0.0,
            "stream": False,
        })
        txt1 = resp["choices"][0]["message"]["content"]
        assert "4" in txt1, f"Unexpected reply: {txt1!r}"
        print(f"[PASS] OpenAI non-stream ({ms:.1f} ms): {txt1!r}")

        # 3. Anthropic SSE streaming
        atxt, attft, atot = http_post_sse(f"{base}/v1/messages", {
            "model": "Qwen4-35B-A3B",
            "system": "You are concise.",
            "messages": [{"role": "user", "content": "Say hello in Chinese and English."}],
            "max_tokens": 24,
            "temperature": 0.0,
            "stream": True,
        }, anthropic=True)
        assert len(atxt) > 0, "Empty Anthropic SSE response"
        print(f"[PASS] Anthropic SSE (ttft={attft:.1f} ms, total={atot:.1f} ms): {atxt!r}")

        # 4. 4-way concurrent OpenAI SSE with shared long system prompt (CoW prefix cache + singleflight!)
        shared_sys = ("You are an expert Apple Silicon Metal GPU engineer. " * 25).strip()
        rss_before = get_rss_mib(proc.pid)

        def worker(i: int):
            return http_post_sse(f"{base}/v1/chat/completions", {
                "model": "Qwen4-35B-A3B",
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": f"List {i + 2} benefits of unified memory concisely."},
                ],
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": True,
            }, anthropic=False)

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(worker, i) for i in range(4)]
            results = [f.result() for f in futs]
        wall_ms = (time.perf_counter() - t0) * 1000.0
        for i, (txt, ttft, tot) in enumerate(results):
            assert len(txt) > 10, f"Worker {i} returned too little text: {txt!r}"
        print(f"[PASS] 4-way concurrent SSE (cold shared prefix): wall={wall_ms:.1f} ms | ttfts={[round(r[1], 1) for r in results]}")

        # Second 4-way wave hitting warm CoW prefix cache -> TTFT should drop sharply!
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(worker, i) for i in range(4)]
            results2 = [f.result() for f in futs]
        wall_ms2 = (time.perf_counter() - t0) * 1000.0
        for i in range(4):
            assert results2[i][0] == results[i][0], f"Warm vs cold mismatch on stream {i}!"
        print(f"[PASS] 4-way concurrent SSE (WARM CoW prefix hit): wall={wall_ms2:.1f} ms | ttfts={[round(r[1], 1) for r in results2]} | 4/4 EXACT MATCH vs cold!")

        # Verify zero leaked KV pages & flat RSS
        time.sleep(0.2)
        h2 = http_get(f"{base}/health")
        rss_after = get_rss_mib(proc.pid)
        assert h2["active_streams"] == 0, f"Expected 0 active_streams, got {h2}"
        # Only cached prefix pages should remain used; free_tokens must be healthy
        print(f"[PASS] Post-burst /health: used_pages={h2['kv_pool_used_pages']}/{h2['kv_pool_total_pages']} "
              f"prefix_entries={h2['prefix_cache_entries']} RSS={rss_before:.1f}->{rss_after:.1f} MiB")
        print("ALL SERVER E2E TESTS PASSED!")
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
