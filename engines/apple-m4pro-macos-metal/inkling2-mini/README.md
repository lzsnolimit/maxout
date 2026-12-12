# Inkling-2-Mini on Apple M4 Pro 48 GiB (macOS Metal)

Dedicated C++20 / Metal 3.2 engine for **Inkling-2-Mini-Unbound** (`26.4B` Looped MoE, `48` layer visits/token via `3x` middle-core loop, Vision, DSpark Block-8) hand-tuned for **Apple M4 Pro (20-core GPU, 48 GiB Unified Memory)**.

## Standard Benchmark Results (Apple M4 Pro 48 GiB, macOS 26.4)

Profile: `ink4060-12g-tight-dq6-pi.ik4060`, `--kv-mib 6144 --chunk 2048`, `KV=bf16swa+k8v4`, **`483,952 tok`** GPU KV pool (`0` host spill).

### 1. `llama-bench` Style (`pp` & `tg128`, Plain vs DSpark Block-8)

| Context Length | `pp` Prefill (tok/s) | `pp` Time | `tg128` Plain | Plain TPOT | `tg128` DSpark Block-8 | DSpark TPOT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pp512`** (`d = 512`, cold first) | `322.8 - 394.3` | `1.30 - 1.59 s` | **`46.74 tok/s`** | `21.39 ms/tok` | **`77.26 tok/s`** (`3.00/rnd`) | `12.94 ms/tok` |
| **`pp2048`** (`d = 2K`) | **`566.4`** | `3.62 s` | **`45.19 tok/s`** | `22.13 ms/tok` | -- | -- |
| **`pp4096`** (`d = 4K`) | **`555.3`** | `7.38 s` | **`44.58 tok/s`** | `22.43 ms/tok` | **`62.81 tok/s`** (`2.58/rnd`) | `15.92 ms/tok` |
| **`pp8192`** (`d = 8K`) | **`539.2`** | `15.19 s` | **`43.50 tok/s`** | `22.99 ms/tok` | -- | -- |
| **`pp16384`** (`d = 16K`) | **`515.4`** | `31.79 s` | **`41.30 tok/s`** | `24.22 ms/tok` | **`47.72 tok/s`** (`2.19/rnd`) | `20.96 ms/tok` |
| **`pp32768`** (`d = 32K`) | **`462.9`** | `70.79 s` | **`37.13 tok/s`** | `26.93 ms/tok` | -- | -- |
| **`pp65536`** (`d = 64K`) | **`411.7`** | `159.19 s` | **`31.69 tok/s`** | `31.55 ms/tok` | **`40.13 tok/s`** (`+26.6%`) | `24.92 ms/tok` |

### 2. Real-Workload DSpark & Adaptive 1-4 Way Joint Speculative Batching (`--test-dspark`)

| Workload | Plain 1-Way | Fused DSpark Output | Per-Stream Speed | Tokens / Round |
| :--- | :---: | :---: | :---: | :---: |
| **1-Way `code` (Adapt-K)** | `46.66 tok/s` | **`53.39 tok/s`** (`1.14x`) | `53.39 tok/s` | `3.01` |
| **1-Way `math` (Adapt-K)** | `46.50 tok/s` | **`53.72 tok/s`** (`1.16x`) | `53.72 tok/s` | `3.08` |
| **2-Way Joint (`code+math` / `code x2`)** | -- | **`63.59 - 66.43 tok/s`** | `31.8 - 33.2 tok/s` | `4.85 - 4.93` |
| **3-Way Joint (`mixed` / `code x3`)** | -- | **`76.30 - 77.49 tok/s`** | `25.4 - 25.8 tok/s` | `7.56 - 7.99` |
| **4-Way Joint (`mixed x4` / `code x4`)** | -- | **`82.72 - 93.52 tok/s`** | `20.7 - 23.4 tok/s` | `10.12 - 11.09` |

### 3. OpenAI HTTP SSE Serving (`POST /v1/chat/completions`, `stream: true`)

| Scenario | Prompt Tokens | Cached Tokens | TTFT (p50) | TPOT / ITL (p50) | Per-Stream Decode | Aggregate Output (E2E) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C=1` Short Coding** | `~40` | `0` | **`358.9 ms`** | **`17.13 ms/tok`** | **`58.36 tok/s`** | `50.40 tok/s` |
| **`C=4` Concurrent HTTP SSE** | `4 x ~40` | shared sys | **`441.4 ms`** | `40.41 ms/tok` | `24.74 tok/s` | **`91.30 tok/s`** |
| **`C=6` Concurrent HTTP SSE** | `6 x ~40` | shared sys | **`628.0 ms`** | `54.86 ms/tok` | `18.23 tok/s` | **`101.09 tok/s`** |
| **`C=1` Cold -> Warm `1.6K` Multi-Turn** | `1,622` | **`1,584` (`97.7%`)** | `3,090 ->` **`275.4 ms` (`11.2x`)** | `17.29 ms/tok` | `57.82 tok/s` | -- |
| **`C=1` Cold -> Warm `12.2K` Multi-Turn** | `12,198` | **`12,160` (`99.7%`)** | `23,434 ->` **`301.5 ms` (`77.7x`)** | `20.49 ms/tok` | `48.82 tok/s` | -- |
| **`C=1` Cold -> Warm `28.8K` Multi-Turn** | `28,838` | **`28,800` (`99.9%`)** | `60,205 ->` **`337.1 ms` (`178.6x`)** | `23.93 ms/tok` | `41.79 tok/s` | -- |

### 4. Head-to-Head vs `oMLX` (Same Machine, 2026-12-11)

Same M4 Pro 48 GiB, run one after the other (each engine alone on the GPU), same prompts, greedy decoding, `256` output tokens per stream. Script: `tests/metal/bench_vs_omlx.py`. The engine runs `12g-tight-dq6-pi` + `k8v4` (`--kv-mib 6144 --chunk 2048`, DSpark on). `oMLX` runs `Inkling-2-Mini-oQ4e-a6h6-pi-mtp` (its own MLX quantization with MTP) with its production settings. The weights are not the same quantization. One run of each cell; the concurrent cells are the mean of 2 rounds, the 1-way cell the mean of 4 prompts.

| Metric | `oMLX` | **Engine** | Engine vs `oMLX` |
| :--- | :---: | :---: | :---: |
| 1-way decode | `59.95 tok/s` | `52.38 tok/s` | `0.87x` (slower) |
| 1-way TTFT | `421.6 ms` | **`290.1 ms`** | `1.45x` faster |
| 2-way aggregate | `63.87 tok/s` | `64.76 tok/s` | `1.01x` |
| 4-way aggregate (TTFT) | `86.73 tok/s` (`1181 ms`) | **`89.45 tok/s`** (`908 ms`) | `1.03x` (`1.30x` faster TTFT) |
| 6-way aggregate (TTFT) | `78.95 tok/s` (`4867 ms`) | **`99.82 tok/s`** (`1039 ms`) | **`1.26x`** (`4.68x` faster TTFT) |
| 8-way aggregate (TTFT) | `86.80 tok/s` (`7072 ms`) | **`114.14 tok/s`** (`1211 ms`) | **`1.31x`** (`5.84x` faster TTFT) |
| 4 x 8K long cold prefill | `491.8 tok/s` | **`531.0 tok/s`** | `1.08x` |
| 4 x 8K long warm decode (TTFT) | `58.98 tok/s` (`1907 ms`) | `63.36 tok/s` (`1932 ms`) | `1.07x` (TTFT equal) |
| 4-way pi-agent aggregate | `47.13 tok/s` | **`51.12 tok/s`** | `1.08x` |
| 4-way pi-agent turn 1 TTFT | `10,690 ms` | **`3,141 ms`** | **`3.40x`** faster |
| 4-way pi-agent turn 2-3 TTFT | `1,178 ms` | **`877 ms`** | `1.34x` faster |

Reading: the engine is slower than `oMLX` for one stream (`MTP` on `oMLX` is strong at `M = 1`). It is equal at 2 to 4 streams, and ahead at 6 to 8 streams (`1.26x - 1.31x` throughput) and on time to first token everywhere except the warm long-context cell.

## Build & Run

```bash
# From repository root:
make test ENGINE=apple-m4pro-macos-metal/inkling2-mini

./build/apple-m4pro-macos-metal/inkling2-mini/ink4060_server \
  --model /path/to/ink4060-12g-tight-dq6-pi.ik4060 \
  --host 127.0.0.1 --port 18080 \
  --kv-mib 6144 --chunk 2048 --max-active 8 --resident-slots 8
```
