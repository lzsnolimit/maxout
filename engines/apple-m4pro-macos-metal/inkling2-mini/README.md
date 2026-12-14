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

> **DRAM floor of plain decode**: one token reads `3.02 GB` of weights. The floor is `3.02 GB / 265.4 GB/s = 11.4 ms` (`87.9 tok/s`). The measured `21.39 ms` at `pp512` is `53%` of the floor rate; about one third of each step is in kernels that read no weights.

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

### 4. Head-to-Head vs `oMLX` (Same Machine, 2026-12-12)

Same M4 Pro 48 GiB, each engine alone on the GPU, same prompts, greedy decoding, `256` output tokens for each stream. Script: `tests/metal/bench_vs_omlx.py` without the 6-way and 8-way cells. Each range is 3 runs; a new server process starts for each run. The concurrent cells are the mean of 2 rounds, the 1-way cell is the mean of 4 prompts.

- **Engine**: `12g-tight-dq6-pi` + `k8v4` (`--kv-mib 6144 --chunk 2048`, DSpark on). The build is a development build with the drafter confidence gate and the draft candidate table. These two changes are not in this commit. This commit gives `52 - 55 tok/s` in the 1-way cell.
- **`oMLX` tuned**: `oMLX` 0.8.4 with local tuning changes and settings, model `Inkling-2-Mini-oQ4e-a6h6-pi-mtp` (MLX quantization with MTP).
- **`oMLX` default**: `oMLX` 0.8.6rc1 with default settings, same model.

The weights are not the same quantization. The engine runs and the `oMLX` runs of the table are from two sessions on the same day.

| Metric | `oMLX` 0.8.6rc1 (default) | `oMLX` (tuned) | **Engine** | Engine vs tuned `oMLX` |
| :--- | :---: | :---: | :---: | :---: |
| 1-way decode | `56.4 - 57.8 tok/s` | `59.3 - 59.6 tok/s` | `58.9 - 59.9 tok/s` | Equal (mean `59.5` vs `59.5`) |
| 1-way TTFT | `443 - 476 ms` | `421 - 435 ms` | **`270 - 279 ms`** | `1.5x - 1.6x` faster |
| 2-way aggregate | `52.8 - 62.2 tok/s` | `61.8 - 63.9 tok/s` | `63.8 - 65.0 tok/s` | Ranges overlap: no proven difference |
| 4-way aggregate | `75.1 - 80.2 tok/s` (rounds `67 - 86`) | `84.1 - 84.5 tok/s` | **`87.8 - 88.5 tok/s`** | **`1.04x - 1.05x`** |
| 4-way TTFT | `1,187 - 1,237 ms` | `1,169 - 1,250 ms` | **`950 - 1,036 ms`** | `1.13x - 1.32x` faster |
| 4 cold prompts at the same time (30K tokens in total), prefill rate | `511 - 518 tok/s` | `485 - 486 tok/s` | **`518 - 527 tok/s`** | `1.06x - 1.09x` (equal to the default `oMLX`) |
| Same 4 prompts warm, mean TTFT | `1,907 - 2,111 ms` | `1,899 - 1,962 ms` | **`1,662 - 1,766 ms`** | `1.08x - 1.18x` faster |
| 4-way pi-agent aggregate | `45.3 - 48.2 tok/s` | `46.6 - 47.8 tok/s` | **`51.1 - 53.8 tok/s`** | **`1.07x - 1.15x`** |
| 4-way pi-agent turn 1 TTFT | `10,020 - 10,179 ms` | `10,431 - 10,784 ms` | **`3,127 - 3,313 ms`** | **`3.1x - 3.4x`** faster |
| 4-way pi-agent turn 2-3 TTFT | `839 - 1,091 ms` | `939 - 1,274 ms` | `705 - 1,106 ms` | Ranges overlap: no proven difference |

In the session of the engine runs, the tuned `oMLX` gave `53.3 - 59.1 tok/s` (1-way), `85.5 - 86.7 tok/s` (4-way) and `46.9 - 49.3 tok/s` (pi-agent) in 3 runs. Against those runs the 4-way lead is `1.01x - 1.03x`.

Reading: the engine is equal to the tuned `oMLX` for one stream and for 2 streams. It is ahead at 4 streams, in the pi-agent session and on the time to first token of a cold turn. The `oMLX` numbers of 2026-12-11 that were in this section before are removed: they came from a stale `oMLX` process and are not valid. The 6-way and 8-way cells have no valid `oMLX` numbers.

## Build & Run

```bash
# From repository root:
make test ENGINE=apple-m4pro-macos-metal/inkling2-mini

./build/apple-m4pro-macos-metal/inkling2-mini/ink4060_server \
  --model /path/to/ink4060-12g-tight-dq6-pi.ik4060 \
  --host 127.0.0.1 --port 18080 \
  --kv-mib 6144 --chunk 2048 --max-active 8 --resident-slots 8
```
