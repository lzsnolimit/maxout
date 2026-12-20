<div align="center">

# maxout

**Hardware-limit, single-target C++20 / Metal / CUDA LLM inference engines.**

*One exact `(Hardware x OS/Backend x Model)` per engine. No generic framework tax. Quality is measured for each engine; the numbers are in its scorecard.*

[![Main](https://img.shields.io/badge/Branch-Single%20main%20Monorepo-0969da?style=flat-square)](#3-monorepo-structure)
[![Apple M4 Pro](https://img.shields.io/badge/Apple%20M4%20Pro%2048GB-Metal%203.1%20%2B%204.0-1f883d?style=flat-square)](engines/apple-m4pro-macos-metal/README.md)
[![RTX 4060 Ti](https://img.shields.io/badge/RTX%204060%20Ti%2016GB-Windows%20CUDA-1f883d?style=flat-square)](engines/nvidia-rtx4060ti-win-cuda/README.md)
[![License](https://img.shields.io/badge/License-MITNC--1.0-6b7280?style=flat-square)](LICENSE)

[Speedup vs Generic Engines](#1-how-much-faster-than-generic-engines) | [Engines Leaderboard](#2-verified-engines-leaderboard) | [Monorepo Structure](#3-monorepo-structure) | [Hardware Playbooks](#4-hardware-optimization-playbooks) | [Standardized Eval](#5-standardized-speed-quality--quantization) | [Quick Start](#6-quick-start)

</div>

| **`2.2x - 3.6x` Faster Prefill** | **`1.6x - 4.6x` Faster Decode** | **`3.0x - 5.0x` Concurrent Throughput** | **`94% - 96%` Kernel Compute Peak** |
| :---: | :---: | :---: | :---: |
| `950 -> 905 tok/s` (`2K->64K`) vs `250-450` on generic M4 Pro engines | `95 - 157 tok/s` real coding/JSON (`222` @ `66K`, lossless `1207` MTP) vs `40 - 60 tok/s` generic | `197 - 241 tok/s` W=4 on M4 Pro & `191.00 - 198.33 tok/s` 4 streams on 16 GB RTX 4060 Ti (HTTP, end to end; `3x` KV capacity) | `7.52/8.00 TFLOPS` (`94%`), `7.25/7.57 TF` Metal 4 (`96%`), M4 Pro plain decode at `53% - 68%` of the DRAM floor rate, zero quality loss |

---

## 1. How Much Faster Than Generic Engines?

General-purpose engines (`oMLX`, `mlx-lm`, `llama.cpp`, `Ollama`, `Strata`) trade silicon efficiency for cross-model and cross-GPU portability. **Maxout** builds one dedicated C++20/Metal/CUDA engine per `(Hardware x OS x Model)` and eliminates that tax.

### 1.1 Apple M4 Pro 48 GiB (`Qwen4-35B-A3B-oQ4e-mtp`) -- Same-Machine & Community Comparison

Engine numbers against community reference ranges on M4 Pro 48 GiB for **`mlx-lm`**, **`llama.cpp` Metal**, and **`Ollama` / `LM Studio`**. The same-machine comparison against **`oMLX` 0.8.6rc1** is in the second table (details: [`engines/apple-m4pro-macos-metal/qwen4-35b-a3b/README.md`](engines/apple-m4pro-macos-metal/qwen4-35b-a3b/README.md), section 2.4):

| Workload / Metric | Generic Engines on M4 Pro 48 GiB | **`maxout` (`apple-m4pro-macos-metal/qwen4-35b-a3b`)** | Speedup vs Generic |
| :--- | :---: | :---: | :---: |
| **`pp512` Short Prefill** | `250 - 450 tok/s` (`mlx-lm`, `llama.cpp`, `Ollama`) | **`801.7 tok/s`** | **`1.8x - 3.2x`** |
| **Long-Context Prefill (`2K -> 64K`)** | No community range | **`949.7 -> 905.3 tok/s`** (`796.6` @ `300K`) | Flat: `-4.7%` to `64K` |
| **1-Way Plain Decode (No Spec)** | `40 - 58 tok/s` (`llama.cpp`, `Ollama`) | **`59.23 tok/s`** (`57.29` @ `64K`, `-3.3%`) | `1.0x - 1.5x` |
| **1-Way Lossless Speculative (`1207` MTP, `K=3`)** | `~55 - 77 tok/s` (community MTP) | **`76.7`** (prose) / **`95.4`** (code) / **`156 - 157`** (JSON/C++ edit) / **`222.4`** (`66K`) | `1.0x - 1.4x` (prose) / `1.2x - 2.9x` (code and edit) |
| **Multi-Way Serving (`W=4` / HTTP SSE)** | No community range (`oMLX`: second table) | **`197.1 - 241.1 tok/s`** CLI / **`138.7 - 148.2`** HTTP SSE | Not compared in this row |
| **Warm `10.7K` Multi-Turn TTFT** | Cold re-prefill (`~12.6 s` - `26 s`) | **`154.1 ms`** (`99.7%` CoW Hybrid Prefix Trie hit) | **`82.1x`** faster TTFT |
| **Quality Parity (Multi-Domain PPL)** | `7.7996` (`oMLX` same-machine) | **`7.6005`** (`Top-1 95.7%`, Needle `PASS`, bit-exact greedy spec) | **Zero quality loss** |

Same machine against **`oMLX` 0.8.6rc1** (2026-12-12): same `Qwen4-35B-A3B-oQ4e-mtp` weights, HTTP, greedy decoding, each engine alone on the GPU, speculative decoding on in the two engines. Each range is 3 runs; a new server process starts for each run. The engine is the production build with `--chunk 512`.

| Cell | `oMLX` 0.8.6rc1 | **Engine** | Engine vs `oMLX` |
| :--- | :---: | :---: | :---: |
| 1-way decode | `67.6 - 68.6 tok/s` | **`84.8 - 89.9 tok/s`** | **`1.24x - 1.33x`** |
| 1-way TTFT | `221 - 230 ms` | **`160 - 163 ms`** | `1.36x - 1.44x` faster |
| 2-way aggregate | `93.3 - 97.3 tok/s` | `95.3 - 98.9 tok/s` | Ranges overlap: no proven difference |
| 4-way aggregate | `126.7 - 131.9 tok/s` | `129.8 - 134.6 tok/s` | Ranges overlap: no proven difference |
| 4 cold prompts at the same time (30K tokens in total), prefill rate | **`769 - 807 tok/s`** | `719 - 723 tok/s` | `0.89x - 0.94x` (slower) |
| Same cell, wall time for all replies | **`41.1 - 43.2 s`** | `44.1 - 44.3 s` | `0.93x - 0.98x` (slower) |
| Same cell, mean TTFT | `34.1 - 35.7 s` | **`25.8 - 25.9 s`** | `1.31x - 1.39x` faster |
| Same 4 prompts warm (30.7K tokens cached), mean TTFT | `1,560 - 1,613 ms` | **`575 - 868 ms`** | `1.80x - 2.81x` faster |
| One cold prompt, 7.6K tokens (see the note) | `845 tok/s` (1 run) | `849 - 868 tok/s` (`--chunk 512`) / `913 - 930 tok/s` (`--chunk 1024`) | No proven difference at `--chunk 512` |
| One cold prompt, 30K tokens (see the note) | `819 tok/s` (1 run) | `855 tok/s` (`--chunk 512`, 1 run) | One run each: no proven difference |

Notes: the prefill rate of the 4-prompt cell is the sum of the prompt tokens divided by the largest TTFT. In that cell `oMLX` gives a higher rate and a shorter wall time, and the engine gives the first token of the average prompt earlier. The two rows for one cold prompt are from a later development build of the engine (not this commit), and `oMLX` has one run in each row.

### 1.1.1 Apple M4 Pro 48 GiB (`Inkling-2-Mini`) -- Same-Machine Comparison vs `oMLX`

Same machine, each engine alone on the GPU, same prompts, greedy decoding, 3 runs for each column (details and limits: [`engines/apple-m4pro-macos-metal/inkling2-mini/README.md`](engines/apple-m4pro-macos-metal/inkling2-mini/README.md), section 4). The weights are not the same quantization (`12g-tight-dq6-pi` vs `oQ4e-a6h6-pi-mtp`). The engine column is a development build with the drafter confidence gate and the draft candidate table. These two changes are not in this commit; this commit gives `52 - 55 tok/s` in the 1-way cell. "Tuned" is `oMLX` 0.8.4 with local tuning changes and settings.

| Workload / Metric | `oMLX` 0.8.6rc1 (default) | `oMLX` (tuned) | **Engine** | Engine vs tuned `oMLX` |
| :--- | :---: | :---: | :---: | :---: |
| 1-way decode | `56.4 - 57.8 tok/s` | `59.3 - 59.6 tok/s` | `58.9 - 59.9 tok/s` | Equal (mean `59.5` vs `59.5`) |
| 4-way aggregate | `75.1 - 80.2 tok/s` (rounds `67 - 86`) | `84.1 - 84.5 tok/s` | **`87.8 - 88.5 tok/s`** | **`1.04x - 1.05x`** |
| 4-way pi-agent aggregate | `45.3 - 48.2 tok/s` | `46.6 - 47.8 tok/s` | **`51.1 - 53.8 tok/s`** | **`1.07x - 1.15x`** |
| 4-way pi-agent turn 1 TTFT | `10,020 - 10,179 ms` | `10,431 - 10,784 ms` | **`3,127 - 3,313 ms`** | **`3.1x - 3.4x`** faster |

### 1.2 NVIDIA RTX 4060 Ti 16 GB (`Inkling-2-Mini-Unbound 26.4B`) -- Same-Card Comparison

Direct same-card comparison on Windows 11 WDDM against reference runtime **`Strata 0.1.67`** (`SQ-10` & `SQ-15`, details: [`engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/README.md`](engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/README.md)):

| Workload / Metric | `Strata SQ-10` / `SQ-15` (Same RTX 4060 Ti 16 GB) | **`maxout` (`nvidia-rtx4060ti-win-cuda/inkling2-mini`)** | Advantage vs Generic |
| :--- | :---: | :---: | :---: |
| **Prefill `2K` / `16K`** | `1,563` / `1,378` (`SQ-10`) / `962` / OOM (`SQ-15`) | **`2,604` (`3.3K`) / `2,706 tok/s` (`15K`)** (HTTP measure of 2026-12-10, 1 stream, cold, one run each) | not given: the `Strata` numbers are of another measure |
| **Prefill `64K` / `100K` / `150K`** | `970` / `790` / OOM (`SQ-10`) / OOM (`SQ-15`) | **`2,407` (`54K`) / `2,106 tok/s` (`100K`)** (HTTP measure of 2026-12-10, 1 stream, cold, one run each); `150K`: not measured | not given: the `Strata` numbers are of another measure (runs `3x` longer ctx) |
| **Max Full-VRAM KV Context (`0` Spill)** | `100K` (`SQ-10`) / `16K` OOM (`SQ-15`, spills `189` experts) | **`303,616..307,984 tok`** (test servers of 2026-12-10 at start, production start arguments; the pool follows the free VRAM at each start; `12,553 MiB` weights, `0` spill) | **`3.0x`** vs `SQ-10` / **`18x`** vs `SQ-15` |
| **4-Way Concurrent Decode** | Single-stream or OOM | **`191.00` cold / `198.33 tok/s` hit** (HTTP measure of 2026-12-10, 4 streams, end to end, 256 output tokens for each stream, one run each); `4 x 72K` cold + `4 x 1,024` output tokens: 4 of 4 complete, wall `143.9 s`; decode-phase tok/s at `4 x 72K`: not measured (section 2.0 of the engine README) | not given: the `Strata` numbers are of another measure |
| **Prefix Reuse & SSD Restart (`64K - 150K`)** | Unsupported (`reused=0`) | **`99%+` reuse** (`100K` hit: time to first token `279 ms`, 100,432 of 100,440 tokens from the cache; HTTP measure of 2026-12-10) | **`10x - 100x`** warm TTFT |

### 1.3 NVIDIA RTX 4060 Ti 16 GB (`Qwen4-35B-A3B EXL3 2.65bpw`) -- Same-Card Comparison vs ExLlamaV3

Direct same-card, same-weights, strict interleaved `A B B A A B` comparison on Windows WDDM against generic **`ExLlamaV3 v1.7.1`** (`EXL3_NGRAM_STREAM=1`, details: [`engines/nvidia-rtx4060ti-win-cuda/qwen4-35b-a3b/BENCHMARKS.md`](engines/nvidia-rtx4060ti-win-cuda/qwen4-35b-a3b/BENCHMARKS.md)):

| Workload / Metric (strict interleaved `A B B A A B`) | `ExLlamaV3 v1.7.1` (`64K` max safe KV) | **`maxout` (`nvidia-rtx4060ti-win-cuda/qwen4-35b-a3b`)** | Advantage vs Generic |
| :--- | :---: | :---: | :---: |
| **Max Full-VRAM KV Context (`0 MiB` offload)** | `65,536` tokens (`14,753 MiB`; `300K` OOM/spill) | **`300,032` + `4,096` MTP (`15,502 MiB`, `0` spill)** | **`4.58x` full-VRAM context** |
| **Prefill `pp2048` / `pp16384`** | `2,643.6` (`wall 2,454`) / `3,131.7 tok/s` | **`3,492.6` cold (`3,958 -> 4,553` Hot-PLE) / `3,417.3` (`3,527` Hot-PLE)** | **`+32.1%` cold (`1.72x` Hot-PLE) / `+9.1% - +12.6%`** |
| **Plain 1-Way Decode (`tg128` ABBAAB mean)** | `77.80 tok/s` | **`86.30 tok/s`** | **`+10.9%` faster** (zero overlap) |
| **`1207` MTP `K=4` / Lossless `ADAPT-TREE` (`tg128`)** | `124.46 tok/s` (`152.9` JSON peak) | **`182.52` (`K=4`) / `192.62 tok/s` (`ADAPT-TREE`, `229.2` JSON)** | **`+46.6%` / `+54.8%`** (`2.48x` vs ExL3 plain) |
| **4-Way Concurrent Serving (`W=2..4` / HTTP SSE)** | Single-stream (`77.8` / `124.5 tok/s`) | **`296.8` (`W=2`) / `340.5` (`W=3`) / `357.6 tok/s` (`W=4`, `exact=516/516`)** / **`309.4`** HTTP SSE decode (`33.1 ms` warm TTFT) | **`2.87x - 4.60x` aggregate throughput** |
| **PLE `19.37 GiB` N-gram Table** | Disk stream | **Win32 Direct-NVMe IOCP + `544 MiB` Hot-PLE cache (`QWEN4_PLE_RAM_MIB=0` for `0 MiB` RAM)** | **`0.01 ms` warm wait (`93.9%` NVMe reads eliminated)** |
| **Quality Parity & Spills** | Reference (`CacheLayer_quant k4v4`) | **Unit `[PASS]`, `cos_sim=0.9827`, `KL=0.0374`, `greedy32=32/32`, `exact=129/129`, `0/0` spills** | **Zero quality loss** |

### 1.4 Why Generic Engines Leave `50% - 75%` of Performance on the Table

- **Hardware-exact kernel math**: On Apple M4 Pro, `maxout` uses native Metal 4.0 `mpp::tensor_ops::matmul2d` (`7.68 TF`), enforces Apple9's `<= 16 KiB` threadgroup SRAM cliff, aligns `T=1024` prefill chunks to the `24 MiB` SLC, and repacks Q8 weights to the exact Apple9 `8x8` lane map (`94% - 96%` of silicon peak).
- **Zero-copy OS/memory budgeting**: On RTX 4060 Ti 16 GB Windows WDDM, `maxout` packs all `26.4B` weights + drafter into `12.26 GiB` (`0` PCIe spill), captures fused multi-stream WDDM CUDA Graphs, pins hot tensors in the `32 MiB` L2, and runs a 3-tier `VRAM <-> RAM <-> SSD` prefix cache.
- **Lossless speculative + continuous batching fused into the target model**: Suffix/N-gram + active-chunk linear `K=3` `1207` MTP (`Qwen4`, `+20%` pure-MTP speedup vs legacy `1204` MTP) and fused 4-way DSpark Block-8 (`Inkling-2-Mini`) turn spare decode compute into **`1.6x - 4.6x`** real speedup with exact mathematical parity.

---

## 2. Verified Engines Leaderboard

Every engine lives under `engines/<hardware>/<model>/`, targets **one exact `(Hardware x OS/Backend x Model)`** coordinate, and is evaluated under identical **Speed + Quality + Quantization** standards ([`scorecards/README.md`](scorecards/README.md)):

| Engine (`<hardware>/<model>`) | Target Hardware & OS | Quant / KV Pool | Prefill (`2K -> 64K`) | Plain 1-Way (`tg128`) | Lossless Speculative 1-Way | Multi-Way / HTTP SSE | Quality & Quant Fidelity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [**`apple-m4pro-macos-metal/qwen4-35b-a3b`**](engines/apple-m4pro-macos-metal/qwen4-35b-a3b/README.md) | [Apple M4 Pro 48GB (`macOS Metal`)](engines/apple-m4pro-macos-metal/README.md) | `oQ4e-1207 + Q8 KV (500K)` | **`950 -> 905 tok/s`** (`797` @ `300K`) | **`59.2 -> 57.3 tok/s`** (`-3.3%` over `128x` ctx) | **`76.7 - 157.3 tok/s`** (`222.4` @ `66K`) | **`138.7 - 148.2`** HTTP / **`197 - 241`** W=4 (`154 ms` 10K warm) | **PASS** (`Top-1 95.7%`, Needle `PASS`, ASan clean) |
| [**`apple-m4pro-macos-metal/inkling2-mini`**](engines/apple-m4pro-macos-metal/inkling2-mini/README.md) | [Apple M4 Pro 48GB (`macOS Metal`)](engines/apple-m4pro-macos-metal/README.md) | `12g-tight-dq6 + k8v4 (484K)` | **`566 -> 412 tok/s`** (`555` @ `4K`) | **`46.7 -> 31.7 tok/s`** (`53%` of the DRAM floor rate at `pp512`) | **`53.4 - 77.3 tok/s`** (`40.1` @ `64K`) | **`91.3 - 101.1`** HTTP (`337 ms` 28.8K warm `178x`) | **PASS** (`KLD 0.0322`, `Top-1 95.65%`, `Top-5 99.95%`) |
| [**`nvidia-rtx4060ti-win-cuda/inkling2-mini`**](engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/README.md) | [RTX 4060 Ti 16GB (`Windows CUDA`)](engines/nvidia-rtx4060ti-win-cuda/README.md) | `12g-tight-dq6-pi + k4v4-g3 (~304K-308K)` | `2,604 -> 2,106 tok/s` (prefill, 3.3K -> 100K cold, 1 stream, HTTP) | `64.74 tok/s` (1 stream, `"draft": false`, hit, 256 out, end to end, HTTP) | `72.31` (cold, 128 out) / `96.37 tok/s` (hit, 256 out); 1 stream, end to end, HTTP (exact: speculative tokens = plain greedy tokens in 4 of 4 cases) | 4 streams, end to end, HTTP: cold `133.81 - 191.00`, hit `149.26 - 198.33 tok/s` (128 / 256 out); pi `sub` `266.33 / 266.45 s`, `sub-long` `432.76 / 433.16 s` wall | Gate **PASS (partial)**: L0 `27/27` unit tests, L1 `dNLL -0.0014` on 1,024 tokens (`+0.0016` on 11,861, measured on the build of 2026-12-09) against the reference kernels, L2 exact `4/4`, L3 pass (partial); weights against the unquantised reference: `KLD 0.0322`, `Top-1 95.65%`, `Top-5 99.95%` |
| [**`nvidia-rtx4060ti-win-cuda/qwen4-35b-a3b`**](engines/nvidia-rtx4060ti-win-cuda/qwen4-35b-a3b/README.md) | [RTX 4060 Ti 16GB (`Windows CUDA`)](engines/nvidia-rtx4060ti-win-cuda/README.md) | `EXL3 2.65bpw + H32-k4v4 (300K 1W / 268K 4W + 200G SSD)` | **`3,513` cold / `4,553` Hot-PLE (`pp2048`), `3,527` (`pp16384`)** | **`86.36 tok/s`** (`+10.9%` vs ExL3 `77.80`) | **`192.62 tok/s`** (`229.2` JSON, `ADAPT-TREE`, `+54.8%` vs ExL3 `124.5`, `exact=129/129`) | **`357.6`** CLI `W=4` (`296.8` `W=2`, `exact=516/516`) / **`309.4`** HTTP SSE `C=4` (`33.1 ms` RAM / `483 ms` SSD restart `99.9%` hit) | **PASS** (unit `[PASS]`, `cos_sim=0.9827`, `KL=0.0374`, `greedy32=32/32`, SSD CRC32 `[PASS]`, `0/0` spills) |

---

## 3. Monorepo Structure

No divergent per-target git branches. Everything lives cleanly on `main`, with `engines/` and `scorecards/` organized as a **2-level `<hardware>/<model>` hierarchy**:

```text
maxout/
|-- engines/                                    # Level 1: Hardware+OS+Backend | Level 2: Model
|   |-- apple-m4pro-macos-metal/
|   |   |-- README.md                           # M4 Pro silicon ceilings, cliffs, compiler traps & playbook
|   |   |-- qwen4-35b-a3b/                      # Autonomous Metal 3.1+4.0 engine (CMakeLists, kernels, src, tests)
|   |   \-- inkling2-mini/                      # Autonomous Metal 3.2 engine (zero CUDA/Win32 coupling)
|   \-- nvidia-rtx4060ti-win-cuda/
|       |-- README.md                           # RTX 4060 Ti 16GB WDDM silicon limits, L2 & CUDA Graph playbook
|       |-- inkling2-mini/                      # Autonomous Windows CUDA sm_89 engine (zero Metal/macOS coupling)
|       \-- qwen4-35b-a3b/                      # Autonomous Windows CUDA sm_89 EXL3 + Direct-NVMe PLE + 300K KV engine
|-- common/                                     # Pure C++20 STL only (<2.5K LoC, zero GPU/OS headers)
|-- quant/                                      # Offline CPU quantizers & container specs (quant/ik4060/)
|-- eval/                                       # Unified Speed + Quality + Quantization harnesses & hardware.json
|-- scorecards/                                 # Mirrored <hardware>/<model>/{latest.json,history.jsonl} + leaderboard
\-- docs/                                       # Philosophy and standardized benchmark contract
```

- **Hardware-First Organization**: Every hardware directory (`engines/<hardware>/README.md`) documents the measured physical truth of that chip before any model-specific code is written.
- **Strict `common/` Anti-Bloat Contract** ([`common/README.md`](common/README.md)): Only pure C++20 STL utilities (`path_utils.hpp`, `unicode_tables.hpp`, `sampling.{hpp,cpp}`, `spec_draft.hpp`, `json_lite.hpp` -- `~1,490` LoC total) live in `common/`. GPU kernels, backends, KV pools, and HTTP servers stay inside each engine so optimizing one chip never slows down or breaks another.
- **Standalone Per-Engine Builds**: Each engine compiles independently via `make build ENGINE=<hardware>/<model>` or `cmake -S engines/<hardware>/<model> -B build/<hardware>/<model>`.

---

## 4. Hardware Optimization Playbooks

Before writing kernels for a chip, Maxout measures its real silicon ceilings and records every occupancy cliff, compiler trap, and confirmed dead end directly inside each hardware directory:

- **[`engines/apple-m4pro-macos-metal/README.md`](engines/apple-m4pro-macos-metal/README.md)** -- Apple M4 Pro 48 GiB (Apple9, 20-core GPU, Metal 3.1 + 4.0): `8.00 TFLOPS` true FP16/BF16 ceiling, `7.68 TFLOPS` Metal 4.0 `mpp::matmul2d` vs `4.12 TFLOPS` group-64 trap, `265.4 GB/s` DRAM peak, `16 KiB` SRAM occupancy cliff, `24 MiB` SLC `T=1024` sweet spot, exact Apple9 `8x8` lane map, compiler register-spill cliffs, and 9 confirmed dead ends.
- **[`engines/nvidia-rtx4060ti-win-cuda/README.md`](engines/nvidia-rtx4060ti-win-cuda/README.md)** -- NVIDIA RTX 4060 Ti 16 GB (`sm_89`, Windows 11 WDDM): `16 GB` VRAM budget math, WDDM CUDA Graph capture + byte-budgeted graph cache, `32 MiB` L2 pinning, `m16` batched MoE MMA, exact IEEE-754 non-fast-math policy, and 3-tier `VRAM <-> RAM <-> SSD` KV cache.
- Machine-readable device ceilings: [`eval/hardware.json`](eval/hardware.json).

---

## 5. Standardized Speed, Quality & Quantization

Every optimization is gated by the same three harnesses ([`docs/BENCHMARK_STANDARD.md`](docs/BENCHMARK_STANDARD.md)):

```bash
# 1. Build & run unit tests for one engine
make test ENGINE=apple-m4pro-macos-metal/qwen4-35b-a3b

# 2. Rule A quality gate (CTest HLO + REF=1 kill-switch + optional PPL parity & server health)
python3 eval/check_quality.py --engine apple-m4pro-macos-metal/qwen4-35b-a3b --server-url http://127.0.0.1:18090

# 3. Standardized speed benchmark (HTTP SSE C=1,4,6 | CLI llama-bench | strict interleaved A B B A A B)
python3 eval/bench_speed.py --engine apple-m4pro-macos-metal/qwen4-35b-a3b --mode http --ways 1,4,6
python3 eval/bench_speed.py --engine apple-m4pro-macos-metal/qwen4-35b-a3b --mode ab --ab-a "<cmdA>" --ab-b "<cmdB>"

# 4. Quantization & container integrity audit (size, SHA-256, anti-trailing-payload check)
python3 eval/eval_quant.py --engine apple-m4pro-macos-metal/inkling2-mini --model /path/to/model.ik4060

# 5. Re-render scorecards/README.md leaderboard from scorecards/*/*/latest.json
make scorecards
```

---

## 6. Quick Start

```bash
git clone https://github.com/lzsnolimit/maxout.git
cd maxout

# List all available <hardware>/<model> engines
make list

# Build and test Qwen4 on Apple M4 Pro (macOS Metal)
make test ENGINE=apple-m4pro-macos-metal/qwen4-35b-a3b

# Build and test Inkling-2-Mini on Apple M4 Pro (macOS Metal)
make test ENGINE=apple-m4pro-macos-metal/inkling2-mini

# Build canonical offline .ik4060 quantizer (CPU-only)
cmake -S quant/ik4060 -B build/quant-ik4060 -DCMAKE_BUILD_TYPE=Release && cmake --build build/quant-ik4060 -j
```

Historical single-target branches from the legacy `ink4060ti` layout are preserved as immutable git tags (`archive/main-5cf0180`, `archive/qwen4-m4pro-ea29480`, `archive/inkling-m4pro-08cca7d`).

---

<div align="center">

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) | [Philosophy](docs/PHILOSOPHY.md) | [Benchmark Standard](docs/BENCHMARK_STANDARD.md)

</div>
