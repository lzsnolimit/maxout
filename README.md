<div align="center">

# pinpoint

**Hardware-limit, single-target C++20 / Metal / CUDA LLM inference engines.**

*One exact `(Model x Hardware x OS)` per engine. No generic framework tax. Zero quality loss.*

[![Main](https://img.shields.io/badge/Branch-Single%20main%20Monorepo-0969da?style=flat-square)](#2-monorepo-structure)
[![Apple M4 Pro](https://img.shields.io/badge/Apple%20M4%20Pro%2048GB-Metal%203.1%20%2B%204.0-1f883d?style=flat-square)](docs/hardware/apple-m4pro-macos.md)
[![RTX 4060 Ti](https://img.shields.io/badge/RTX%204060%20Ti%2016GB-Windows%20CUDA-1f883d?style=flat-square)](docs/hardware/nvidia-rtx4060ti-win.md)
[![License](https://img.shields.io/badge/License-Apache--2.0-6b7280?style=flat-square)](LICENSE)

[Engines Leaderboard](#1-verified-engines-leaderboard) | [Monorepo Structure](#2-monorepo-structure) | [Standardized Eval](#3-standardized-speed--quality--quantization) | [Hardware Guides](#4-measured-hardware-ceilings) | [Quick Start](#5-quick-start)

</div>

---

## 1. Verified Engines Leaderboard

Every engine targets **one exact `(Model x Hardware x OS)`** coordinate and is evaluated under identical **Speed + Quality + Quantization** standards ([`scorecards/README.md`](scorecards/README.md)):

| Engine | Target Hardware & OS | Quant / KV Pool | Prefill (`2K -> 64K`) | Plain 1-Way (`tg128`) | Lossless Speculative 1-Way | Multi-Way / HTTP SSE | Quality & Quant Fidelity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [**`qwen4-35b-a3b--m4pro-mac-metal`**](engines/qwen4-35b-a3b--m4pro-mac-metal/README.md) | Apple M4 Pro 48GB (`macOS Metal 3.1+4.0`) | `oQ4e + Q8 KV (500K)` | **`950 -> 905 tok/s`** (`797` @ `300K`) | **`59.2 -> 57.3 tok/s`** (`-3.3%` over `128x` ctx) | **`76.5 - 150.0 tok/s`** (`217.1` @ `66K`) | **`138.7 - 148.2`** HTTP / **`194 - 241`** W=4 (`154 ms` 10K warm) | **PASS** (`Top-1 95.7%`, Needle `PASS`, ASan clean) |
| [**`inkling2-mini--m4pro-mac-metal`**](engines/inkling2-mini--m4pro-mac-metal/README.md) | Apple M4 Pro 48GB (`macOS Metal 3.2`) | `12g-tight-dq6 + k8v4 (484K)` | **`566 -> 412 tok/s`** (`555` @ `4K`) | **`46.7 -> 31.7 tok/s`** | **`53.4 - 77.3 tok/s`** (`40.1` @ `64K`) | **`91.3 - 101.1`** HTTP (`337 ms` 28.8K warm `178x`) | **PASS** (`KLD 0.0322`, `Top-1 95.65%`, `Top-5 99.95%`) |
| [**`inkling2-mini--rtx4060ti-win-cuda`**](engines/inkling2-mini--rtx4060ti-win-cuda/README.md) | RTX 4060 Ti 16GB (`Windows CUDA sm_89`) | `12g-tight + k4v4-g3 (312K)` | **`1,956 -> 1,497 tok/s`** (`1,136` @ `150K`) | **`50.8 -> 46.0 tok/s`** | **`53 - 68 tok/s`** (`46 - 55` @ `64K`) | **`89.1 - 111.6`** W=4 live (`161.3` CLI fused) | **PASS** (`KLD 0.0216`, `Top-1 96.9%`, `Top-5 100%`) |

---

## 2. Monorepo Structure

No more divergent per-target git branches. Everything lives cleanly on `main` in **6 top-level directories**:

```text
pinpoint/
|-- engines/                                # 100% autonomous per (Model x Hardware x OS)
|   |-- qwen4-35b-a3b--m4pro-mac-metal/     # Own CMakeLists.txt, engine.json, kernels/, src/, tools/, tests/
|   |-- inkling2-mini--m4pro-mac-metal/     # Pure macOS Metal (zero CUDA/Win32 build coupling)
|   \-- inkling2-mini--rtx4060ti-win-cuda/  # Pure Windows CUDA sm_89 (zero Metal/macOS coupling)
|-- common/                                 # Pure C++20 STL only (<2.5K LoC, zero GPU/OS headers)
|-- quant/                                  # Offline CPU quantizers & container specs (quant/ik4060/)
|-- eval/                                   # Unified Speed + Quality + Quantization harnesses & hardware.json
|-- scorecards/                             # Machine-readable latest.json + history.jsonl + leaderboard
\-- docs/                                   # Philosophy, benchmark standard, and measured hardware guides
```

- **Strict `common/` Anti-Bloat Contract** ([`common/README.md`](common/README.md)): Only pure C++20 STL utilities (`path_utils.hpp`, `unicode_tables.hpp`, `sampling.{hpp,cpp}`, `spec_draft.hpp`, `json_lite.hpp` -- `~1,490` LoC total) live in `common/`. GPU kernels, backends, KV pools, and HTTP servers stay inside each engine so optimizing one chip never slows down or breaks another.
- **Standalone Per-Engine Builds**: Each engine compiles independently via `make build ENGINE=<id>` or `cmake -S engines/<id> -B build/<id>`.

---

## 3. Standardized Speed, Quality & Quantization

Every optimization is gated by the same three harnesses ([`docs/BENCHMARK_STANDARD.md`](docs/BENCHMARK_STANDARD.md)):

```bash
# 1. Build & run unit tests for one engine
make test ENGINE=qwen4-35b-a3b--m4pro-mac-metal

# 2. Rule A quality gate (CTest HLO + REF=1 kill-switch + optional PPL parity & server health)
python3 eval/check_quality.py --engine qwen4-35b-a3b--m4pro-mac-metal --server-url http://127.0.0.1:18090

# 3. Standardized speed benchmark (HTTP SSE C=1,4,6 | CLI llama-bench | strict interleaved A B B A A B)
python3 eval/bench_speed.py --engine qwen4-35b-a3b--m4pro-mac-metal --mode http --ways 1,4,6
python3 eval/bench_speed.py --engine qwen4-35b-a3b--m4pro-mac-metal --mode ab --ab-a "<cmdA>" --ab-b "<cmdB>"

# 4. Quantization & container integrity audit (size, SHA-256, anti-trailing-payload check)
python3 eval/eval_quant.py --engine inkling2-mini--m4pro-mac-metal --model /path/to/model.ik4060

# 5. Re-render scorecards/README.md leaderboard from scorecards/*/latest.json
make scorecards
```

---

## 4. Measured Hardware Ceilings

Before writing kernels for a chip, Pinpoint measures its true silicon limits and records every occupancy cliff, compiler trap, and confirmed dead end:

- **Apple M4 Pro 48 GiB (Apple9, 20-core GPU, Metal 3.1 + Metal 4.0)**: [`docs/hardware/apple-m4pro-macos.md`](docs/hardware/apple-m4pro-macos.md) (`8.00 TFLOPS` true FP16/BF16 ceiling, `7.68 TFLOPS` Metal 4.0 `mpp::matmul2d`, `265.4 GB/s` DRAM peak, `16 KiB` SRAM cliff, `24 MiB` SLC `T=1024` sweet spot, Apple9 `8x8` lane map).
- **NVIDIA RTX 4060 Ti 16 GB (`sm_89`, Windows 11 WDDM)**: [`docs/hardware/nvidia-rtx4060ti-win.md`](docs/hardware/nvidia-rtx4060ti-win.md) (WDDM CUDA Graphs, `NVFP4`/`NF3`/`Q6` memory budgets, 3-tier `VRAM <-> RAM <-> SSD` KV cache).
- Machine-readable device ceilings: [`eval/hardware.json`](eval/hardware.json).

---

## 5. Quick Start

```bash
git clone https://github.com/lzsnolimit/pinpoint.git
cd pinpoint

# List all available engines
make list

# Build and test Qwen4 on Apple M4 Pro (macOS Metal)
make test ENGINE=qwen4-35b-a3b--m4pro-mac-metal

# Build and test Inkling-2-Mini on Apple M4 Pro (macOS Metal)
make test ENGINE=inkling2-mini--m4pro-mac-metal

# Build canonical offline .ik4060 quantizer (CPU-only)
cmake -S quant/ik4060 -B build/quant-ik4060 -DCMAKE_BUILD_TYPE=Release && cmake --build build/quant-ik4060 -j
```

Historical single-target branches from the legacy `ink4060ti` layout are preserved as immutable git tags (`archive/main-5cf0180`, `archive/qwen4-m4pro-ea29480`, `archive/inkling-m4pro-08cca7d`).

---

<div align="center">

[Apache License 2.0](LICENSE) | [Philosophy](docs/PHILOSOPHY.md) | [Benchmark Standard](docs/BENCHMARK_STANDARD.md)

</div>
