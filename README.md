<div align="center">

# maxout

**Hardware-limit, single-target C++20 / Metal / CUDA LLM inference engines.**

*One exact `(Hardware x OS/Backend x Model)` per engine. No generic framework tax. Zero quality loss.*

[![Main](https://img.shields.io/badge/Branch-Single%20main%20Monorepo-0969da?style=flat-square)](#2-monorepo-structure)
[![Apple M4 Pro](https://img.shields.io/badge/Apple%20M4%20Pro%2048GB-Metal%203.1%20%2B%204.0-1f883d?style=flat-square)](engines/apple-m4pro-macos-metal/README.md)
[![RTX 4060 Ti](https://img.shields.io/badge/RTX%204060%20Ti%2016GB-Windows%20CUDA-1f883d?style=flat-square)](engines/nvidia-rtx4060ti-win-cuda/README.md)
[![License](https://img.shields.io/badge/License-Apache--2.0-6b7280?style=flat-square)](LICENSE)

[Engines Leaderboard](#1-verified-engines-leaderboard) | [Monorepo Structure](#2-monorepo-structure) | [Hardware Playbooks](#3-hardware-optimization-playbooks) | [Standardized Eval](#4-standardized-speed-quality--quantization) | [Quick Start](#5-quick-start)

</div>

---

## 1. Verified Engines Leaderboard

Every engine lives under `engines/<hardware>/<model>/`, targets **one exact `(Hardware x OS/Backend x Model)`** coordinate, and is evaluated under identical **Speed + Quality + Quantization** standards ([`scorecards/README.md`](scorecards/README.md)):

| Engine (`<hardware>/<model>`) | Target Hardware & OS | Quant / KV Pool | Prefill (`2K -> 64K`) | Plain 1-Way (`tg128`) | Lossless Speculative 1-Way | Multi-Way / HTTP SSE | Quality & Quant Fidelity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [**`apple-m4pro-macos-metal/qwen4-35b-a3b`**](engines/apple-m4pro-macos-metal/qwen4-35b-a3b/README.md) | [Apple M4 Pro 48GB (`macOS Metal`)](engines/apple-m4pro-macos-metal/README.md) | `oQ4e + Q8 KV (500K)` | **`950 -> 905 tok/s`** (`797` @ `300K`) | **`59.2 -> 57.3 tok/s`** (`-3.3%` over `128x` ctx) | **`76.5 - 150.0 tok/s`** (`217.1` @ `66K`) | **`138.7 - 148.2`** HTTP / **`194 - 241`** W=4 (`154 ms` 10K warm) | **PASS** (`Top-1 95.7%`, Needle `PASS`, ASan clean) |
| [**`apple-m4pro-macos-metal/inkling2-mini`**](engines/apple-m4pro-macos-metal/inkling2-mini/README.md) | [Apple M4 Pro 48GB (`macOS Metal`)](engines/apple-m4pro-macos-metal/README.md) | `12g-tight-dq6 + k8v4 (484K)` | **`566 -> 412 tok/s`** (`555` @ `4K`) | **`46.7 -> 31.7 tok/s`** | **`53.4 - 77.3 tok/s`** (`40.1` @ `64K`) | **`91.3 - 101.1`** HTTP (`337 ms` 28.8K warm `178x`) | **PASS** (`KLD 0.0322`, `Top-1 95.65%`, `Top-5 99.95%`) |
| [**`nvidia-rtx4060ti-win-cuda/inkling2-mini`**](engines/nvidia-rtx4060ti-win-cuda/inkling2-mini/README.md) | [RTX 4060 Ti 16GB (`Windows CUDA`)](engines/nvidia-rtx4060ti-win-cuda/README.md) | `12g-tight + k4v4-g3 (312K)` | **`1,956 -> 1,497 tok/s`** (`1,136` @ `150K`) | **`50.8 -> 46.0 tok/s`** | **`53 - 68 tok/s`** (`46 - 55` @ `64K`) | **`89.1 - 111.6`** W=4 live (`161.3` CLI fused) | **PASS** (`KLD 0.0216`, `Top-1 96.9%`, `Top-5 100%`) |

---

## 2. Monorepo Structure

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
|       \-- inkling2-mini/                      # Autonomous Windows CUDA sm_89 engine (zero Metal/macOS coupling)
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

## 3. Hardware Optimization Playbooks

Before writing kernels for a chip, Maxout measures its real silicon ceilings and records every occupancy cliff, compiler trap, and confirmed dead end directly inside each hardware directory:

- **[`engines/apple-m4pro-macos-metal/README.md`](engines/apple-m4pro-macos-metal/README.md)** -- Apple M4 Pro 48 GiB (Apple9, 20-core GPU, Metal 3.1 + 4.0): `8.00 TFLOPS` true FP16/BF16 ceiling, `7.68 TFLOPS` Metal 4.0 `mpp::matmul2d` vs `4.12 TFLOPS` group-64 trap, `265.4 GB/s` DRAM peak, `16 KiB` SRAM occupancy cliff, `24 MiB` SLC `T=1024` sweet spot, exact Apple9 `8x8` lane map, compiler register-spill cliffs, and 5 confirmed dead ends.
- **[`engines/nvidia-rtx4060ti-win-cuda/README.md`](engines/nvidia-rtx4060ti-win-cuda/README.md)** -- NVIDIA RTX 4060 Ti 16 GB (`sm_89`, Windows 11 WDDM): `16 GB` VRAM budget math, WDDM CUDA Graph capture + byte-budgeted graph cache, `32 MiB` L2 pinning, `m16` batched MoE MMA, exact IEEE-754 non-fast-math policy, and 3-tier `VRAM <-> RAM <-> SSD` KV cache.
- Machine-readable device ceilings: [`eval/hardware.json`](eval/hardware.json).

---

## 4. Standardized Speed, Quality & Quantization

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

## 5. Quick Start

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

[Apache License 2.0](LICENSE) | [Philosophy](docs/PHILOSOPHY.md) | [Benchmark Standard](docs/BENCHMARK_STANDARD.md)

</div>
